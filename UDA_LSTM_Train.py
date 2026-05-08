"""
=============================================================================
UDA-LSTM: Three-Phase SSL & Domain-Adaptive Seizure Detection Pipeline
=============================================================================

System Overview
───────────────
A comprehensive, three-stage training curriculum designed for clinical-grade 
EEG seizure detection. This pipeline progressively refines learned representations 
from universal signal structure, through patient-agnostic domain alignment, 
to final temporal clinical reasoning.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PHASE A — SSL PRE-TRAINING (Feature Representation Learning)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Data Context: All available epochs, strictly shuffled. No labels required.
  Input Shape : (BatchSize, 256, Channels)
  Objective   : Applies a random signal transformation. A temporary 5-way 
                classification head attempts to identify the transformation:
                  0 — Identity (No change)
                  1 — Gaussian noise injection
                  2 — Random channel ordering (Front-to-back swap)
                  3 — Time reversal
                  4 — Time segment shuffling (Temporal cutout)
  Architecture: CNN backbone is ACTIVE. Transformer and discriminators are FROZEN.
  Output      : CNN front-end weights encoding universal EEG bio-structure.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PHASE B — UDA ADVERSARIAL ALIGNMENT (Patient-Agnostic Filtering)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Data Context: Strictly shuffled. Source and Target patients are mixed.
  Input Shape : (BatchSize, 256, Channels)
  Architecture: CNN is FROZEN (weights from Phase A). Transformer is ACTIVE.
  PI Paradigm : Adversarial Unsupervised Domain Adaptation (UDA). 
                Source = Patients 1–17 (labeled), Target = Patients 18–24 (unlabeled).
                A global domain discriminator and TAM patch discriminator 
                (both utilizing Gradient Reversal Layers) penalize the 
                Transformer for producing patient-identifiable features.
  PS Paradigm : Supervised walk-forward fine-tuning of the Transformer. 
                Adversarial domain branches are bypassed.
  Output      : Feature backbone (CNN + Transformer -> CLS token extraction).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PHASE C — LSTM SEQUENTIAL MEMORY (Clinical Temporal Reasoning)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Data Context: Continuous chronological sequences. ABSOLUTELY NO SHUFFLING.
  Input Shape : (BatchSize, SequenceLength, 256, Channels)
  Architecture: CNN + Transformer are COMPLETELY FROZEN. 
                A TimeDistributed bridge wraps the frozen backbone, processing 
                each 2-second epoch independently to produce feature snapshots.
                The LSTM head is ACTIVE, learning the sustained temporal 
                build-up pattern of seizure onsets.
  Optimization: Training utilizes pre-cached features to avoid massive 
                redundant forward passes. The exported inference model stitches 
                the pipeline together for end-to-end evaluation.
  Output      : Full inference model artifact.
=============================================================================
"""

import os
import sys
import argparse
import random
import time
import gc
import json
import warnings

from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ==========================================
# 1. Argument Parsing & Configuration
# ==========================================

cliParser = argparse.ArgumentParser(
    description="UDA-LSTM: Three-Phase SSL / Domain-Adaptive Seizure Detector"
)
cliParser.add_argument(
    "--mode", type=str, choices=["PI", "PS"], required=True,
    help="PI = Patient-Independent | PS = Patient-Specific",
)
cliParser.add_argument(
    "--channels", type=int, choices=[8, 18], required=True,
    help="Size of the EEG montage",
)
cliParser.add_argument(
    "--phase", type=str,
    choices=["A", "B", "C", "AB", "BC", "ABC"], default="ABC",
    help="Designates which pipeline phases to execute (Default: ABC)",
)
cliParser.add_argument(
    "--epochs_a", type=int, default=20,
    help="SSL pre-training epoch limit (Phase A, default 20)",
)
cliParser.add_argument(
    "--epochs_b", type=int, default=30,
    help="UDA / supervised fine-tuning epoch limit (Phase B, default 30)",
)
cliParser.add_argument(
    "--epochs_c", type=int, default=60,
    help="LSTM training epoch limit (Phase C, default 60)",
)
cliParser.add_argument(
    "--seq_len", type=int, default=30,
    help="Sliding-window context length in epochs (30 * 2s = 60s context, default 30)",
)
cliParser.add_argument(
    "--seq_stride", type=int, default=5,
    help="Step size between sliding windows in epochs (default 5)",
)
cliParser.add_argument(
    "--alpha", type=float, default=0.1,
    help="Weighting factor for global domain adversarial loss (Phase B PI, default 0.1)",
)
cliParser.add_argument(
    "--beta", type=float, default=0.1,
    help="Weighting factor for patch domain adversarial loss (Phase B PI, default 0.1)",
)
cliParser.add_argument(
    "--gamma", type=float, default=0.1,
    help="Weighting factor for mutual-information clustering loss (Phase B PI, default 0.1)",
)
cliArgs = cliParser.parse_args()

executePhaseA     = "A" in cliArgs.phase
executePhaseB     = "B" in cliArgs.phase
executePhaseC     = "C" in cliArgs.phase
isPatientSpecific = cliArgs.mode == "PS"
numChannels       = cliArgs.channels
modeShort         = cliArgs.mode
modeLabel         = "PatientSpecific" if isPatientSpecific else "PatientIndependent"


# ==========================================
# 2. Strict Random Seed Initialization
# ==========================================

randomSeed = 42
os.environ["PYTHONHASHSEED"]        = str(randomSeed)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

random.seed(randomSeed)

import numpy as np
import h5py
import tensorflow as tf

np.random.seed(randomSeed)
tf.random.set_seed(randomSeed)

from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, TimeDistributed,
    Conv1D, MaxPooling1D, Concatenate,
    LayerNormalization, MultiHeadAttention, Embedding,
)
from tensorflow.keras.models    import Model
from tensorflow.keras.metrics   import Recall, Precision, AUC
from tensorflow.keras.losses    import BinaryFocalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, Callback

availableGpus = tf.config.list_physical_devices("GPU")
if availableGpus:
    for activeGpu in availableGpus:
        try:
            tf.config.experimental.set_memory_growth(activeGpu, True)
        except RuntimeError as runtimeErr:
            print(runtimeErr)


# ==========================================
# 3. Network Hyperparameters
# ==========================================

windowSizeSamples = 256        # 2-second epoch @ 128 Hz
channelSuffix     = f"{numChannels}ch"

# Phase A Configurations
sslBatchSize      = 128
numTransforms     = 5          # {0=identity, 1=noise, 2=ch_shuffle, 3=time_rev, 4=time_shuffle}

# Phase B Configurations
udaBatchSize      = 64
focalGammaPhaseB  = 0.5
learningRatePhaseB = 0.05
weightDecayPhaseB = 5e-3

# Phase C (LSTM) Configurations
sequenceLength    = cliArgs.seq_len
sequenceStride    = cliArgs.seq_stride
lstmUnits         = 64
numLstmLayers     = 2
lstmDropoutRate   = 0.3
mlpDropoutRate    = 0.4
mlpUnits          = 32
learningRatePhaseC = 1e-3
focalGammaPhaseC  = 2.0
batchSizePhaseC   = 256
extractionBatchSize = 1024       # Batch size during feature cache extraction

# Backbone Architecture Parameters
numCnnBlocks      = 3            # Count of Inception blocks in the CNN front-end
inceptionFilters  = 16           # Filters per branch per block -> 64 total filters
numTransformerHeads = 4

# Patient-Specific Walk-Forward Folds
psTrainFolds      = [1, 2, 3, 4, 5, 6, 7]
psValFold         = [8]

# Early Stopping Patience Thresholds
patiencePhaseBPi  = 12
patiencePhaseBPs  = 6
patiencePhaseC    = 8


# ==========================================
# 4. Directory & File Path Definitions
# ==========================================

scriptDirectory = os.path.dirname(os.path.abspath(__file__))

if modeShort == "PI":
    trainHdf5Path        = os.path.join(scriptDirectory, f"Normalized_PI_Train_{channelSuffix}.h5")
    valHdf5Path          = os.path.join(scriptDirectory, f"Normalized_PI_Val_{channelSuffix}.h5")
    testHdf5Path         = os.path.join(scriptDirectory, f"Normalized_PI_Test_{channelSuffix}.h5")
    featureTrainHdf5Path = os.path.join(scriptDirectory, f"UDA_Features_PI_Train_{channelSuffix}.h5")
    featureValHdf5Path   = os.path.join(scriptDirectory, f"UDA_Features_PI_Val_{channelSuffix}.h5")
else:
    psHdf5Path           = os.path.join(scriptDirectory, f"Normalized_PS_{channelSuffix}.h5")
    featurePsHdf5Path    = os.path.join(scriptDirectory, f"UDA_Features_PS_{channelSuffix}.h5")

phaseAModelPath  = os.path.join(scriptDirectory, f"uda_lstm_phaseA_{modeShort}_{channelSuffix}.keras")
phaseBModelPath  = os.path.join(scriptDirectory, f"uda_lstm_backbone_{modeShort}_{channelSuffix}.keras")
phaseCModelPath  = os.path.join(scriptDirectory, f"uda_lstm_{modeShort}_{channelSuffix}.keras")
phaseCCheckpoint = os.path.join(scriptDirectory, f"uda_lstm_{modeShort}_{channelSuffix}_ckpt.keras")
jsonOutputPath   = os.path.join(scriptDirectory, f"uda_lstm_params_{modeShort}_{channelSuffix}.json")


# ==========================================
# 5. Custom Clinical Metrics Compilation
# ==========================================

specThreshold = 0.35

class Specificity(tf.keras.metrics.Metric):
    """Calculates True-Negative Rate: TN / (TN + FP)"""

    def __init__(self, name="specificity", threshold=specThreshold, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tn = self.add_weight(name="tn", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        yPredBool        = tf.reshape(tf.cast(y_pred >= self.threshold, tf.bool), [-1])
        yTrueBool        = tf.reshape(tf.cast(y_true, tf.bool), [-1])
        negativeTrueMask = tf.logical_not(yTrueBool)
        
        self.tn.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(negativeTrueMask, tf.logical_not(yPredBool)), tf.float32)))
        self.fp.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(negativeTrueMask, yPredBool), tf.float32)))

    def result(self):
        return self.tn / (self.tn + self.fp + tf.keras.backend.epsilon())

    def reset_state(self):
        self.tn.assign(0.0)
        self.fp.assign(0.0)


class FalseAlarmRate(tf.keras.metrics.Metric):
    """Calculates per-epoch False Alarm Rate: FP / (FP + TN)"""

    def __init__(self, name="false_alarm_rate", threshold=specThreshold, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tn = self.add_weight(name="tn", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        yPredBool        = tf.reshape(tf.cast(y_pred >= self.threshold, tf.bool), [-1])
        yTrueBool        = tf.reshape(tf.cast(y_true, tf.bool), [-1])
        negativeTrueMask = tf.logical_not(yTrueBool)
        
        self.tn.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(negativeTrueMask, tf.logical_not(yPredBool)), tf.float32)))
        self.fp.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(negativeTrueMask, yPredBool), tf.float32)))

    def result(self):
        return self.fp / (self.fp + self.tn + tf.keras.backend.epsilon())

    def reset_state(self):
        self.tn.assign(0.0)
        self.fp.assign(0.0)


class YoudensJ(tf.keras.metrics.Metric):
    """Calculates Youden's J Statistic: Sensitivity + Specificity - 1"""

    def __init__(self, name="youdensj", threshold=specThreshold, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros")
        self.tn = self.add_weight(name="tn", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")
        self.fn = self.add_weight(name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        yPredBool        = tf.reshape(tf.cast(y_pred >= self.threshold, tf.bool), [-1])
        yTrueBool        = tf.reshape(tf.cast(y_true, tf.bool), [-1])
        negativeTrueMask = tf.logical_not(yTrueBool)
        
        self.tp.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(yTrueBool, yPredBool), tf.float32)))
        self.tn.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(negativeTrueMask, tf.logical_not(yPredBool)), tf.float32)))
        self.fp.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(negativeTrueMask, yPredBool), tf.float32)))
        self.fn.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(yTrueBool, tf.logical_not(yPredBool)), tf.float32)))

    def result(self):
        epsilonVal  = tf.keras.backend.epsilon()
        sensitivity = self.tp / (self.tp + self.fn + epsilonVal)
        specificity = self.tn / (self.tn + self.fp + epsilonVal)
        return sensitivity + specificity - 1.0

    def reset_state(self):
        for metricWeight in (self.tp, self.tn, self.fp, self.fn):
            metricWeight.assign(0.0)


# ==========================================
# 6. Event Callback Monitors
# ==========================================

class TrainingLogger(Callback):
    """Outputs model parameter counts upon training start and metrics at training end."""

    def on_train_begin(self, logs=None):
        self.startTime      = time.time()
        totalParams         = self.model.count_params()
        numTrainableParams  = int(sum(tf.size(weight).numpy() for weight in self.model.trainable_weights))
        print(f"\n  [TRAIN START]  Total params: {totalParams:,}  |  Trainable: {numTrainableParams:,}")

    def on_train_end(self, logs=None):
        elapsedTime = time.time() - self.startTime
        scoreJ      = logs.get("val_youdensj", float("nan"))
        scoreSpec   = logs.get("val_specificity", float("nan"))
        scoreFar    = logs.get("val_false_alarm_rate", float("nan"))
        scoreRecall = logs.get("val_recall", float("nan"))
        
        print(
            f"\n  [TRAIN END]  Time: {elapsedTime:.1f}s  |  "
            f"Youden's J: {scoreJ:.4f}  |  Specificity: {scoreSpec:.4f}  |  "
            f"FAR: {scoreFar:.4f}  |  Recall: {scoreRecall:.4f}\n"
        )


class SSLModeCollapseGuard(Callback):
    """Monitors SSL transformation class distribution; issues warnings if the backbone skews."""

    def __init__(self, validationDataset):
        super().__init__()
        self.validationDataset = validationDataset.take(5)

    def on_epoch_end(self, epoch, logs=None):
        sslPredictions = []
        for augmentedFeatures, _ in self.validationDataset:
            modelOutputs = self.model(augmentedFeatures, training=False)["ssl"]
            sslPredictions.append(tf.argmax(modelOutputs, axis=-1))

        sslPredictions    = tf.concat(sslPredictions, axis=0)
        predictionCounts  = tf.math.bincount(tf.cast(sslPredictions, tf.int32),
                                             minlength=numTransforms, maxlength=numTransforms)
        totalPredictions  = tf.reduce_sum(predictionCounts)
        predictionPercents= (tf.cast(predictionCounts, tf.float32) / tf.cast(totalPredictions, tf.float32)) * 100.0

        percentStrings = [f"{percent:.1f}%" for percent in predictionPercents.numpy()]
        print(f"  [SSL Distribution] Transforms 0–4: {percentStrings}")

        if tf.reduce_any(predictionPercents < 5.0) or tf.reduce_any(predictionPercents > 40.0):
            print("  [!] WARNING: SSL Mode Collapse detected — representation learning is skewing.")


# ==========================================
# 7. Streaming Data Handlers
# ==========================================

hdf5ReadChunkSize = 512

def balanceIndices(indexArray, allLabels, targetRatio=0.3):
    """
    Subsamples the majority class at the index level to minimize memory consumption.
    Outputs a sorted NumPy index array to facilitate highly sequential HDF5 disk reads.
    """
    labelsSubsample  = allLabels[indexArray]
    seizurePositions = indexArray[labelsSubsample == 1]
    normalPositions  = indexArray[labelsSubsample == 0]
    totalSeizures    = len(seizurePositions)

    if totalSeizures == 0 or (totalSeizures / len(indexArray)) >= targetRatio:
        return np.sort(indexArray)

    targetNormalCount = int(totalSeizures * (1.0 - targetRatio) / targetRatio)
    randomGenerator   = np.random.default_rng(randomSeed)
    chosenNormalArray = randomGenerator.choice(normalPositions, size=min(targetNormalCount, len(normalPositions)),
                                               replace=False)
    combinedIndices   = np.sort(np.concatenate([seizurePositions, chosenNormalArray]))
    
    print(f"  [Balancer] {totalSeizures:,} Seizure + {len(chosenNormalArray):,} Normal "
          f"= {len(combinedIndices):,} Total Epochs ({targetRatio * 100:.0f}% Target Ratio)")
          
    return combinedIndices


def createHdf5Dataset(filePath, splitLabel, foldMask=None, batchSize=64,
                      shuffleBuffer=0, withLabels=True, balanceRatio=None):
    """
    Constructs a tf.data.Dataset that streams epochs dynamically from an HDF5 archive.
    Maintains a near-zero RAM footprint by yielding sequentially from sorted indices.
    """
    if not os.path.exists(filePath):
        print(f"  [!] FATAL ERROR: Data source not found: {filePath}")
        sys.exit(1)

    with h5py.File(filePath, "r") as hdf5File:
        allLabels   = hdf5File["labels"][:].astype(np.float32)
        allFoldIds  = hdf5File["fold_ids"][:].astype(np.int32)

    if foldMask is not None:
        targetIndices = np.where(np.isin(allFoldIds, foldMask))[0]
    else:
        targetIndices = np.arange(len(allLabels))

    del allFoldIds
    gc.collect()

    if balanceRatio is not None:
        targetIndices = balanceIndices(targetIndices, allLabels, balanceRatio)
    else:
        targetIndices = np.sort(targetIndices) 

    totalSeizureEpochs = int(allLabels[targetIndices].sum())
    totalEpochsCount   = len(targetIndices)
    del allLabels
    gc.collect()

    print(f"  Streaming {splitLabel:22s}: {totalEpochsCount:,} Epochs | "
          f"Seizure: {totalSeizureEpochs:,}  Normal: {totalEpochsCount - totalSeizureEpochs:,}")

    closureFilePath    = filePath
    closureIndices     = targetIndices
    closureWithLabels  = withLabels

    def sequenceGenerator():
        with h5py.File(closureFilePath, "r") as hdf5File:
            for startIdx in range(0, len(closureIndices), hdf5ReadChunkSize):
                chunkIndices = closureIndices[startIdx:startIdx + hdf5ReadChunkSize]
                epochData    = hdf5File["epochs"][chunkIndices].astype(np.float32).transpose(0, 2, 1)
                
                if closureWithLabels:
                    labelData = hdf5File["labels"][chunkIndices].astype(np.float32)
                for index in range(len(chunkIndices)):
                    yield (epochData[index], labelData[index]) if closureWithLabels else epochData[index]

    if withLabels:
        outputSignature = (
            tf.TensorSpec(shape=(windowSizeSamples, numChannels), dtype=tf.float32),
            tf.TensorSpec(shape=(),                               dtype=tf.float32),
        )
    else:
        outputSignature = tf.TensorSpec(shape=(windowSizeSamples, numChannels), dtype=tf.float32)

    streamingDataset = tf.data.Dataset.from_generator(sequenceGenerator, output_signature=outputSignature)

    if shuffleBuffer > 0:
        streamingDataset = streamingDataset.shuffle(shuffleBuffer, seed=randomSeed, reshuffle_each_iteration=True)

    streamingDataset = streamingDataset.batch(batchSize, drop_remainder=(shuffleBuffer > 0))
    return streamingDataset.prefetch(tf.data.AUTOTUNE)


# ==========================================
# 8. SSL Transform Augmentations
# ==========================================

@tf.function
def applyRandomTransform(featureBatch):
    """
    Applies one of five predefined augmentations uniformly at random to an entire batch.
    Employed for pretext representation learning during Phase A.
    """
    batchSize     = tf.shape(featureBatch)[0]
    
    transformLabel = tf.random.uniform((), minval=0, maxval=numTransforms, dtype=tf.int32)

    if transformLabel == 1:
        augmentedBatch = featureBatch + tf.random.normal(tf.shape(featureBatch), mean=0.0, stddev=0.6)
        
    elif transformLabel == 2:
        firstChannelSegment  = featureBatch[:, :, :1]
        middleChannelSegment = featureBatch[:, :, 1:-1]
        lastChannelSegment   = featureBatch[:, :, -1:]
        augmentedBatch       = tf.concat([lastChannelSegment, middleChannelSegment, firstChannelSegment], axis=2)
        
    elif transformLabel == 3:
        augmentedBatch = tf.reverse(featureBatch, axis=[1])
        
    elif transformLabel == 4:
        maskPreSegment  = tf.ones((1, 96, 1), dtype=tf.float32)
        maskDropSegment = tf.zeros((1, 64, 1), dtype=tf.float32)
        maskPostSegment = tf.ones((1, 96, 1), dtype=tf.float32)
        
        fullTemporalMask = tf.concat([maskPreSegment, maskDropSegment, maskPostSegment], axis=1) 
        augmentedBatch   = featureBatch * fullTemporalMask
        
    else:
        augmentedBatch = featureBatch  

    batchedLabels = tf.fill([batchSize], transformLabel)
    return augmentedBatch, {"ssl": batchedLabels}


def createSslDataset(hdf5FilePaths, targetBatchSize):
    """
    Constructs a highly shuffled, unified tf.data.Dataset for Phase A SSL 
    pre-training by concatenating multiple HDF5 pipelines.
    """
    validatedPaths = [path for path in hdf5FilePaths if os.path.exists(path)]
    if not validatedPaths:
        print("  [!] FATAL ERROR: No data sources located for SSL dataset generation.")
        sys.exit(1)

    datasetCollections = []
    totalEpochsSum     = 0

    for filePath in validatedPaths:
        with h5py.File(filePath, "r") as hdf5File:
            epochCount = int(hdf5File["epochs"].shape[0])
        print(f"  [SSL] Unlabeled Pool Source -> {os.path.basename(filePath)}: {epochCount:,} epochs")
        totalEpochsSum += epochCount

        def constructGenerator(closurePath=filePath, closureEpochs=epochCount):
            def sequenceGenerator():
                with h5py.File(closurePath, "r") as hdf5File:
                    for startIdx in range(0, closureEpochs, hdf5ReadChunkSize):
                        endIdx    = min(startIdx + hdf5ReadChunkSize, closureEpochs)
                        epochData = hdf5File["epochs"][startIdx:endIdx].astype(np.float32).transpose(0, 2, 1)
                        for index in range(endIdx - startIdx):
                            yield epochData[index]
            return sequenceGenerator

        streamingDataset = tf.data.Dataset.from_generator(
            constructGenerator(),
            output_signature=tf.TensorSpec(shape=(windowSizeSamples, numChannels), dtype=tf.float32),
        )
        datasetCollections.append(streamingDataset)

    unifiedDataset = datasetCollections[0]
    for additionalDataset in datasetCollections[1:]:
        unifiedDataset = unifiedDataset.concatenate(additionalDataset)

    print(f"  [SSL] Total combined unlabeled pool: {totalEpochsSum:,} epochs (Streamed securely from disk)")

    return (
        unifiedDataset
        .shuffle(10_000, seed=randomSeed, reshuffle_each_iteration=True)
        .batch(targetBatchSize, drop_remainder=True)
        .map(applyRandomTransform, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )


# ==========================================
# 9. Architecture Definitions
# ==========================================

# ─────────────────────────────────────────────────────────────────────────────

def buildInceptionBlock(layerFlow, numFilters):
    """Multi-scale parallel convolutional operations featuring a shared processing bottleneck."""
    branch1 = Conv1D(16, 1, padding="same", activation="relu")(layerFlow)
    branch1 = Conv1D(numFilters, 3,  padding="same", activation="relu")(branch1)

    branch2 = Conv1D(16, 1, padding="same", activation="relu")(layerFlow)
    branch2 = Conv1D(numFilters, 7,  padding="same", activation="relu")(branch2)

    branch3 = Conv1D(16, 1, padding="same", activation="relu")(layerFlow)
    branch3 = Conv1D(numFilters, 11, padding="same", activation="relu")(branch3)

    branch4 = MaxPooling1D(pool_size=3, strides=1, padding="same")(layerFlow)
    branch4 = Conv1D(16, 1, padding="same", activation="relu")(branch4)

    return Concatenate(axis=-1)([branch1, branch2, branch3, branch4])


def buildCnnFrontend(inputShape=(256, 8), numBlocks=numCnnBlocks, filtersCount=inceptionFilters):
    """
    Constructs the Inception-1D CNN feature extraction front-end.
    Processes (WindowSize, Channels) and outputs temporally compressed feature vectors.
    """
    modelInput = Input(shape=inputShape)
    layerFlow  = modelInput
    for _ in range(numBlocks):
        layerFlow = buildInceptionBlock(layerFlow, filters=filtersCount)
        layerFlow = MaxPooling1D(pool_size=2, strides=2, padding="same")(layerFlow)
        
    return Model(modelInput, layerFlow, name="cnn_compressor")


# ─────────────────────────────────────────────────────────────────────────────

@tf.keras.utils.register_keras_serializable()
class GradientReversalLayer(tf.keras.layers.Layer):
    """Passes tensor values forward unaffected, while multiplying gradients by a negative alpha."""

    def __init__(self, alpha=1.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = float(alpha)

    def call(self, tensorInput):
        @tf.custom_gradient
        def _reverseGradient(forwardTensor):
            return tf.identity(forwardTensor), lambda gradient: -self.alpha * gradient
        return _reverseGradient(tensorInput)

    def get_config(self):
        layerConfig = super().get_config()
        layerConfig.update({"alpha": self.alpha})
        return layerConfig


@tf.keras.utils.register_keras_serializable()
class TAMBlock(tf.keras.layers.Layer):
    """
    Transfer Adaptation Module (TAM).
    Replaces standard Multi-Head Self-Attention with Transferable-MSA, where 
    patch transferability modulates the value vectors dynamically.
    """

    def __init__(self, d_model, num_heads, d_hidden=64, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model      = d_model
        self.num_heads    = num_heads
        self.d_hidden     = d_hidden
        self.dropout_rate = dropout_rate

        self.mhaLayer   = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ffnLayer   = tf.keras.Sequential([
            Dense(d_model * 4, activation="relu"),
            Dense(d_model),
        ])
        self.layerNorm1 = LayerNormalization(epsilon=1e-6)
        self.layerNorm2 = LayerNormalization(epsilon=1e-6)
        self.domainPred = tf.keras.Sequential([
            Dense(d_hidden, activation="relu"),
            Dense(1, activation="sigmoid"),
        ], name="patch_discriminator")

    def call(self, tensorInput, training=False):
        normalizedInput    = self.layerNorm1(tensorInput)
        reversedGradients  = GradientReversalLayer(alpha=1.0)(normalizedInput)
        patchLogits        = self.domainPred(reversedGradients)

        entropyCalculated  = -(patchLogits * tf.math.log(patchLogits + 1e-7) +
                             (1.0 - patchLogits) * tf.math.log(1.0 - patchLogits + 1e-7))
        transferWeights    = entropyCalculated / tf.math.log(2.0)

        clsWeightMatrix    = tf.ones_like(transferWeights[:, 0:1, :])
        transferWeights    = tf.concat([clsWeightMatrix, transferWeights[:, 1:, :]], axis=1)

        weightedValues     = normalizedInput * transferWeights
        attentionOutput    = self.mhaLayer(normalizedInput, normalizedInput, weightedValues, training=training)
        
        residualConnection = tensorInput + attentionOutput
        secondNormOutput   = self.layerNorm2(residualConnection)
        
        return residualConnection + self.ffnLayer(secondNormOutput, training=training), patchLogits

    def get_config(self):
        layerConfig = super().get_config()
        layerConfig.update({
            "d_model":      self.d_model,
            "num_heads":    self.num_heads,
            "d_hidden":     self.d_hidden,
            "dropout_rate": self.dropout_rate,
        })
        return layerConfig


@tf.keras.utils.register_keras_serializable()
class CLSTokenLayer(tf.keras.layers.Layer):
    """Instantiates a learnable classification token to be prepended to feature sequences."""

    def __init__(self, d_model, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model

    def build(self, input_shape):
        self.clsTokenWeight = self.add_weight(
            name="cls_token_weight",
            shape=(1, 1, self.d_model),
            initializer="zeros",
            trainable=True,
        )

    def call(self, tensorInput):
        batchDimension = tf.shape(tensorInput)[0]
        return tf.tile(self.clsTokenWeight, [batchDimension, 1, 1])

    def get_config(self):
        layerConfig = super().get_config()
        layerConfig.update({"d_model": self.d_model})
        return layerConfig


# ─────────────────────────────────────────────────────────────────────────────
@tf.keras.utils.register_keras_serializable()
class AddPositionalEmbedding(tf.keras.layers.Layer):
    """Secures positional embeddings cleanly without triggering serialization errors."""
    def __init__(self, seq_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model
        self.posEmbeddingLayer = Embedding(input_dim=seq_len + 1, output_dim=d_model)

    def call(self, tensorInput):
        positionIndices = tf.range(self.seq_len + 1)
        return tensorInput + self.posEmbeddingLayer(positionIndices)

    def get_config(self):
        layerConfig = super().get_config()
        layerConfig.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return layerConfig

def buildTransformerEncoder(sequenceLength, modelDimension, numHeads=numTransformerHeads):
    """
    Constructs a 4-block transformer backbone including the TAM layer.
    Prepends the CLS token and injects positional embeddings.
    """
    modelInput = Input(shape=(sequenceLength, modelDimension))
    clsToken   = CLSTokenLayer(d_model=modelDimension)(modelInput)
    
    layerFlow  = Concatenate(axis=1)([clsToken, modelInput])  
    layerFlow  = AddPositionalEmbedding(sequenceLength, modelDimension)(layerFlow)

    for _ in range(2):
        attentionBlock = MultiHeadAttention(num_heads=numHeads, key_dim=modelDimension)(layerFlow, layerFlow)
        layerFlow      = LayerNormalization(epsilon=1e-6)(layerFlow + attentionBlock)
        ffnBlock       = tf.keras.Sequential([
            Dense(modelDimension * 4, activation="relu"),
            Dense(modelDimension),
        ])(layerFlow)
        layerFlow      = LayerNormalization(epsilon=1e-6)(layerFlow + ffnBlock)

    tamAdaptationBlock     = TAMBlock(modelDimension, numHeads)
    layerFlow, patchLogits = tamAdaptationBlock(layerFlow)

    attentionBlock = MultiHeadAttention(num_heads=numHeads, key_dim=modelDimension)(layerFlow, layerFlow)
    layerFlow      = LayerNormalization(epsilon=1e-6)(layerFlow + attentionBlock)
    ffnBlock       = tf.keras.Sequential([
        Dense(modelDimension * 4, activation="relu"),
        Dense(modelDimension),
    ])(layerFlow)
    
    layerFlow   = LayerNormalization(epsilon=1e-6)(layerFlow + ffnBlock)
    clsOutput   = layerFlow[:, 0, :]   

    return Model(modelInput, [clsOutput, patchLogits], name="transformer_encoder")


def buildUdaModel(inputShape=(256, 8)):
    """
    Architects the complete Universal Domain Adaptation Model, integrating:
      - SSL Classifier Head
      - Primary Seizure Classification Head
      - Global Domain Discriminator
      - Patch-Level Domain Discriminator (TAM)
    """
    cnnFrontend   = buildCnnFrontend(inputShape)
    cnnOutputDim  = cnnFrontend.output_shape[1:]   
    transformer   = buildTransformerEncoder(
        sequenceLength=cnnOutputDim[0], modelDimension=cnnOutputDim[1]
    )

    modelInput                = Input(shape=inputShape)
    sequenceTokens            = cnnFrontend(modelInput)
    clsOutput, patchLogitsOut = transformer(sequenceTokens)

    sslClassificationHead = tf.keras.Sequential([
        Dense(128, activation="relu"),
        Dropout(0.4),
        Dense(numTransforms, activation="softmax"),
    ], name="ssl_head")(clsOutput)

    seizureClassifier = Dense(1, activation="sigmoid", name="uda_classifier")(clsOutput)

    globalDomainInput = GradientReversalLayer(alpha=1.0)(clsOutput)
    globalDomainDiscriminator = tf.keras.Sequential([
        Dense(64, activation="relu"),
        Dense(1, activation="sigmoid"),
    ], name="global_discriminator")(globalDomainInput)

    return Model(
        modelInput,
        {"ssl": sslClassificationHead, "class": seizureClassifier,
         "domain_g": globalDomainDiscriminator, "domain_p": patchLogitsOut},
        name="uda_full_model",
    )


def extractFeatureBackbone(udaFullModel, inputShape):
    """
    Slices the complete UDA model to isolate the core CNN and Transformer, 
    terminating strictly at the extracted CLS token output. This creates the 
    frozen feature representation pipeline used during Phase C.
    """
    cnnFrontend = udaFullModel.get_layer("cnn_compressor")
    transformer = udaFullModel.get_layer("transformer_encoder")

    modelInput         = Input(shape=inputShape, name="epoch_input")
    sequenceTokens     = cnnFrontend(modelInput)
    transformerOutputs = transformer(sequenceTokens)
    
    clsOutputToken = transformerOutputs[0] if isinstance(transformerOutputs, (list, tuple)) else transformerOutputs

    return Model(modelInput, clsOutputToken, name="feature_backbone")


def buildLstmHead(modelDimension, sequenceLength):
    """Constructs the sequential memory classification head (Stacked LSTM)."""
    modelInput = Input(shape=(sequenceLength, modelDimension), name="Feature_Sequence")
    layerFlow  = modelInput
    
    for layerIdx in range(numLstmLayers):
        shouldReturnSeq = layerIdx < numLstmLayers - 1
        layerFlow       = LSTM(lstmUnits, return_sequences=shouldReturnSeq, name=f"LSTM_{layerIdx}")(layerFlow)
        layerFlow       = Dropout(lstmDropoutRate, name=f"LSTM_Drop_{layerIdx}")(layerFlow)
        
    layerFlow   = Dense(mlpUnits, activation="relu", name="MLP_Hidden")(layerFlow)
    layerFlow   = Dropout(mlpDropoutRate, name="MLP_Dropout")(layerFlow)
    finalOutput = Dense(1, activation="sigmoid", name="Seizure_Probability")(layerFlow)
    
    return Model(modelInput, finalOutput, name="LSTM_Seizure_Head")


def buildInferenceModel(frozenBackbone, trainedLstmHead, sequenceLength, inputShape):
    """
    Fuses the frozen feature representation backbone and the sequential LSTM 
    head using TimeDistributed mapping to create a continuous end-to-end 
    inference model.
    """
    frozenBackbone.trainable = False

    sequenceInput = Input(shape=(sequenceLength,) + inputShape, name="Epoch_Sequence")
    distributedFeatures = TimeDistributed(frozenBackbone, name="TD_Backbone")(sequenceInput)

    layerFlow = distributedFeatures
    for layerNode in trainedLstmHead.layers:
        if isinstance(layerNode, tf.keras.layers.InputLayer):
            continue
        layerFlow = layerNode(layerFlow)

    return Model(sequenceInput, layerFlow, name="UDA_LSTM_Detector")


# ==========================================
# 10. Adversarial Loss Operations
# ==========================================

def calculateMutualInfoLoss(targetProbabilities):
    """Computes the Discriminative Clustering Module loss component."""
    meanProbabilities = tf.reduce_mean(targetProbabilities, axis=0)
    entropyOfMean     = -tf.reduce_sum(meanProbabilities * tf.math.log(meanProbabilities + 1e-7))
    meanOfEntropy     = -tf.reduce_mean(
        tf.reduce_sum(targetProbabilities * tf.math.log(targetProbabilities + 1e-7), axis=1)
    )
    return entropyOfMean - meanOfEntropy


@tf.function
def udaTrainStep(modelInstance, optimizationEngine, sourceFeatures, sourceLabels, targetFeatures,
                 focalLossFunction, weightAlpha=0.1, weightBeta=0.1, weightGamma=0.1):
    """Executes a single adversarial domain adaptation gradient pass."""
    with tf.GradientTape() as gradientTape:
        sourceOutputs = modelInstance(sourceFeatures, training=True)
        targetOutputs = modelInstance(targetFeatures, training=True)

        classificationLoss = tf.reduce_mean(focalLossFunction(sourceLabels, sourceOutputs["class"]))

        domainLabelsSource  = tf.ones_like(sourceOutputs["domain_g"])
        domainLabelsTarget  = tf.zeros_like(targetOutputs["domain_g"])
        
        globalDomainLoss    = (tf.reduce_mean(tf.keras.losses.binary_crossentropy(domainLabelsSource, sourceOutputs["domain_g"]))
                             + tf.reduce_mean(tf.keras.losses.binary_crossentropy(domainLabelsTarget, targetOutputs["domain_g"])))

        patchLabelsSource   = tf.ones_like(sourceOutputs["domain_p"])
        patchLabelsTarget   = tf.zeros_like(targetOutputs["domain_p"])
        
        patchDomainLoss     = (tf.reduce_mean(tf.keras.losses.binary_crossentropy(patchLabelsSource, sourceOutputs["domain_p"]))
                             + tf.reduce_mean(tf.keras.losses.binary_crossentropy(patchLabelsTarget, targetOutputs["domain_p"])))

        targetProbMatrix    = tf.concat([1.0 - targetOutputs["class"], targetOutputs["class"]], axis=-1)
        mutualInfoLossVal   = calculateMutualInfoLoss(targetProbMatrix)

        totalComputedLoss   = classificationLoss + weightAlpha * globalDomainLoss + weightBeta * patchDomainLoss - weightGamma * mutualInfoLossVal

    activeVariables = [variable for variable in modelInstance.trainable_variables if "ssl_head" not in variable.name]
    
    calculatedGradients = gradientTape.gradient(totalComputedLoss, activeVariables)
    optimizationEngine.apply_gradients(zip(calculatedGradients, activeVariables))
    
    return totalComputedLoss, classificationLoss


@tf.function
def psPhaseBTrainStep(modelInstance, optimizationEngine, featureBatch, labelBatch, focalLossFunction):
    """Executes a standard supervised fine-tuning gradient pass for PS Phase B."""
    with tf.GradientTape() as gradientTape:
        modelOutputs = modelInstance(featureBatch, training=True)
        computedLoss = tf.reduce_mean(focalLossFunction(labelBatch, modelOutputs["class"]))
        
    calculatedGradients = gradientTape.gradient(computedLoss, modelInstance.trainable_variables)
    optimizationEngine.apply_gradients(zip(calculatedGradients, modelInstance.trainable_variables))
    
    return computedLoss


# ==========================================
# 11. Feature Caching Utilities
# ==========================================

customObjectsMap = {
    "GradientReversalLayer":     GradientReversalLayer,
    "TAMBlock":                  TAMBlock,
    "CLSTokenLayer":             CLSTokenLayer,
    "Specificity":               Specificity,
    "FalseAlarmRate":            FalseAlarmRate,
    "YoudensJ":                  YoudensJ,
    "BinaryFocalCrossentropy":   BinaryFocalCrossentropy,
}


def isCacheValid(destinationFilePath, expectedDimensionSize):
    if not os.path.exists(destinationFilePath):
        return False
    with h5py.File(destinationFilePath, "r") as hdf5File:
        if "features" not in hdf5File or hdf5File["features"].shape[0] == 0:
            return False
            
        cachedDimensionSize = hdf5File["features"].shape[1] if hdf5File["features"].ndim > 1 else 0
        if cachedDimensionSize != expectedDimensionSize:
            print(f"  [!] Cache dimensionality mismatch ({cachedDimensionSize} vs {expectedDimensionSize}) — Re-extraction triggered.")
            return False
            
    return True


def extractFeaturesToHdf5(featureBackbone, sourceHdf5Path, destinationHdf5Path, splitLabel, foldSubsetMask=None):
    """
    Streams features from the frozen backbone directly to the destination cache.
    Boundary identifiers are preserved to maintain chronological integrity.
    """
    print(f"  Initiating extraction for {splitLabel:22s} -> {os.path.basename(sourceHdf5Path)}")
    featureDimensionality = int(featureBackbone.output_shape[-1])

    with h5py.File(sourceHdf5Path, "r") as sourceFile:
        if foldSubsetMask is not None:
            rawFoldIds    = sourceFile["fold_ids"][:]
            targetIndices = np.where(np.isin(rawFoldIds, foldSubsetMask))[0]
            del rawFoldIds
        else:
            targetIndices = np.arange(sourceFile["epochs"].shape[0])

        totalEpochsCount = len(targetIndices)

        containsFolds    = "fold_ids" in sourceFile
        containsPatients = "patient_ids" in sourceFile

        print(f"    Total epochs to cache : {totalEpochsCount:,}")

        with h5py.File(destinationHdf5Path, "w") as targetFile:
            featuresDataset = targetFile.create_dataset(
                "features", shape=(totalEpochsCount, featureDimensionality),
                maxshape=(None, featureDimensionality), dtype="float32",
            )
            labelsDataset   = targetFile.create_dataset(
                "labels", shape=(totalEpochsCount,), maxshape=(None,), dtype="float32",
            )

            if containsFolds:
                activeBoundaryIds = sourceFile["fold_ids"][targetIndices]
                boundaryInfoStr   = f"fold_ids (Unique Identifiers: {np.unique(activeBoundaryIds).tolist()})"
            elif containsPatients:
                activeBoundaryIds = sourceFile["patient_ids"][targetIndices]
                boundaryInfoStr   = "patient_ids"
            else:
                activeBoundaryIds = np.zeros(totalEpochsCount, dtype=np.int32)
                boundaryInfoStr   = "NONE — Assuming uninterrupted continuous recording"
                
            targetFile.create_dataset("boundary_ids", data=activeBoundaryIds.astype(np.int32))
            print(f"    Boundary Strategy : {boundaryInfoStr}")

            epochsWrittenCount = 0
            totalBatchesCount  = int(np.ceil(totalEpochsCount / extractionBatchSize))
            extractionStart    = time.time()

            for batchIndex in range(totalBatchesCount):
                batchIndicesArray = targetIndices[batchIndex * extractionBatchSize : (batchIndex + 1) * extractionBatchSize]
                featureBatchData  = sourceFile["epochs"][batchIndicesArray].astype(np.float32)
                featureBatchData  = featureBatchData.transpose(0, 2, 1)   
                labelBatchData    = sourceFile["labels"][batchIndicesArray].astype(np.float32)

                extractedFeatures = featureBackbone(featureBatchData, training=False).numpy()
                batchEndIndex     = epochsWrittenCount + len(batchIndicesArray)
                
                featuresDataset[epochsWrittenCount:batchEndIndex] = extractedFeatures
                labelsDataset[epochsWrittenCount:batchEndIndex]   = labelBatchData
                epochsWrittenCount = batchEndIndex

                elapsedTime = time.time() - extractionStart
                print(
                    f"\r    Batch {batchIndex + 1:>4d}/{totalBatchesCount}  |  "
                    f"{epochsWrittenCount:>8,}/{totalEpochsCount:,}  |  {elapsedTime:.1f}s",
                    end="", flush=True,
                )
                
                del featureBatchData, labelBatchData, extractedFeatures
                gc.collect()

            print()
            
    print(f"  Feature cache saved successfully -> {os.path.basename(destinationHdf5Path)}\n")


def loadFeatureCache(cacheFilePath, splitLabel):
    print(f"  Loading {splitLabel:22s} -> {os.path.basename(cacheFilePath)}", end=" ", flush=True)
    with h5py.File(cacheFilePath, "r") as cacheFile:
        cachedFeatures    = cacheFile["features"][:]
        cachedLabels      = cacheFile["labels"][:]
        cachedBoundaryIds = cacheFile["boundary_ids"][:]
        
    seizureEpochsCount = int(cachedLabels.sum())
    print(f"{cachedFeatures.shape}  |  Seizure: {seizureEpochsCount:,}  Normal: {int(len(cachedLabels) - seizureEpochsCount):,}")
    
    return cachedFeatures, cachedLabels, cachedBoundaryIds


# ==========================================
# 12. Chronological Sequence Builder
# ==========================================

def buildSequences(featureData, labelData, boundaryIdentifiers, sequenceLength, sequenceStride):
    """
    Translates raw feature matrices into sliding-window sequence tensors.
    Silently discards sequences that cross metadata boundaries (e.g., crossing a patient boundary).
    """
    totalCount, sequenceFeaturesList, sequenceLabelsList = len(labelData), [], []

    for startIndex in range(0, totalCount - sequenceLength + 1, sequenceStride):
        endIndex          = startIndex + sequenceLength
        windowBoundaryIds = boundaryIdentifiers[startIndex:endIndex]
        
        # Abort if the sequence straddles a structural boundary
        if windowBoundaryIds[0] != windowBoundaryIds[-1] or windowBoundaryIds.min() != windowBoundaryIds.max():
            continue
            
        sequenceFeaturesList.append(featureData[startIndex:endIndex])
        sequenceLabelsList.append(labelData[endIndex - 1])

    if not sequenceFeaturesList:
        return (
            np.empty((0, sequenceLength, featureData.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
        
    return np.stack(sequenceFeaturesList).astype(np.float32), np.array(sequenceLabelsList, dtype=np.float32)


# ==========================================
# 13. PHASE A — SSL Pre-Training Module
# ==========================================

def runPhaseA(udaModel, inputShape):
    print(f"\n{'='*70}")
    print(f"  PHASE A — SSL PRE-TRAINING  |  [{modeLabel}]")
    print(f"{'='*70}\n")

    if modeShort == "PI":
        sslDatasetPaths = [trainHdf5Path, valHdf5Path, testHdf5Path]
    else:
        sslDatasetPaths = [psHdf5Path]

    sslDatasetStream = createSslDataset(sslDatasetPaths, targetBatchSize=sslBatchSize)

    udaModel.get_layer("uda_classifier").trainable       = False
    udaModel.get_layer("global_discriminator").trainable = False

    udaModel.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0),
        loss={"ssl": "sparse_categorical_crossentropy"},
        metrics={"ssl": "accuracy"},
    )

    collapseGuardCallback = SSLModeCollapseGuard(sslDatasetStream)
    earlyStoppingCallback = EarlyStopping(
        monitor="ssl_accuracy", patience=4,
        restore_best_weights=True, verbose=1,
        mode="max"
    )

    print(f"  Epochs limit: {cliArgs.epochs_a}  |  Batch Size: {sslBatchSize}  |  Transforms: {numTransforms}\n")
    udaModel.fit(sslDatasetStream, epochs=cliArgs.epochs_a, callbacks=[collapseGuardCallback, earlyStoppingCallback])

    udaModel.save(phaseAModelPath)
    print(f"\n  [->] Phase A weights persisted -> {os.path.basename(phaseAModelPath)}")

    udaModel.get_layer("uda_classifier").trainable       = True
    udaModel.get_layer("global_discriminator").trainable = True


# ==========================================
# 14. PHASE B — Domain Adversarial Alignment Module
# ==========================================

def runPhaseB(udaModel, inputShape):
    print(f"\n{'='*70}")
    print(f"  PHASE B — DOMAIN ADVERSARIAL ALIGNMENT  |  [{modeLabel}]")
    print(f"{'='*70}\n")

    udaModel.get_layer("cnn_compressor").trainable = False
    udaModel.get_layer("ssl_head").trainable       = False
    
    countTrainableParams = int(sum(tf.size(weight).numpy() for weight in udaModel.trainable_weights))
    countFrozenParams    = int(sum(tf.size(weight).numpy() for weight in udaModel.get_layer("cnn_compressor").weights))
    
    print(f"  CNN backbone frozen : {countFrozenParams:,} parameters")
    print(f"  Active parameters   : {countTrainableParams:,} parameters\n")

    binaryFocalLossEngine = BinaryFocalCrossentropy(gamma=focalGammaPhaseB)
    sgdOptimizerEngine    = tf.keras.optimizers.SGD(
        learning_rate=learningRatePhaseB, momentum=0.9, nesterov=True, weight_decay=weightDecayPhaseB
    )

    if isPatientSpecific:
        runPhaseBPatientSpecific(udaModel, binaryFocalLossEngine, sgdOptimizerEngine)
    else:
        runPhaseBPatientIndependent(udaModel, binaryFocalLossEngine, sgdOptimizerEngine)

    extractedBackbone = extractFeatureBackbone(udaModel, inputShape)
    extractedBackbone.save(phaseBModelPath)
    
    print(f"\n  [->] Optimized feature backbone extracted and saved -> {os.path.basename(phaseBModelPath)}")
    return extractedBackbone


def runPhaseBPatientSpecific(udaModel, focalLossFunction, optimizationEngine):
    """Executes non-adversarial, supervised walk-forward finetuning tailored for PS paradigm."""
    print(f"  [PS Mode] Supervised Walk-Forward Tuning (Folds {psTrainFolds} Train / Fold {psValFold} Val)\n")

    trainingDataset = createHdf5Dataset(
        psHdf5Path, "PS TRAIN", foldMask=psTrainFolds,
        batchSize=udaBatchSize, shuffleBuffer=2_000, withLabels=True,
        balanceRatio=0.3,
    )
    validationDataset = createHdf5Dataset(
        psHdf5Path, "PS VAL", foldMask=psValFold,
        batchSize=udaBatchSize, shuffleBuffer=0, withLabels=True,
    )

    scoreBestValJ, patienceCounter = -1.0, 0

    for epochIndex in range(cliArgs.epochs_b):
        startTime       = time.time()
        lossAccumulator = 0.0
        stepCounter     = 0

        for featureBatch, labelBatch in trainingDataset:
            computedLoss     = psPhaseBTrainStep(udaModel, optimizationEngine, featureBatch, labelBatch, focalLossFunction)
            lossAccumulator += computedLoss.numpy()
            stepCounter     += 1

        metricYoudenJ       = YoudensJ()
        metricSpecificity   = Specificity()
        metricFalseAlarm    = FalseAlarmRate()
        validationPredictions = []

        for featureBatch, labelBatch in validationDataset:
            predictedProbs    = udaModel(featureBatch, training=False)["class"]
            binaryPredictions = tf.cast(predictedProbs >= 0.5, tf.float32)
            validationPredictions.append(binaryPredictions)
            
            metricYoudenJ.update_state(labelBatch, predictedProbs)
            metricSpecificity.update_state(labelBatch, predictedProbs)
            metricFalseAlarm.update_state(labelBatch, predictedProbs)

        scoreValJ      = metricYoudenJ.result().numpy()
        positiveRatio  = tf.reduce_mean(tf.concat(validationPredictions, axis=0)).numpy()

        print(
            f"  Epoch {epochIndex + 1:>2d}/{cliArgs.epochs_b}  "
            f"[{time.time() - startTime:.1f}s]  "
            f"Loss: {lossAccumulator / stepCounter:.4f}  |  "
            f"Val J: {scoreValJ:.4f}  Spec: {metricSpecificity.result().numpy():.4f}  "
            f"FAR: {metricFalseAlarm.result().numpy():.4f}"
        )

        if epochIndex > 4 and (positiveRatio > 0.95 or positiveRatio < 0.001):
            print(f"  [!] Mode collapse triggered (Ratio={positiveRatio:.2f}). Aborting Phase B.")
            break

        if scoreValJ > scoreBestValJ:
            scoreBestValJ, patienceCounter = scoreValJ, 0
            print(f"  [*] New performance peak captured: Youden's J = {scoreBestValJ:.4f}")
        else:
            patienceCounter += 1
            print(f"  [!] No statistical improvement. Patience {patienceCounter}/{patiencePhaseBPs}")
            if patienceCounter >= patiencePhaseBPs:
                print("  [!] Early stopping engaged.")
                break


def runPhaseBPatientIndependent(udaModel, focalLossFunction, optimizationEngine):
    """Executes robust Adversarial Domain Alignment tailored for PI paradigm."""
    print(f"  [PI Mode] Adversarial UDA Alignment Execution "
          f"(Source Cohort=Train, Target Cohort=Val+Test)\n")

    sourceDataset = createHdf5Dataset(
        trainHdf5Path, "PI TRAIN (source)",
        batchSize=udaBatchSize, shuffleBuffer=5_000, withLabels=True,
        balanceRatio=0.3,
    )

    targetValDataset = createHdf5Dataset(
        valHdf5Path,  "PI VAL  (target)",
        batchSize=1, shuffleBuffer=0, withLabels=False,
    )
    if os.path.exists(testHdf5Path):
        targetTestDataset = createHdf5Dataset(
            testHdf5Path, "PI TEST (target)",
            batchSize=1, shuffleBuffer=0, withLabels=False,
        )
        targetRawPipeline = (targetValDataset.unbatch()
                             .concatenate(targetTestDataset.unbatch())
                             .shuffle(5_000, seed=randomSeed, reshuffle_each_iteration=True)
                             .batch(udaBatchSize, drop_remainder=True)
                             .repeat()          
                             .prefetch(tf.data.AUTOTUNE))
    else:
        targetRawPipeline = (targetValDataset.unbatch()
                             .shuffle(5_000, seed=randomSeed, reshuffle_each_iteration=True)
                             .batch(udaBatchSize, drop_remainder=True)
                             .repeat()
                             .prefetch(tf.data.AUTOTUNE))

    monitorDataset = createHdf5Dataset(
        valHdf5Path, "PI VAL  (monitor)",
        batchSize=udaBatchSize, shuffleBuffer=0, withLabels=True,
    )

    scoreBestValJ, patienceCounter = -1.0, 0

    for epochIndex in range(cliArgs.epochs_b):
        startTime        = time.time()
        totalLossSum     = 0.0
        classLossSum     = 0.0
        stepCounter      = 0

        for (sourceFeatures, sourceLabels), targetFeatures in zip(sourceDataset, targetRawPipeline):
            computedTotalLoss, computedClassLoss = udaTrainStep(
                udaModel, optimizationEngine, sourceFeatures, sourceLabels, targetFeatures, focalLossFunction,
                cliArgs.alpha, cliArgs.beta, cliArgs.gamma,
            )
            totalLossSum += computedTotalLoss.numpy()
            classLossSum += computedClassLoss.numpy()
            stepCounter  += 1

        metricYoudenJ       = YoudensJ()
        metricSpecificity   = Specificity()
        metricFalseAlarm    = FalseAlarmRate()
        validationPredictions = []

        for featureBatch, labelBatch in monitorDataset:
            predictedProbs    = udaModel(featureBatch, training=False)["class"]
            binaryPredictions = tf.cast(predictedProbs >= 0.5, tf.float32)
            validationPredictions.append(binaryPredictions)
            
            metricYoudenJ.update_state(labelBatch, predictedProbs)
            metricSpecificity.update_state(labelBatch, predictedProbs)
            metricFalseAlarm.update_state(labelBatch, predictedProbs)

        scoreValJ     = metricYoudenJ.result().numpy()
        positiveRatio = tf.reduce_mean(tf.concat(validationPredictions, axis=0)).numpy()

        print(
            f"  Epoch {epochIndex + 1:>2d}/{cliArgs.epochs_b}  "
            f"[{time.time() - startTime:.1f}s]  "
            f"GlobalLoss: {totalLossSum / stepCounter:.4f}  ClassLoss: {classLossSum / stepCounter:.4f}  |  "
            f"Val J: {scoreValJ:.4f}  Spec: {metricSpecificity.result().numpy():.4f}  "
            f"FAR: {metricFalseAlarm.result().numpy():.4f}"
        )

        if epochIndex > 4 and (positiveRatio > 0.95 or positiveRatio < 0.001):
            print(f"  [!] Mode collapse triggered (Ratio={positiveRatio:.2f}). Aborting Phase B.")
            break

        if scoreValJ > scoreBestValJ:
            scoreBestValJ, patienceCounter = scoreValJ, 0
            print(f"  [*] New performance peak captured: Youden's J = {scoreBestValJ:.4f}")
        else:
            patienceCounter += 1
            print(f"  [!] No statistical improvement. Patience {patienceCounter}/{patiencePhaseBPi}")
            if patienceCounter >= patiencePhaseBPi:
                print("  [!] Early stopping engaged.")
                break


# ==========================================
# 15. PHASE C — LSTM Sequential Memory Module
# ==========================================

def runPhaseC(featureBackbone, inputShape):
    print(f"\n{'='*70}")
    print(f"  PHASE C — LSTM SEQUENTIAL MEMORY ALIGNMENT  |  [{modeLabel}]")
    print(f"{'='*70}\n")

    featureBackbone.trainable = False
    modelDimensionality = int(featureBackbone.output_shape[-1])

    # --- Phase C Stage 1: Feature Cache Extraction ---
    print("─" * 70)
    print("  STAGE 1 / 3 — Feature Representation Extraction")
    print("─" * 70)

    if modeShort == "PI":
        if not isCacheValid(featureTrainHdf5Path, modelDimensionality):
            extractFeaturesToHdf5(featureBackbone, trainHdf5Path, featureTrainHdf5Path, "PI TRAIN")
        else:
            print(f"  [->] Cache validated: {os.path.basename(featureTrainHdf5Path)}")

        if not isCacheValid(featureValHdf5Path, modelDimensionality):
            extractFeaturesToHdf5(featureBackbone, valHdf5Path, featureValHdf5Path, "PI VAL")
        else:
            print(f"  [->] Cache validated: {os.path.basename(featureValHdf5Path)}")

        featuresTrain, labelsTrain, boundariesTrain = loadFeatureCache(featureTrainHdf5Path, "PI TRAIN")
        featuresVal, labelsVal, boundariesVal       = loadFeatureCache(featureValHdf5Path,   "PI VAL")

    else:
        if not isCacheValid(featurePsHdf5Path, modelDimensionality):
            extractFeaturesToHdf5(featureBackbone, psHdf5Path, featurePsHdf5Path, "PS ALL FOLDS")
        else:
            print(f"  [->] Cache validated: {os.path.basename(featurePsHdf5Path)}")

        featuresAll, labelsAll, boundariesAll = loadFeatureCache(featurePsHdf5Path, "PS ALL FOLDS")

        trainingFoldMask   = np.isin(boundariesAll, psTrainFolds)
        validationFoldMask = np.isin(boundariesAll, psValFold)

        featuresTrain, labelsTrain, boundariesTrain = featuresAll[trainingFoldMask], labelsAll[trainingFoldMask], boundariesAll[trainingFoldMask]
        featuresVal, labelsVal, boundariesVal       = featuresAll[validationFoldMask], labelsAll[validationFoldMask], boundariesAll[validationFoldMask]
        
        del featuresAll, labelsAll, boundariesAll
        gc.collect()

    # --- Phase C Stage 2: Sequence Matrix Construction ---
    print(f"\n{'─'*70}")
    print(f"  STAGE 2 / 3 — Sliding-Window Sequence Construction")
    print(f"  Length: {sequenceLength} epochs ({sequenceLength*2}s context) | Stride: {sequenceStride} epochs ({sequenceStride*2}s step)")
    print(f"{'─'*70}")

    print("  Constructing Training Sequences …", flush=True)
    sequencesTrainX, sequencesTrainY = buildSequences(featuresTrain, labelsTrain, boundariesTrain, sequenceLength, sequenceStride)
    print(f"  Training Matrix   -> {sequencesTrainX.shape} | Seizure Epochs: {int(sequencesTrainY.sum()):,}")

    print("  Constructing Validation Sequences …", flush=True)
    sequencesValX, sequencesValY = buildSequences(featuresVal, labelsVal, boundariesVal, sequenceLength, sequenceStride)
    print(f"  Validation Matrix -> {sequencesValX.shape} | Seizure Epochs: {int(sequencesValY.sum()):,}")

    del featuresTrain, labelsTrain, boundariesTrain, featuresVal, labelsVal, boundariesVal
    gc.collect()

    if sequencesTrainX.shape[0] == 0:
        print("  [!] FATAL ERROR: Zero training sequences generated. Adjust context length parameters.")
        sys.exit(1)
    if sequencesValX.shape[0] == 0:
        print("  [!] FATAL ERROR: Zero validation sequences generated.")
        sys.exit(1)

    # --- Phase C Stage 3: Head Training Execution ---
    print(f"\n{'='*70}")
    print(f"  STAGE 3 / 3 — LSTM Target Classification Training")
    print(f"{'='*70}\n")
    print(f"  Feature Dimension : {modelDimensionality} (Retrieved from CLS token)")
    print(f"  Sequence Length   : {sequenceLength} epochs ({sequenceLength * 2}s)")
    print(f"  Sequence Stride   : {sequenceStride} epochs ({sequenceStride * 2}s)")
    print(f"  LSTM Depth        : {numLstmLayers} layers * {lstmUnits} units")
    print(f"  Dropout Config    : LSTM = {lstmDropoutRate} | MLP = {mlpDropoutRate}")
    print(f"  MLP Head Units    : {mlpUnits}")
    print(f"  Learning Rate     : {learningRatePhaseC}")
    print(f"  Focal Loss Gamma  : {focalGammaPhaseC}")
    print(f"  Batch Size        : {batchSizePhaseC}")
    print(f"  Max Epochs Limit  : {cliArgs.epochs_c}\n")

    lstmSeizureHead = buildLstmHead(modelDimensionality, sequenceLength)
    lstmSeizureHead.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learningRatePhaseC),
        loss=BinaryFocalCrossentropy(gamma=focalGammaPhaseC),
        metrics=[
            YoudensJ(name="youdensj", threshold=specThreshold),
            Specificity(name="specificity", threshold=specThreshold),
            FalseAlarmRate(name="false_alarm_rate", threshold=specThreshold),
            Recall(name="recall", thresholds=specThreshold),
            Precision(name="precision", thresholds=specThreshold),
            AUC(curve="PR", name="auc_pr"),
        ],
    )
    lstmSeizureHead.summary()

    countNormal   = int((sequencesTrainY == 0).sum())
    countSeizures = int((sequencesTrainY == 1).sum())
    
    if countSeizures > 0:
        rawClassWeight    = countNormal / countSeizures
        cappedClassWeight = round(min(rawClassWeight, 10.0), 2)
        classWeightConfig = {0: 1.0, 1: cappedClassWeight}
        print(f"\n  Inverse Class Weights -> Normal: 1.0 | Seizure: {classWeightConfig[1]} (Bounded)")
    else:
        classWeightConfig = {0: 1.0, 1: 1.0}
        print("  [!] WARNING: Zero seizure sequences detected. Defaulting class weights to 1:1.")

    earlyStoppingCallback = EarlyStopping(
        monitor="val_youdensj", mode="max",
        patience=patiencePhaseC, restore_best_weights=True, verbose=1,
    )
    modelCheckpointCallback = ModelCheckpoint(
        filepath=phaseCCheckpoint, monitor="val_youdensj",
        mode="max", save_best_only=True, verbose=1,
    )

    trainingStartTimestamp = time.time()
    trainingHistory = lstmSeizureHead.fit(
        x               = sequencesTrainX,
        y               = sequencesTrainY,
        validation_data = (sequencesValX, sequencesValY),
        batch_size      = batchSizePhaseC,
        epochs          = cliArgs.epochs_c,
        class_weight    = classWeightConfig,
        shuffle         = False,   # CRITICAL: Do not break sequential chronological order
        callbacks       = [earlyStoppingCallback, modelCheckpointCallback, TrainingLogger()],
        verbose         = 2,
    )
    totalTrainingDuration = time.time() - trainingStartTimestamp

    del sequencesTrainX, sequencesTrainY
    gc.collect()

    # --- Phase C Stage 4: Inference Pipeline Stitching ---
    endToEndInferenceModel = buildInferenceModel(featureBackbone, lstmSeizureHead, sequenceLength, inputShape)
    endToEndInferenceModel.save(phaseCModelPath)
    print(f"\n  [->] End-to-End Inference Artifact saved -> {os.path.basename(phaseCModelPath)}")

    # --- Phase C Stage 5: Metrics Summary & Reporting ---
    bestEpochIndex = int(np.argmax(trainingHistory.history["val_youdensj"]))
    scoreBestJ     = trainingHistory.history["val_youdensj"][bestEpochIndex]
    scoreBestSpec  = trainingHistory.history["val_specificity"][bestEpochIndex]
    scoreBestFar   = trainingHistory.history["val_false_alarm_rate"][bestEpochIndex]
    scoreBestRec   = trainingHistory.history["val_recall"][bestEpochIndex]
    scoreBestAuc   = trainingHistory.history["val_auc_pr"][bestEpochIndex]

    countTotalParams     = endToEndInferenceModel.count_params()
    countTrainableParams = int(sum(
        tf.size(weight).numpy() for weight in endToEndInferenceModel.trainable_weights
    ))

    print(f"""
  ┌─────────────────────────────────────────────────────┐
  │  PHASE C FINAL ARCHITECTURE AUDIT                   │
  ├─────────────────────────────────────────────────────┤
  │  Total Parameters       : {countTotalParams:>10,}              │
  │  Trainable (LSTM only)  : {countTrainableParams:>10,}              │
  └─────────────────────────────────────────────────────┘

  Peak Validation Performance (Epoch {bestEpochIndex + 1})
  {'─'*50}
  Youden's J Score   : {scoreBestJ:.4f}
  Sensitivity        : {scoreBestRec:.4f}
  Specificity        : {scoreBestSpec:.4f}
  False Alarm Rate   : {scoreBestFar:.4f}
  AUC-PR             : {scoreBestAuc:.4f}
  {'─'*50}
  Total Training Time: {totalTrainingDuration / 60:.1f} minutes
""")

    exportReport = {
        "executionMode":             modeLabel,
        "channelCount":              numChannels,
        "sequenceLength":            sequenceLength,
        "sequenceStride":            sequenceStride,
        "featureDimension":          modelDimensionality,
        "numLstmLayers":             numLstmLayers,
        "lstmUnits":                 lstmUnits,
        "lstmDropoutRate":           lstmDropoutRate,
        "mlpUnits":                  mlpUnits,
        "mlpDropoutRate":            mlpDropoutRate,
        "learningRatePhaseC":        learningRatePhaseC,
        "focalGammaPhaseC":          focalGammaPhaseC,
        "batchSizePhaseC":           batchSizePhaseC,
        "classWeightSeizure":        classWeightConfig[1],
        "epochsProcessed":           len(trainingHistory.history["val_youdensj"]),
        "bestEpoch":                 bestEpochIndex + 1,
        "bestValYoudensJ":           round(scoreBestJ, 4),
        "bestValSensitivity":        round(scoreBestRec, 4),
        "bestValSpecificity":        round(scoreBestSpec, 4),
        "bestValFalseAlarmRate":     round(scoreBestFar, 4),
        "bestValAucPr":              round(scoreBestAuc, 4),
        "totalParameters":           countTotalParams,
        "trainableParameters":       countTrainableParams,
        "trainingDurationMinutes":   round(totalTrainingDuration / 60, 2),
        "phaseAModelArtifact":       os.path.basename(phaseAModelPath),
        "phaseBModelArtifact":       os.path.basename(phaseBModelPath),
        "phaseCModelArtifact":       os.path.basename(phaseCModelPath),
        "udaAlpha":                  cliArgs.alpha,
        "udaBeta":                   cliArgs.beta,
        "udaGamma":                  cliArgs.gamma,
    }

    with open(jsonOutputPath, "w") as fileHandler:
        json.dump(exportReport, fileHandler, indent=4)
        
    print(f"  [->] Configuration report cleanly exported to -> {os.path.basename(jsonOutputPath)}")

    return exportReport


# ==========================================
# 16. Main Pipeline Orchestration
# ==========================================

if __name__ == "__main__":

    pipelineInputShape = (windowSizeSamples, numChannels)

    print(f"\n{'='*70}")
    print(f"  UDA-LSTM PIPELINE INITIATION  |  {numChannels}-ch  |  {modeLabel}")
    print(f"  Targeted Phases: {cliArgs.phase}")
    print(f"{'='*70}")
    print(f"  {'─'*50}")
    print(f"  Phase A Epoch Limit : {cliArgs.epochs_a}")
    print(f"  Phase B Epoch Limit : {cliArgs.epochs_b}")
    print(f"  Phase C Epoch Limit : {cliArgs.epochs_c}")
    print(f"  Context Seq Length  : {sequenceLength} epochs ({sequenceLength * 2}s)")
    print(f"  Context Seq Stride  : {sequenceStride} epochs ({sequenceStride * 2}s)")
    if not isPatientSpecific:
        print(f"  UDA Weights α/β/γ   : {cliArgs.alpha} / {cliArgs.beta} / {cliArgs.gamma}")
    print(f"  {'─'*50}\n")

    # --- Pre-Flight Model Instantiation ---
    mainUdaModel     = None
    mainBackbonePipe = None

    if executePhaseA or executePhaseB:
        mainUdaModel = buildUdaModel(pipelineInputShape)

        # If exclusively running Phase B, attempt to bootstrap using prior Phase A weights
        if not executePhaseA and os.path.exists(phaseAModelPath):
            print(f"  Importing prior Phase A weights -> {os.path.basename(phaseAModelPath)}")
            tempModelBuffer = tf.keras.models.load_model(phaseAModelPath, custom_objects=customObjectsMap)
            mainUdaModel.set_weights(tempModelBuffer.get_weights())
            
            del tempModelBuffer
            gc.collect()
            print("  Prior Phase A weights successfully secured.\n")
            
        elif not executePhaseA:
            print("  [!] WARNING: Phase A bypassed and no prior model artifact detected. "
                  "Proceeding to Phase B with strictly randomized weights.")

    # --- Execution: Phase A ---
    if executePhaseA:
        runPhaseA(mainUdaModel, pipelineInputShape)

    # --- Execution: Phase B ---
    if executePhaseB:
        mainBackbonePipe = runPhaseB(mainUdaModel, pipelineInputShape)
        del mainUdaModel
        gc.collect()

    # --- Execution: Phase C ---
    if executePhaseC:
        if mainBackbonePipe is None:
            if os.path.exists(phaseBModelPath):
                print(f"  Importing extracted backbone -> {os.path.basename(phaseBModelPath)}")
                mainBackbonePipe = tf.keras.models.load_model(
                    phaseBModelPath, custom_objects=customObjectsMap
                )
                print(f"  Backbone pipeline secured (Output dimensionality: {mainBackbonePipe.output_shape[-1]})\n")
                
            elif os.path.exists(phaseAModelPath):
                print(f"  [!] Phase B artifact absent. "
                      f"Extracting generic features from Phase A weights (Domain adaptation bypassed).")
                tempModelBuffer  = tf.keras.models.load_model(
                    phaseAModelPath, custom_objects=customObjectsMap
                )
                mainBackbonePipe = extractFeatureBackbone(tempModelBuffer, pipelineInputShape)
                
                del tempModelBuffer
                gc.collect()
                
            else:
                print("  [!] FATAL ERROR: No backbone structures available for Phase C. "
                      "You must execute Phase A and Phase B first.")
                sys.exit(1)

        runPhaseC(mainBackbonePipe, pipelineInputShape)

    print(f"\n{'='*70}")
    print(f"  UDA-LSTM PIPELINE COMPLETED SUCCESSFULLY — Phases {cliArgs.phase} terminated.")
    print(f"{'='*70}\n")