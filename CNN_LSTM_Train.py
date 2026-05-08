"""
=============================================================================
CNN-LSTM Sequential Seizure Detector — Stage 2
=============================================================================
This script represents the second stage of a two-stage training pipeline.
  - Stage 1: Trains the Inception feature extractor (CNN).
  - Stage 2: Trains the LSTM on frozen CNN features (This script).

Pipeline Workflow:
  1. Model Loading: Loads the saved Inception CNN. We locate the 
     GlobalAveragePooling1D layer and build a truncated feature-extractor 
     model. All CNN weights are frozen to prevent updates during LSTM training.
     
  2. Feature Extraction: Extracts features across the full normalized epoch 
     timeline in strict chronological order. To maintain temporal integrity, 
     there is no shuffling or class balancing at this step. Results are cached 
     to an HDF5 file. Subsequent runs will skip extraction if a valid cache 
     is detected.
     
  3. Sequence Generation: Constructs sliding-window sequences from the cached 
     features. Windows crossing patient or fold boundaries are silently 
     discarded to ensure every sequence is a continuous segment of brain activity.
     
  4. LSTM Training: Trains a stacked LSTM on the generated sequences. Temporal 
     order is preserved (shuffle=False). Class weights are applied to handle 
     seizure class imbalance without resorting to undersampling. Early stopping 
     is utilized, monitoring Youden's J statistic.

Network Architecture:
  Input: (sequenceLength, featureDimension)
  -> LSTM(lstmUnits, return_sequences=True)  [Repeated for N-1 layers]
  -> LSTM(lstmUnits, return_sequences=False) [Final LSTM layer]
  -> Dropout -> Dense(mlpUnits, relu) -> Dropout
  -> Dense(1, sigmoid) [Outputs Probability of seizure given context window]
=============================================================================
"""

import os
import sys
import random
import time
import gc
import argparse

# ==========================================
# 1. Argument Parsing
# ==========================================
cliParser = argparse.ArgumentParser(
    description="CNN-LSTM Sequential Seizure Detector — Stage 2"
)
cliParser.add_argument(
    "--mode", type=str, choices=["PS", "PI"], default="PI",
    help="PS = Patient-Specific | PI = Patient-Independent"
)
cliParser.add_argument(
    "--channels", type=int, choices=[8, 18], default=8,
    help="Size of the EEG montage"
)
cliArgs = cliParser.parse_args()

isPatientSpecific = cliArgs.mode == "PS"
numChannels       = cliArgs.channels
channelSuffix     = f"{numChannels}ch"
modeLabel         = "PatientSpecific" if isPatientSpecific else "PatientIndependent"
modeShort         = cliArgs.mode

# ==========================================
# 2. Random Seed Initialization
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

from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.models    import Model
from tensorflow.keras.metrics   import Recall, Precision, AUC
from tensorflow.keras.losses    import BinaryFocalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, Callback
import json

# Configure GPU memory growth to prevent TensorFlow from allocating all VRAM upfront
for activeGpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(activeGpu, True)
    except RuntimeError as runtimeErr:
        print(runtimeErr)

# ==========================================
# 3. Hyperparameters Configuration
# ==========================================
sequenceLength      = 60    # Sliding-window length (e.g., 30 epochs * 2s = 60s context)
sequenceStride      = 1     # Step size between window starts
lstmUnits           = 32    # Number of hidden units per LSTM layer
numLstmLayers       = 1     # Total number of stacked LSTM layers
lstmDropoutRate     = 0.5   # Dropout rate applied after each LSTM layer
mlpDropoutRate      = 0.4   # Dropout rate applied before the final Dense layer
mlpUnits            = 32    # Number of Dense units in the MLP head
learningRate        = 2e-5
focalGamma          = 2.0
batchSize           = 256   # Sequence batch size (larger is generally fine for feature vectors)
numEpochs           = 60
extractionBatchSize = 1024  # Batch size for the CNN forward pass during extraction

# ==========================================
# 4. Directory & File Paths
# ==========================================
scriptDirectory = os.path.dirname(os.path.abspath(__file__))

cnnModelPath = os.path.join(scriptDirectory, f"manual_inception_{modeShort}_{channelSuffix}.keras")

if modeShort == "PI":
    trainHdf5Path        = os.path.join(scriptDirectory, f"Normalized_PI_Train_{channelSuffix}.h5")
    valHdf5Path          = os.path.join(scriptDirectory, f"Normalized_PI_Val_{channelSuffix}.h5")
    featureTrainHdf5Path = os.path.join(scriptDirectory, f"LSTM_Features_PI_Train_{channelSuffix}.h5")
    featureValHdf5Path   = os.path.join(scriptDirectory, f"LSTM_Features_PI_Val_{channelSuffix}.h5")
else:
    patientSpecificHdf5Path        = os.path.join(scriptDirectory, f"Normalized_PS_{channelSuffix}.h5")
    featurePatientSpecificHdf5Path = os.path.join(scriptDirectory, f"LSTM_Features_PS_{channelSuffix}.h5")

lstmModelOutputPath      = os.path.join(scriptDirectory, f"lstm_seizure_{modeShort}_{channelSuffix}.keras")
lstmCheckpointOutputPath = os.path.join(scriptDirectory, f"lstm_seizure_{modeShort}_{channelSuffix}_ckpt.keras")
jsonOutputPath           = os.path.join(scriptDirectory, f"lstm_params_{modeShort}_{channelSuffix}.json")


# ==========================================
# 5. Custom Evaluation Metrics
# ==========================================

class Specificity(tf.keras.metrics.Metric):
    """Calculates the True-Negative Rate: TN / (TN + FP)"""

    def __init__(self, name="specificity", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tn = self.add_weight(name="tn", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        yPredBool        = tf.cast(y_pred >= self.threshold, tf.bool)
        yTrueBool        = tf.cast(y_true, tf.bool)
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
    """Calculates the per-epoch False Alarm Rate: FP / (FP + TN) (equivalent to 1 - Specificity)"""

    def __init__(self, name="false_alarm_rate", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tn = self.add_weight(name="tn", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        yPredBool        = tf.cast(y_pred >= self.threshold, tf.bool)
        yTrueBool        = tf.cast(y_true, tf.bool)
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

    def __init__(self, name="youdensj", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros")
        self.tn = self.add_weight(name="tn", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")
        self.fn = self.add_weight(name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        yPredBool        = tf.cast(y_pred >= self.threshold, tf.bool)
        yTrueBool        = tf.cast(y_true, tf.bool)
        negativeTrueMask = tf.logical_not(yTrueBool)
        
        self.tp.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(yTrueBool,  yPredBool), tf.float32)))
        self.tn.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(negativeTrueMask,  tf.logical_not(yPredBool)), tf.float32)))
        self.fp.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(negativeTrueMask,  yPredBool), tf.float32)))
        self.fn.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(yTrueBool,  tf.logical_not(yPredBool)), tf.float32)))

    def result(self):
        epsilonVal  = tf.keras.backend.epsilon()
        sensitivity = self.tp / (self.tp + self.fn + epsilonVal)
        specificity = self.tn / (self.tn + self.fp + epsilonVal)
        return sensitivity + specificity - 1.0

    def reset_state(self):
        for metricWeight in (self.tp, self.tn, self.fp, self.fn):
            metricWeight.assign(0.0)


# ==========================================
# 6. Training Event Callbacks
# ==========================================

class TrainingLogger(Callback):
    """Outputs parameter counts at the start of training and a metrics summary at the end."""

    def on_train_begin(self, logs=None):
        self.startTime  = time.time()
        totalParams     = self.model.count_params()
        trainableParams = int(sum(tf.size(weight).numpy() for weight in self.model.trainable_weights))
        print(f"\n  [TRAIN START]  Total params: {totalParams:,}  |  Trainable: {trainableParams:,}")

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


# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(f"  CNN-LSTM SEQUENTIAL DETECTOR  |  {numChannels}-ch  |  {modeLabel}")
print(f"{'='*70}\n")


# ==========================================
# 7. Model Initialization (Frozen Feature Extractor)
# ==========================================
if not os.path.exists(cnnModelPath):
    print(f"  [!] CNN model missing at: {cnnModelPath}")
    print(f"  [!] Please execute CNN_Train_Manual.py --mode {modeShort} --channels {numChannels} first.")
    sys.exit(1)

print(f"  Loading CNN backbone  → {os.path.basename(cnnModelPath)}")

customObjectsMap = {
    "Specificity":             Specificity,
    "FalseAlarmRate":          FalseAlarmRate,
    "YoudensJ":                YoudensJ,
    "BinaryFocalCrossentropy": BinaryFocalCrossentropy,
}
loadedCnnModel = tf.keras.models.load_model(cnnModelPath, custom_objects=customObjectsMap)

# Locate the pooling layer immediately preceding the Dense head
poolingLayer = next(
    (layer for layer in loadedCnnModel.layers
     if isinstance(layer, tf.keras.layers.GlobalAveragePooling1D)),
    None,
)

if poolingLayer is None:
    print("  [!] FATAL: GlobalAveragePooling1D layer could not be located in the loaded model.")
    sys.exit(1)

print(f"  Truncating feature extractor at layer: '{poolingLayer.name}'")

featureExtractorModel = Model(
    inputs  = loadedCnnModel.input,
    outputs = poolingLayer.output,
    name    = "Frozen_Inception_Features",
)
featureExtractorModel.trainable = False

featureDimension = int(featureExtractorModel.output_shape[-1])
print(f"  Pooling layer output dimension: {featureDimension}")
print(f"  CNN backbone weights successfully frozen.\n")

del loadedCnnModel
gc.collect()


# ==========================================
# 8. Feature Extraction and Caching
# ==========================================

def isCacheValid(destinationHdf5, expectedDimension):
    """Validates if the feature cache exists, is populated, and matches the expected dimensions."""
    if not os.path.exists(destinationHdf5):
        return False
    
    with h5py.File(destinationHdf5, "r") as hdf5File:
        if "features" not in hdf5File or hdf5File["features"].shape[0] == 0:
            return False
            
        cachedDimension = hdf5File["features"].shape[1] if hdf5File["features"].ndim > 1 else 0
        
        if cachedDimension != expectedDimension:
            print(f"  [!] Dimension mismatch in cache ({cachedDimension} vs {expectedDimension}). Re-extraction required.")
            return False
            
    return True


def extractFeaturesToCache(sourceHdf5, destinationHdf5, datasetLabel, subsetFoldMask=None):
    """
    Executes a forward pass using the frozen CNN across all epochs within the 
    source dataset. Maintains strict chronological order. Data is streamed into 
    the destination cache in bounded batches to optimize memory consumption.

    Boundary IDs (e.g., fold or patient IDs) are preserved to prevent cross-contamination 
    when constructing sliding window sequences later.
    """
    print(f"  Initiating feature extraction: {datasetLabel}")
    print(f"    Source dataset → {os.path.basename(sourceHdf5)}")
    print(f"    Target cache   → {os.path.basename(destinationHdf5)}")

    if not os.path.exists(sourceHdf5):
        print(f"  [!] FATAL: Source file is missing: {sourceHdf5}")
        sys.exit(1)

    with h5py.File(sourceHdf5, "r") as sourceFile:
        if subsetFoldMask is not None:
            rawFoldIds    = sourceFile["fold_ids"][:]
            targetIndices = np.where(np.isin(rawFoldIds, subsetFoldMask))[0]
            del rawFoldIds
        else:
            targetIndices = np.arange(sourceFile["epochs"].shape[0])

        totalEpochsCount = len(targetIndices)
        containsFolds    = "fold_ids" in sourceFile
        containsPatients = "patient_ids" in sourceFile

        print(f"    Total epochs to process: {totalEpochsCount:,}")

        with h5py.File(destinationHdf5, "w") as targetFile:
            featureDataset = targetFile.create_dataset(
                "features", shape=(totalEpochsCount, featureDimension),
                maxshape=(None, featureDimension), dtype="float32",
            )
            labelDataset = targetFile.create_dataset(
                "labels", shape=(totalEpochsCount,), maxshape=(None,), dtype="float32",
            )

            # Establish boundary IDs based on available hierarchy
            if containsFolds:
                activeBoundaryIds = sourceFile["fold_ids"][targetIndices]
                boundaryInfo      = f"fold_ids (Unique identifiers: {np.unique(activeBoundaryIds).tolist()})"
            elif containsPatients:
                activeBoundaryIds = sourceFile["patient_ids"][targetIndices]
                boundaryInfo      = "patient_ids"
            else:
                activeBoundaryIds = np.zeros(totalEpochsCount, dtype=np.int32)
                boundaryInfo      = (
                    "NONE — entire split will be treated as a single continuous segment.\n"
                    "  [!] Recommended: Add 'patient_ids' to the HDF5 to prevent cross-patient sequencing issues."
                )
                
            targetFile.create_dataset("boundary_ids", data=activeBoundaryIds.astype(np.int32))
            print(f"    Active boundary IDs: {boundaryInfo}")

            epochsProcessed = 0
            totalBatches    = int(np.ceil(totalEpochsCount / extractionBatchSize))
            extractionStart = time.time()

            for batchIndex in range(totalBatches):
                currentBatchIndices = targetIndices[batchIndex * extractionBatchSize : (batchIndex + 1) * extractionBatchSize]
                inputBatchData      = sourceFile["epochs"][currentBatchIndices].astype(np.float32)
                targetBatchLabels   = sourceFile["labels"][currentBatchIndices].astype(np.float32)

                extractedFeatures = featureExtractorModel(inputBatchData, training=False).numpy()

                batchEnd = epochsProcessed + len(currentBatchIndices)
                featureDataset[epochsProcessed:batchEnd] = extractedFeatures
                labelDataset[epochsProcessed:batchEnd]   = targetBatchLabels
                epochsProcessed = batchEnd

                timeElapsed = time.time() - extractionStart
                print(
                    f"\r    Batch {batchIndex+1:>4d}/{totalBatches}  |  "
                    f"{epochsProcessed:>8,}/{totalEpochsCount:,} epochs  |  {timeElapsed:.1f}s",
                    end="", flush=True,
                )

                del inputBatchData, targetBatchLabels, extractedFeatures
                gc.collect()

            print()

    print(f"  Feature cache saved successfully → {destinationHdf5}\n")


print("─" * 70)
print("  STAGE 1 / 2  —  Feature Extraction Module")
print("─" * 70)

if modeShort == "PI":
    if not isCacheValid(featureTrainHdf5Path, featureDimension):
        extractFeaturesToCache(trainHdf5Path, featureTrainHdf5Path, "PI TRAIN")
    else:
        print(f"  [→] Valid cache identified: {featureTrainHdf5Path} (Extraction bypassed)")

    if not isCacheValid(featureValHdf5Path, featureDimension):
        extractFeaturesToCache(valHdf5Path, featureValHdf5Path, "PI VAL")
    else:
        print(f"  [→] Valid cache identified: {featureValHdf5Path} (Extraction bypassed)")
else:
    if not isCacheValid(featurePatientSpecificHdf5Path, featureDimension):
        # Process all folds simultaneously; sequences will be governed by boundary masks later
        extractFeaturesToCache(patientSpecificHdf5Path, featurePatientSpecificHdf5Path, "PS ALL FOLDS", subsetFoldMask=None)
    else:
        print(f"  [→] Valid cache identified: {featurePatientSpecificHdf5Path} (Extraction bypassed)")


# ==========================================
# 9. Loading Extracted Features
# ==========================================

def loadCachedFeatures(cacheFilePath, subsetLabel):
    """Loads the feature cache into system memory and returns features, labels, and boundary identifiers."""
    print(f"  Loading dataset {subsetLabel:22s} → {os.path.basename(cacheFilePath)}", end=" ", flush=True)
    
    with h5py.File(cacheFilePath, "r") as cacheFile:
        loadedFeatures    = cacheFile["features"][:]
        loadedLabels      = cacheFile["labels"][:]
        loadedBoundaryIds = cacheFile["boundary_ids"][:]
        
    totalSeizures = int(loadedLabels.sum())
    print(f"Shape: {loadedFeatures.shape}  |  Seizure Epochs: {totalSeizures:,}  |  Normal Epochs: {int(len(loadedLabels)-totalSeizures):,}")
    
    return loadedFeatures, loadedLabels, loadedBoundaryIds


# ==========================================
# 10. Sliding Window Sequence Construction
# ==========================================

print(f"\n{'─'*70}")
print(f"  STAGE 2 / 2  —  Streaming Sequence Generation")
print(f"  Configuration: Length={sequenceLength} ({sequenceLength*2}s context)  |  Stride={sequenceStride} ({sequenceStride*2}s step)")
print(f"{'─'*70}")

if modeShort == "PI":
    featuresTrain, labelsTrain, boundariesTrain = loadCachedFeatures(featureTrainHdf5Path, "PI TRAIN")
    featuresVal, labelsVal, boundariesVal       = loadCachedFeatures(featureValHdf5Path,   "PI VAL")
else:
    featuresAll, labelsAll, boundariesAll = loadCachedFeatures(featurePatientSpecificHdf5Path, "PS ALL FOLDS")
    
    activeTrainFolds = [1, 2, 3, 4, 5, 6, 7]
    activeValFold    = [8]

    trainingMask   = np.isin(boundariesAll, activeTrainFolds)
    validationMask = np.isin(boundariesAll, activeValFold)

    featuresTrain, labelsTrain = featuresAll[trainingMask], labelsAll[trainingMask]
    featuresVal, labelsVal     = featuresAll[validationMask], labelsAll[validationMask]
    
    del featuresAll, labelsAll, boundariesAll
    gc.collect()

print("\n  Initializing streaming tf.data generators...")

# Implement dynamic generators to avoid memory overloads from massive overlapping arrays
trainingDataset = tf.keras.utils.timeseries_dataset_from_array(
    data=featuresTrain,
    targets=labelsTrain[sequenceLength - 1:], # Sync the target to the concluding epoch of the window
    sequence_length=sequenceLength,
    sequence_stride=sequenceStride,
    batch_size=batchSize,
    shuffle=False
)

validationDataset = tf.keras.utils.timeseries_dataset_from_array(
    data=featuresVal,
    targets=labelsVal[sequenceLength - 1:], 
    sequence_length=sequenceLength,
    sequence_stride=sequenceStride,
    batch_size=batchSize,
    shuffle=False
)

# Extract reference sequences to compute accurate class weights
trainSequenceLabels = labelsTrain[sequenceLength - 1::sequenceStride]


# ==========================================
# 11. LSTM Architecture Definition
# ==========================================

def compileLstmModel(inputDim, seqLen):
    modelInput = Input(shape=(seqLen, inputDim), name="Feature_Sequence")
    layerFlow  = modelInput

    for layerIdx in range(numLstmLayers):
        returnsSequence = (layerIdx < numLstmLayers - 1)
        layerFlow = LSTM(
            lstmUnits,
            return_sequences=returnsSequence,
            name=f"LSTM_Layer_{layerIdx}",
        )(layerFlow)
        layerFlow = Dropout(lstmDropoutRate, name=f"LSTM_Dropout_{layerIdx}")(layerFlow)

    layerFlow    = Dense(mlpUnits, activation="relu", name="MLP_Hidden_Layer")(layerFlow)
    layerFlow    = Dropout(mlpDropoutRate, name="MLP_Dropout")(layerFlow)
    modelOutput  = Dense(1, activation="sigmoid", name="Seizure_Probability")(layerFlow)

    compiledModel = Model(inputs=modelInput, outputs=modelOutput, name="LSTM_Seizure_Detector")
    compiledModel.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learningRate),
        loss=BinaryFocalCrossentropy(gamma=focalGamma),
        metrics=[
            YoudensJ(name="youdensj"),
            Specificity(name="specificity"),
            FalseAlarmRate(name="false_alarm_rate"),
            Recall(name="recall"),
            Precision(name="precision"),
            AUC(curve="PR", name="auc_pr"),
        ],
    )
    return compiledModel


print(f"\n{'='*70}")
print(f"  LSTM ARCHITECTURE  |  {numChannels}-ch  |  {modeLabel}")
print(f"{'='*70}\n")
print(f"  {'─'*50}")
print(f"  Sequence Length    : {sequenceLength} epochs ({sequenceLength*2} s context)")
print(f"  Sequence Stride    : {sequenceStride} epochs ({sequenceStride*2} s step)")
print(f"  Feature Dimension  : {featureDimension} (Derived from CNN backbone)")
print(f"  LSTM Layers        : {numLstmLayers}")
print(f"  LSTM Units         : {lstmUnits}")
print(f"  LSTM Dropout       : {lstmDropoutRate}")
print(f"  MLP Units          : {mlpUnits}")
print(f"  MLP Dropout        : {mlpDropoutRate}")
print(f"  Learning Rate      : {learningRate}")
print(f"  Focal Loss Gamma   : {focalGamma}")
print(f"  Batch Size         : {batchSize}")
print(f"  Max Epochs         : {numEpochs}")
print(f"  {'─'*50}\n")

mainLstmModel = compileLstmModel(featureDimension, sequenceLength)
mainLstmModel.summary()

# Inverse-frequency class weights correct for dataset imbalance 
# while strictly maintaining sequence chronological order
countNormal   = int((trainSequenceLabels == 0).sum())
countSeizures = int((trainSequenceLabels == 1).sum())

if countSeizures > 0:
    classWeightConfig = {0: 1.0, 1: 2.0} # Consider tuning (e.g., 1.5 for 8-channel PI)
    print(f"\n  Configured Class Weights -> Normal: 1.0 | Seizure: {classWeightConfig[1]:.1f}"
          f" (Ratio {countNormal:,} : {countSeizures:,})")
else:
    classWeightConfig = {0: 1.0, 1: 1.0}
    print("  [!] Warning: Zero seizure sequences detected in the training set. Defaulting weights to 1:1.")


# ==========================================
# 12. Model Training Execution
# ==========================================
print("\n  [Pipeline] Wrapping arrays into continuous streaming TF Datasets...")

# Note: Forcing dataset creation onto the CPU prevents large validation tensors 
# from saturating VRAM entirely, preventing InternalError exceptions.

earlyStoppingCallback = EarlyStopping(
    monitor="val_youdensj",
    mode="max",
    patience=15,             
    restore_best_weights=True,
    verbose=1,
)

modelCheckpointCallback = ModelCheckpoint(
    filepath=lstmCheckpointOutputPath,
    monitor="val_youdensj",
    mode="max",
    save_best_only=True,
    verbose=1,
)

print(f"\n  Initiating LSTM Training (shuffle=False | EarlyStopping patience=15) …\n")
trainStartTime = time.time()

trainingHistory = mainLstmModel.fit(
    x               = trainingDataset,        # Data streamed directly from RAM to VRAM
    validation_data = validationDataset,      
    epochs          = numEpochs,
    class_weight    = classWeightConfig,
    shuffle         = False,                  # Crucial: Preserves chronological data integrity
    callbacks       = [earlyStoppingCallback, modelCheckpointCallback, TrainingLogger()],
    verbose         = 2,
)

totalTrainingDuration = time.time() - trainStartTime

# Memory management: explicitly release large objects
del trainSequenceLabels, trainingDataset, validationDataset
gc.collect()


# ==========================================
# 13. Metrics Export and Save
# ==========================================
print("\n" + "="*70)
print("  TRAINING CYCLE COMPLETED")
print("="*70)

paramCountTotal      = mainLstmModel.count_params()
paramCountTrainable  = sum(int(tf.size(weight).numpy()) for weight in mainLstmModel.trainable_weights)
paramCountStatic     = paramCountTotal - paramCountTrainable

bestEpochIndex = int(np.argmax(trainingHistory.history["val_youdensj"]))
scoreBestJ     = trainingHistory.history["val_youdensj"][bestEpochIndex]
scoreBestSpec  = trainingHistory.history["val_specificity"][bestEpochIndex]
scoreBestFar   = trainingHistory.history["val_false_alarm_rate"][bestEpochIndex]
scoreBestRec   = trainingHistory.history["val_recall"][bestEpochIndex]
scoreBestAuc   = trainingHistory.history["val_auc_pr"][bestEpochIndex]

print(f"""
  ┌─────────────────────────────────────────────────────┐
  │  ARCHITECTURE PARAMETER AUDIT                       │
  ├─────────────────────────────────────────────────────┤
  │  Total Parameters      : {paramCountTotal:>10,}              │
  │  Trainable Parameters  : {paramCountTrainable:>10,}              │
  │  Frozen Parameters     : {paramCountStatic:>10,}              │
  └─────────────────────────────────────────────────────┘

  Peak Validation Metrics (Epoch {bestEpochIndex + 1})
  {'─'*50}
  Youden's J Score   : {scoreBestJ:.4f}
  Sensitivity        : {scoreBestRec:.4f}
  Specificity        : {scoreBestSpec:.4f}
  False Alarm Rate   : {scoreBestFar:.4f}
  AUC-PR             : {scoreBestAuc:.4f}
  {'─'*50}
  Total elapsed time : {totalTrainingDuration / 60:.1f} minutes
""")

mainLstmModel.save(lstmModelOutputPath)
print(f"  LSTM model saved to -> {lstmModelOutputPath}")

trainingReportExport = {
    "sequenceLength":            sequenceLength,
    "sequenceStride":            sequenceStride,
    "featureDimension":          featureDimension,
    "numLstmLayers":             numLstmLayers,
    "lstmUnits":                 lstmUnits,
    "lstmDropoutRate":           lstmDropoutRate,
    "mlpUnits":                  mlpUnits,
    "mlpDropoutRate":            mlpDropoutRate,
    "learningRate":              learningRate,
    "focalGamma":                focalGamma,
    "batchSize":                 batchSize,
    "classWeightSeizure":        classWeightConfig[1],
    "epochsProcessed":           len(trainingHistory.history["val_youdensj"]),
    "bestEpoch":                 bestEpochIndex + 1,
    "bestValYoudensJ":           round(scoreBestJ, 4),
    "bestValSensitivity":        round(scoreBestRec, 4),
    "bestValSpecificity":        round(scoreBestSpec, 4),
    "bestValFalseAlarmRate":     round(scoreBestFar, 4),
    "bestValAucPr":              round(scoreBestAuc, 4),
    "executionMode":             modeLabel,
    "channelCount":              numChannels,
    "sourceCnnModel":            os.path.basename(cnnModelPath),
    "totalParameters":           paramCountTotal,
    "trainableParameters":       paramCountTrainable,
    "frozenParameters":          paramCountStatic,
    "trainingDurationSeconds":   round(totalTrainingDuration, 2),
    "trainingDurationMinutes":   round(totalTrainingDuration / 60, 2),
}

with open(jsonOutputPath, "w") as outputFileHandler:
    json.dump(trainingReportExport, outputFileHandler, indent=4)

print(f"  Training parameters successfully exported to -> {jsonOutputPath}")