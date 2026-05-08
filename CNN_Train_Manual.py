"""
=============================================================================
Inception CNN — EEG Seizure Detection (Manual Hyperparameter Configuration)
=============================================================================
This is the single-run, manual configuration version of the Inception CNN 
training script. It bypasses the Bayesian Optimizer, allowing you to run 
a deterministic training cycle using the exact parameters defined in the 
Hyperparameters section below.

Architecture (Based on Shyu 2023 "Less Parameterization"):
  Input: (numChannels, 256)
  -> Permute -> (256, numChannels)       [Temporal-first view]
  -> Stem Conv1D (k=stemKernelSize)      [Initial feature expansion]
  -> numBlocks x [Inception Block        [Multi-scale temporal analysis]
          -> MaxPool1D (Scale / 2)
          -> Spatial Dropout]
  -> GlobalAveragePooling1D              [Reduces parameter overhead]
  -> Dense + Dropout                     [MLP classification head]
  -> Dense(1, sigmoid)                   [Outputs P(seizure)]

Inception Block Inner Branches:
  Branch 1: Bottleneck(1) -> Conv1D(k=3)   (Captures micro-spikes)
  Branch 2: Bottleneck(1) -> Conv1D(k=7)   (Captures meso-waves)
  Branch 3: Bottleneck(1) -> Conv1D(k=11)  (Captures macro-rhythms)
  Branch 4: MaxPool(3)    -> Bottleneck(1) (Highlights structural prominence)
=============================================================================
"""

import os
import sys
import random
import time
import argparse

# ==========================================
# 1. Argument Parsing Configuration
# ==========================================
cliParser = argparse.ArgumentParser(
    description="Manual Inception CNN for EEG Seizure Detection (Shyu 2023)"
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
    Input, Permute, Conv1D, MaxPooling1D,
    Dense, GlobalAveragePooling1D, Dropout, Concatenate,
)
from tensorflow.keras.models    import Model
from tensorflow.keras.metrics   import Recall, Precision, AUC
from tensorflow.keras.losses    import BinaryFocalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, Callback
import json

# Configure GPU memory growth to prevent TensorFlow from reserving all VRAM immediately
for activeGpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(activeGpu, True)
    except RuntimeError as runtimeErr:
        print(runtimeErr)

# ==========================================
# 3. Manual Hyperparameters Configuration
# ==========================================
stemKernelSize     = 11      # Stem Conv1D kernel size           {3, 5, 7, 11}
numBlocks          = 4       # Number of stacked Inception blocks {2 ... 5}
inceptionFilters   = 32      # Filters per branch inside block    {8, 16, 32, 64}
bottleneckSize     = 32      # Bottleneck 1x1 conv width          {4, 8, 16, 32}
spatialDropoutRate = 0.2     # Spatial dropout after each block   {0.1 ... 0.5}
mlpUnits           = 64      # Dense units in the MLP head        {16, 32, 64, 128, 256}
mlpDropoutRate     = 0.4     # Dropout rate in the MLP head       {0.2 ... 0.7}
learningRate       = 1e-4    # Adam optimizer learning rate       {5e-3, 1e-3, 5e-4, 1e-4}
focalGamma         = 1.5     # Focal loss focusing parameter      {1.0, 2.0, 3.0, 4.0}
batchSize          = 32
numEpochs          = 60      # Maximum training epochs (EarlyStopping will interrupt if needed)


# ==========================================
# 4. Directory & File Paths Definition
# ==========================================
scriptDirectory = os.path.dirname(os.path.abspath(__file__))

if modeShort == "PI":
    trainHdf5Path = os.path.join(scriptDirectory, f"Normalized_PI_Train_{channelSuffix}.h5")
    valHdf5Path   = os.path.join(scriptDirectory, f"Normalized_PI_Val_{channelSuffix}.h5")
else:
    patientSpecificHdf5Path = os.path.join(scriptDirectory, f"Normalized_PS_{channelSuffix}.h5")

modelOutputPath        = os.path.join(scriptDirectory, f"manual_inception_{modeShort}_{channelSuffix}.keras")
jsonOutputPath         = os.path.join(scriptDirectory, f"manual_params_inception_{modeShort}_{channelSuffix}.json")
checkpointOutputPath   = os.path.join(scriptDirectory, f"manual_inception_{modeShort}_{channelSuffix}_ckpt.keras")


# ==========================================
# 5. Custom Clinical Metrics Compilation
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
    """Calculates the per-epoch False Alarm Rate: FP / (FP + TN) (Equivalent to 1 - Specificity)"""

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
    """
    Calculates Youden's J Statistic: Sensitivity + Specificity - 1
    Outputs a range from [-1, 1], where 1.0 represents a perfect classifier.
    """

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
        
        positivePred     = yPredBool
        negativePred     = tf.logical_not(yPredBool)
        
        self.tp.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(yTrueBool, positivePred), tf.float32)))
        self.tn.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(negativeTrueMask, negativePred), tf.float32)))
        self.fp.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(negativeTrueMask, positivePred), tf.float32)))
        self.fn.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(yTrueBool, negativePred), tf.float32)))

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
    """Outputs model parameter counts at the start and a metrics summary at the end of training."""

    def on_train_begin(self, logs=None):
        self.startTime        = time.time()
        totalParams           = self.model.count_params()
        numTrainableParams    = int(sum(tf.size(weight).numpy() for weight in self.model.trainable_weights))
        print(f"\n  [TRAIN START]  Total params: {totalParams:,}  |  Trainable: {numTrainableParams:,}")

    def on_train_end(self, logs=None):
        elapsedTime = time.time() - self.startTime
        scoreJ      = logs.get("val_youdensj", float("nan"))
        scoreSpec   = logs.get("val_specificity", float("nan"))
        scoreFar    = logs.get("val_false_alarm_rate", float("nan"))
        scoreRecall = logs.get("val_recall", float("nan"))
        
        print(
            f"\n  [TRAIN END]  Time: {elapsedTime:.1f}s  |  "
            f"Youden's J: {scoreJ:.4f}  |  "
            f"Specificity: {scoreSpec:.4f}  |  FAR: {scoreFar:.4f}  |  "
            f"Recall: {scoreRecall:.4f}\n"
        )


# ==========================================
# 7. Data Loading & Dynamic Undersampling
# ==========================================

def loadDatasetFromHdf5(filePath, splitLabel, foldMask=None):
    """
    Loads feature epochs and targets from an HDF5 file. 
    Includes optional filtering via fold_ids to ensure strict patient-specific isolation.
    """
    if not os.path.exists(filePath):
        print(f"  FATAL ERROR: {filePath} could not be found.")
        sys.exit(1)

    print(f"  Loading {splitLabel:18s} -> {os.path.basename(filePath)} …", end=" ", flush=True)
    with h5py.File(filePath, "r") as hdf5File:
        if foldMask is not None:
            foldIds       = hdf5File["fold_ids"][:]
            targetIndices = np.where(np.isin(foldIds, foldMask))[0]
            del foldIds
            
            inputFeatures = hdf5File["epochs"][targetIndices]
            targetLabels  = hdf5File["labels"][targetIndices]
        else:
            inputFeatures = hdf5File["epochs"][:]
            targetLabels  = hdf5File["labels"][:]

    inputFeatures = inputFeatures.astype(np.float32)
    targetLabels  = targetLabels.astype(np.float32)

    numSeizures = int(targetLabels.sum())
    print(f"{inputFeatures.shape}  |  Seizure Epochs: {numSeizures:,}  |  Normal Epochs: {int(len(targetLabels) - numSeizures):,}")
    return inputFeatures, targetLabels


def balanceTrainingDataset(inputFeatures, targetLabels, targetRatio=0.3):
    """
    Dynamically undersamples the majority class (Normal = 0) in memory to hit 
    the target seizure ratio. This stops extreme imbalances from drowning out signals.
    """
    numSeizures = int(np.sum(targetLabels))
    totalEpochs = len(targetLabels)

    if numSeizures == 0 or totalEpochs == 0:
        return inputFeatures, targetLabels

    currentRatio = numSeizures / totalEpochs

    if currentRatio >= targetRatio:
        print(f"  [RAM Balancer] Current ratio ({currentRatio*100:.1f}%) meets target minimum ({targetRatio*100:.1f}%). Bypassing.")
        return inputFeatures, targetLabels

    print(f"  [RAM Balancer] Extreme class imbalance detected ({currentRatio*100:.2f}%). Initiating undersampling to {targetRatio*100:.1f}%...")

    targetNormalCount   = int(numSeizures * (1.0 - targetRatio) / targetRatio)
    seizureIndices      = np.where(targetLabels == 1)[0]
    normalIndices       = np.where(targetLabels == 0)[0]

    randomGenerator     = np.random.default_rng(randomSeed)
    chosenNormalIndices = randomGenerator.choice(normalIndices, size=targetNormalCount, replace=False)
    
    combinedIndices     = np.concatenate([seizureIndices, chosenNormalIndices])
    randomGenerator.shuffle(combinedIndices)

    balancedFeatures = inputFeatures[combinedIndices]
    balancedLabels   = targetLabels[combinedIndices]

    balancedSeizureCount = int(np.sum(balancedLabels))
    print(f"  [RAM Balancer] Success! New Train Shape: {balancedFeatures.shape}  |  "
          f"Seizure: {balancedSeizureCount:,}  Normal: {int(len(balancedLabels) - balancedSeizureCount):,}")

    del inputFeatures, targetLabels, combinedIndices, chosenNormalIndices
    import gc; gc.collect()

    return balancedFeatures, balancedLabels


# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(f"  INCEPTION CNN  |  {numChannels}-ch  |  {modeLabel}  |  MANUAL MODE")
print(f"{'='*70}\n")

if modeShort == "PI":
    trainFeatures, trainLabels = loadDatasetFromHdf5(trainHdf5Path, "TRAIN")
    valFeatures,   valLabels   = loadDatasetFromHdf5(valHdf5Path,   "VAL")
else:
    print("  [PS Mode] Enforcing strict fold isolation to prevent data leakage.")
    trainFeatures, trainLabels = loadDatasetFromHdf5(patientSpecificHdf5Path, "TRAIN (Folds 1-7)", foldMask=[1, 2, 3, 4, 5, 6, 7])
    valFeatures,   valLabels   = loadDatasetFromHdf5(patientSpecificHdf5Path, "VAL (Fold 8)",       foldMask=[8])

trainFeatures, trainLabels = balanceTrainingDataset(trainFeatures, trainLabels, targetRatio=0.3)

assert trainFeatures.shape[1] == numChannels, (
    f"Channel dimension mismatch: Expected {numChannels}, but file delivered {trainFeatures.shape[1]}"
)


# ==========================================
# 8. Model Architecture Definition (Inception)
# ==========================================

def buildInceptionBlock(tensorFlow, numFilters, bottleneckSize, blockName):
    # Branch 1: High-frequency data (Micro-spikes)
    branch1 = Conv1D(bottleneckSize, 1,  padding="same", activation="relu",
                     name=f"{blockName}_b1_bottleneck")(tensorFlow)
    branch1 = Conv1D(numFilters,     3,  padding="same", activation="relu",
                     name=f"{blockName}_b1_conv3")(branch1)

    # Branch 2: Mid-frequency data (Meso-waves)
    branch2 = Conv1D(bottleneckSize, 1,  padding="same", activation="relu",
                     name=f"{blockName}_b2_bottleneck")(tensorFlow)
    branch2 = Conv1D(numFilters,     7,  padding="same", activation="relu",
                     name=f"{blockName}_b2_conv7")(branch2)

    # Branch 3: Low-frequency shifts (Macro-rhythms)
    branch3 = Conv1D(bottleneckSize, 1,  padding="same", activation="relu",
                     name=f"{blockName}_b3_bottleneck")(tensorFlow)
    branch3 = Conv1D(numFilters,     11, padding="same", activation="relu",
                     name=f"{blockName}_b3_conv11")(branch3)

    # Branch 4: Feature prominence via spatial pooling
    branch4 = MaxPooling1D(pool_size=3, strides=1, padding="same",
                           name=f"{blockName}_b4_pool")(tensorFlow)
    branch4 = Conv1D(bottleneckSize, 1, padding="same", activation="relu",
                     name=f"{blockName}_b4_bottleneck")(branch4)

    return Concatenate(axis=-1, name=f"{blockName}_concat")([branch1, branch2, branch3, branch4])


def buildInceptionModel():
    modelInput = Input(shape=(numChannels, 256), name="EEG_Raw_Input")
    tensorFlow = Permute((2, 1), name="Temporal_Permute")(modelInput)           # Rotates shape to (256, numChannels)

    tensorFlow = Conv1D(filters=16, kernel_size=stemKernelSize, padding="same",
                        activation="relu", name=f"Stem_Conv{stemKernelSize}")(tensorFlow)

    for blockIndex in range(numBlocks):
        tensorFlow = buildInceptionBlock(
            tensorFlow,
            numFilters=inceptionFilters,
            bottleneckSize=bottleneckSize,
            blockName=f"Inception_{blockIndex}",
        )
        tensorFlow = MaxPooling1D(pool_size=2, name=f"MaxPool_{blockIndex}")(tensorFlow)
        tensorFlow = Dropout(spatialDropoutRate, name=f"SpatialDrop_{blockIndex}")(tensorFlow)

    tensorFlow  = GlobalAveragePooling1D(name="GlobalAvgPool")(tensorFlow)
    tensorFlow  = Dense(mlpUnits, activation="relu", name="MLP_Hidden")(tensorFlow)
    tensorFlow  = Dropout(mlpDropoutRate, name="MLP_Dropout")(tensorFlow)

    modelOutput = Dense(1, activation="sigmoid", name="Seizure_Probability")(tensorFlow)

    compiledModel = Model(inputs=modelInput, outputs=modelOutput, name="Inception_EEG_Detector")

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


# ==========================================
# 9. Build & Display Model Summary
# ==========================================
print("\n  Initializing model with the following configuration:")
print(f"  {'─'*50}")
print(f"  Stem Kernel        : {stemKernelSize}")
print(f"  Inception Blocks   : {numBlocks}")
print(f"  Inception Filters  : {inceptionFilters}")
print(f"  Bottleneck Size    : {bottleneckSize}")
print(f"  Spatial Dropout    : {spatialDropoutRate}")
print(f"  MLP Units          : {mlpUnits}")
print(f"  MLP Dropout        : {mlpDropoutRate}")
print(f"  Learning Rate      : {learningRate}")
print(f"  Focal Loss Gamma   : {focalGamma}")
print(f"  Batch Size         : {batchSize}")
print(f"  Max Epochs         : {numEpochs}")
print(f"  {'─'*50}\n")

mainModel = buildInceptionModel()
mainModel.summary()


# ==========================================
# 10. Model Training Execution
# ==========================================
earlyStoppingCallback = EarlyStopping(
    monitor="val_youdensj",
    mode="max",
    patience=8,
    restore_best_weights=True,
    verbose=1,
)

modelCheckpointCallback = ModelCheckpoint(
    filepath=checkpointOutputPath,
    monitor="val_youdensj",
    mode="max",
    save_best_only=True,
    verbose=1,
)

print(f"  Initiating Training Phase (EarlyStopping patience=8 on val_youdensj) …\n")
trainStartTime = time.time()

trainingHistory = mainModel.fit(
    x=trainFeatures,
    y=trainLabels,
    validation_data=(valFeatures, valLabels),
    batch_size=batchSize,
    epochs=numEpochs,
    callbacks=[earlyStoppingCallback, modelCheckpointCallback, TrainingLogger()],
    verbose=2,
)

totalTrainingDuration = time.time() - trainStartTime

del trainFeatures, trainLabels
import gc; gc.collect()


# ==========================================
# 11. Metrics Export and Artifact Saving
# ==========================================
print("\n" + "="*70)
print("  TRAINING CYCLE COMPLETED")
print("="*70)

countTotalParams        = mainModel.count_params()
countTrainableParams    = sum(int(tf.size(weight).numpy()) for weight in mainModel.trainable_weights)
countNonTrainableParams = countTotalParams - countTrainableParams

# Best validation metrics (derived from the epoch that triggered restore_best_weights)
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
  │  Total Parameters     : {countTotalParams:>10,}              │
  │  Trainable Parameters : {countTrainableParams:>10,}              │
  │  Frozen Parameters    : {countNonTrainableParams:>10,}              │
  └─────────────────────────────────────────────────────┘

  Peak Validation Metrics (Epoch {bestEpochIndex + 1})
  {'─'*50}
  Youden's J Score   : {scoreBestJ:.4f}
  Sensitivity        : {scoreBestRec:.4f}
  Specificity        : {scoreBestSpec:.4f}
  False Alarm Rate   : {scoreBestFar:.4f}
  AUC-PR             : {scoreBestAuc:.4f}
  {'─'*50}
  Total training time: {totalTrainingDuration / 60:.1f} minutes
""")

mainModel.save(modelOutputPath)
print(f"  Model successfully saved to -> {modelOutputPath}")

exportReport = {
    "stemKernelSize":            stemKernelSize,
    "numBlocks":                 numBlocks,
    "inceptionFilters":          inceptionFilters,
    "bottleneckSize":            bottleneckSize,
    "spatialDropoutRate":        spatialDropoutRate,
    "mlpUnits":                  mlpUnits,
    "mlpDropoutRate":            mlpDropoutRate,
    "learningRate":              learningRate,
    "focalGamma":                focalGamma,
    "batchSize":                 batchSize,
    "epochsProcessed":           len(trainingHistory.history["val_youdensj"]),
    "bestEpoch":                 bestEpochIndex + 1,
    "bestValYoudensJ":           round(scoreBestJ, 4),
    "bestValSensitivity":        round(scoreBestRec, 4),
    "bestValSpecificity":        round(scoreBestSpec, 4),
    "bestValFalseAlarmRate":     round(scoreBestFar, 4),
    "bestValAucPr":              round(scoreBestAuc, 4),
    "executionMode":             modeLabel,
    "channelCount":              numChannels,
    "totalParameters":           countTotalParams,
    "trainableParameters":       countTrainableParams,
    "frozenParameters":          countNonTrainableParams,
    "trainingDurationSeconds":   round(totalTrainingDuration, 2),
    "trainingDurationMinutes":   round(totalTrainingDuration / 60, 2),
}

with open(jsonOutputPath, "w") as outputFileHandler:
    json.dump(exportReport, outputFileHandler, indent=4)

print(f"  Configuration report exported to -> {jsonOutputPath}")