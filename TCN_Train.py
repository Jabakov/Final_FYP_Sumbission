"""
=============================================================================
Temporal Convolutional Network — EEG Seizure Detection
=============================================================================
Description:
An end-to-end Causal Temporal Convolutional Network (TCN) trained directly 
on raw, normalized EEG epochs. This architecture utilizes dilated convolutions 
to capture long-range temporal dependencies without the sequential processing 
bottleneck of LSTMs.

Optimization Strategy (Bayesian):
  Objective: Maximize val_youdensj (Sensitivity + Specificity - 1)
  The network's receptive field, filter counts, and classifier configurations 
  are autonomously tuned using Keras Tuner's Bayesian Optimization engine.
=============================================================================
"""

import os
import sys
import random
import time
import argparse
import warnings

# Suppress the scikit-learn Gaussian Process convergence warning triggered by keras-tuner.
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ==========================================
# 1. Argument Parsing Configuration
# ==========================================
cliParser = argparse.ArgumentParser(
    description="Bayesian-Optimized TCN for EEG Seizure Detection"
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
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '3'

random.seed(randomSeed)

import numpy as np
import h5py
import tensorflow as tf

np.random.seed(randomSeed)
tf.random.set_seed(randomSeed)

from tensorflow.keras.layers import Input, Permute, Conv1D, Dense, LayerNormalization, Add, Dropout, Multiply, Softmax, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.metrics import Recall, Precision, AUC
from tensorflow.keras.losses import BinaryFocalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping, Callback
import keras_tuner as kt
import json

# Configure GPU memory growth to prevent TensorFlow from allocating all VRAM upfront
availableGpus = tf.config.list_physical_devices('GPU')
if availableGpus:
    try:
        for gpuDevice in availableGpus:
            tf.config.experimental.set_memory_growth(gpuDevice, True)
        print("Logical GPUs initialized with dynamic memory growth enabled.")
    except RuntimeError as runtimeErr:
        print(runtimeErr)


# ==========================================
# 3. Custom Clinical Metrics Compilation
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
# 4. Optimization Logging Callback
# ==========================================

class TrialLogger(Callback):
    """Outputs model parameter counts at the start of each trial and elapsed time upon completion."""
    def on_train_begin(self, logs=None):
        self.startTime        = time.time()
        totalParams           = self.model.count_params()
        numTrainableParams    = int(sum(tf.size(weight).numpy() for weight in self.model.trainable_weights))
        print(f"\n  [TRIAL START]  Total params: {totalParams:,}  |  Trainable: {numTrainableParams:,}")

    def on_train_end(self, logs=None):
        elapsedTime = time.time() - self.startTime
        scoreJ      = logs.get("val_youdensj", float("nan"))
        scoreSpec   = logs.get("val_specificity", float("nan"))
        scoreFar    = logs.get("val_false_alarm_rate", float("nan"))
        scoreRecall = logs.get("val_recall", float("nan"))
        
        print(
            f"  [TRIAL END]  Time: {elapsedTime:.1f}s  |  "
            f"Youden's J: {scoreJ:.4f}  |  "
            f"Specificity: {scoreSpec:.4f}  |  FAR: {scoreFar:.4f}  |  "
            f"Recall: {scoreRecall:.4f}\n"
        )


# ==========================================
# 5. Data Loading & Dynamic Undersampling
# ==========================================

scriptDirectory = os.path.dirname(os.path.abspath(__file__))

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
    print(f"{inputFeatures.shape}  |  Seizure Epochs: {numSeizures:,}  |  Normal Epochs: {int(len(targetLabels)-numSeizures):,}")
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
    
    # Bypass if the dataset is already balanced sufficiently
    if currentRatio >= targetRatio:
        print(f"  [RAM Balancer] Current ratio ({currentRatio*100:.1f}%) meets target minimum ({targetRatio*100:.1f}%). Bypassing.")
        return inputFeatures, targetLabels 
        
    print(f"  [RAM Balancer] Extreme class imbalance detected ({currentRatio*100:.2f}%). Initiating undersampling to {targetRatio*100:.1f}%...")
    
    # Compute the precise count of normal epochs needed to satisfy the target ratio
    targetNormalCount = int(numSeizures * (1.0 - targetRatio) / targetRatio)
    
    seizureIndices = np.where(targetLabels == 1)[0]
    normalIndices  = np.where(targetLabels == 0)[0]
    
    randomGenerator     = np.random.default_rng(randomSeed)
    chosenNormalIndices = randomGenerator.choice(normalIndices, size=targetNormalCount, replace=False)
    
    # Assemble and securely shuffle the final combined indices
    combinedIndices = np.concatenate([seizureIndices, chosenNormalIndices])
    randomGenerator.shuffle(combinedIndices)
    
    balancedFeatures = inputFeatures[combinedIndices]
    balancedLabels   = targetLabels[combinedIndices]
    
    balancedSeizureCount = int(np.sum(balancedLabels))
    print(f"  [RAM Balancer] Success! New Train Shape: {balancedFeatures.shape} | Seizure: {balancedSeizureCount:,}  Normal: {int(len(balancedLabels)-balancedSeizureCount):,}")
    
    return balancedFeatures, balancedLabels


print(f"\n{'='*70}")
print(f"  TCN ARCHITECTURE INITIALIZATION  |  {numChannels}-ch  |  {modeLabel}")
print(f"{'='*70}\n")

if modeShort == "PI":
    trainHdf5Path = os.path.join(scriptDirectory, f"Normalized_PI_Train_{channelSuffix}.h5")
    valHdf5Path   = os.path.join(scriptDirectory, f"Normalized_PI_Val_{channelSuffix}.h5")
    
    trainFeatures, trainLabels = loadDatasetFromHdf5(trainHdf5Path, "TRAIN")
    valFeatures,   valLabels   = loadDatasetFromHdf5(valHdf5Path,   "VAL")
else:
    patientSpecificHdf5Path = os.path.join(scriptDirectory, f"Normalized_PS_{channelSuffix}.h5")
    print("  [PS Mode] Enforcing strict fold isolation to prevent data leakage.")
    
    trainFeatures, trainLabels = loadDatasetFromHdf5(patientSpecificHdf5Path, "TRAIN (Folds 1-7)", foldMask=[1, 2, 3, 4, 5, 6, 7])
    valFeatures,   valLabels   = loadDatasetFromHdf5(patientSpecificHdf5Path, "VAL (Fold 8)", foldMask=[8])

# Apply RAM-balancer strictly to the training split
trainFeatures, trainLabels = balanceTrainingDataset(trainFeatures, trainLabels, targetRatio=0.3)

assert trainFeatures.shape[1] == numChannels, f"Channel dimension mismatch: Expected {numChannels}, but file delivered {trainFeatures.shape[1]}"

batchSize  = 64
inputShape = (trainFeatures.shape[1], trainFeatures.shape[2])


# ==========================================
# 6. Model Architecture Definition (TCN)
# ==========================================

def buildTcnModel(hyperParameters):
    modelInput = Input(shape=inputShape, name="EEG_Raw_Input")
    tensorFlow = Permute((2, 1), name="Temporal_Permute")(modelInput)

    # --- Hyperparameter Search Space Bounds ---
    filterCount            = hyperParameters.Choice('num_filters', values=[32, 64])
    receptiveFieldStrategy = hyperParameters.Choice('receptive_field', values=['full_epoch', 'half_epoch', 'quarter_epoch'])
    
    if receptiveFieldStrategy == 'full_epoch':
        kernelSize, dilationDepth = 5, 6
    elif receptiveFieldStrategy == 'half_epoch':
        kernelSize, dilationDepth = 5, 5
    else: # quarter_epoch
        kernelSize, dilationDepth = 3, 5
        
    dilationRates = [2**index for index in range(dilationDepth)]
    
    dropoutTcn    = hyperParameters.Float('tcn_dropout', min_value=0.2, max_value=0.5, step=0.1)
    dropoutMlp    = hyperParameters.Float('drop_mlp', min_value=0.3, max_value=0.6, step=0.1)
    mlpUnitsCount = hyperParameters.Int('mlp_units', min_value=32, max_value=128, step=32)
    learningRate  = hyperParameters.Choice('learning_rate', values=[1e-3, 5e-4])
    focalGamma    = hyperParameters.Choice('focal_gamma', values=[1.0, 2.0, 3.0, 4.0])

    # --- TCN Dilated Convolution Loop ---
    tcnDataStream = tensorFlow
    
    for levelIndex, dilationRate in enumerate(dilationRates):
        residualInput = tcnDataStream
        
        tcnDataStream = Conv1D(
            filters=filterCount, 
            kernel_size=kernelSize, 
            padding='causal', 
            dilation_rate=dilationRate,
            activation='relu',
            name=f"Dilated_Conv_Level_{levelIndex}"
        )(tcnDataStream)
        
        tcnDataStream = LayerNormalization(epsilon=1e-6)(tcnDataStream)
        tcnDataStream = Dropout(dropoutTcn)(tcnDataStream)
        
        if residualInput.shape[-1] != filterCount:
            residualInput = Conv1D(filters=filterCount, kernel_size=1, padding='same', name=f"Res_Match_{levelIndex}")(residualInput)
        
        tcnDataStream = Add(name=f"Residual_Add_{levelIndex}")([residualInput, tcnDataStream])

    # --- Temporal Compression & Classification Head ---
    # Replaces GlobalAveragePooling1D to dynamically highlight critical temporal features
    attentionScores    = Dense(1, activation='tanh', name="Attention_Scoring")(tcnDataStream)
    attentionWeights   = Softmax(axis=1, name="Temporal_Attention_Weights")(attentionScores)
    weightedDataStream = Multiply(name="Attention_Multiply")([tcnDataStream, attentionWeights])
    
    # Collapse the temporal dimension using the weighted sum
    globalContextVector = Lambda(
        lambda vector: tf.reduce_sum(vector, axis=1), 
        output_shape=lambda inShape: (inShape[0], inShape[2]),
        name="Context_Vector"
    )(weightedDataStream)
    
    # MLP Classification Head
    mlpHiddenLayer = Dense(mlpUnitsCount, activation='relu', name="Classifier_Hidden")(globalContextVector)
    mlpDropout     = Dropout(dropoutMlp)(mlpHiddenLayer)
    finalOutput    = Dense(1, activation='sigmoid', name="Final_Diagnosis")(mlpDropout)

    compiledModel = Model(inputs=modelInput, outputs=finalOutput)

    compiledModel.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learningRate),
        loss=BinaryFocalCrossentropy(gamma=focalGamma),
        metrics=[
            YoudensJ(name="youdensj"),
            Specificity(name="specificity"),
            FalseAlarmRate(name="false_alarm_rate"),
            Recall(name="recall"),
            Precision(name="precision"),
            AUC(name='auc')
        ]
    )
    
    return compiledModel


# ==========================================
# 7. Bayesian Hyperparameter Optimization
# ==========================================
print(f"\n  Initializing Bayesian Optimization Engine …")
print(f"  Target Goal : MAXIMIZE val_youdensj (Sensitivity + Specificity - 1)")
print(f"  Monitors    : val_specificity (Maximized) | val_false_alarm_rate (Minimized)\n")

logsDirectory = os.path.join(scriptDirectory, 'tcn_tuning_logs')
projectName   = f'tcn_{modeShort}_{channelSuffix}_optimization'

kerasTuner = kt.BayesianOptimization(
    buildTcnModel,
    objective=kt.Objective('val_youdensj', direction='max'),
    max_trials=40,          
    num_initial_points=5,   
    directory=logsDirectory,
    project_name=projectName,
    overwrite=True,
    seed=randomSeed
)

kerasTuner.search_space_summary()

earlyStoppingCallback = EarlyStopping(
    monitor='val_youdensj',
    mode='max',
    patience=6,             
    restore_best_weights=True,
    verbose=1
)

print("  Launching hyperparameter exploration …")
searchStartTime = time.time()

kerasTuner.search(
    x=trainFeatures,
    y=trainLabels,
    validation_data=(valFeatures, valLabels),
    batch_size=batchSize,
    epochs=100, 
    callbacks=[earlyStoppingCallback, TrialLogger()],
    verbose=2 
)

totalSearchTime = time.time() - searchStartTime


# ==========================================
# 8. Model Extraction and Artifact Saving
# ==========================================
print("\n" + "="*70)
print("  OPTIMIZATION SEQUENCE COMPLETED")
print("="*70)

bestHyperParameters = kerasTuner.get_best_hyperparameters(num_trials=1)[0]
championModel       = kerasTuner.get_best_models(num_models=1)[0]

championModel.summary()

# --- Parameter Architecture Audit ---
countTotalParams        = championModel.count_params()
countTrainableParams    = sum(int(tf.size(weight).numpy()) for weight in championModel.trainable_weights)
countNonTrainableParams = countTotalParams - countTrainableParams

print(f"""
  ┌─────────────────────────────────────────────────────┐
  │  CHAMPION MODEL ARCHITECTURE AUDIT                  │
  ├─────────────────────────────────────────────────────┤
  │  Total Parameters     : {countTotalParams:>10,}              │
  │  Trainable Parameters : {countTrainableParams:>10,}              │
  │  Frozen Parameters    : {countNonTrainableParams:>10,}              │
  └─────────────────────────────────────────────────────┘
""")

receptiveFieldStrategy = bestHyperParameters.get('receptive_field')
if receptiveFieldStrategy == 'full_epoch':
    optimalKernelSize, optimalDilationDepth = 5, 6
elif receptiveFieldStrategy == 'half_epoch':
    optimalKernelSize, optimalDilationDepth = 5, 5
else:
    optimalKernelSize, optimalDilationDepth = 3, 5

print(f"""  Champion Hyperparameter Configuration ({numChannels}-ch | {modeLabel})
  ─────────────────────────────────────────────────────
  TCN Filters        : {bestHyperParameters.get('num_filters')}
  Receptive Field    : {receptiveFieldStrategy} (Kernel: {optimalKernelSize}, Depth: {optimalDilationDepth})
  TCN Dropout        : {bestHyperParameters.get('tcn_dropout')}
  MLP Units          : {bestHyperParameters.get('mlp_units')}
  MLP Dropout        : {bestHyperParameters.get('drop_mlp')}
  Learning Rate      : {bestHyperParameters.get('learning_rate')}
  Focal Loss Gamma   : {bestHyperParameters.get('focal_gamma')}
  ─────────────────────────────────────────────────────
  Total search runtime : {totalSearchTime / 60:.1f} minutes
""")

championSavePath = os.path.join(scriptDirectory, f'best_tcn_{modeShort}_{channelSuffix}_TUNED.keras')
championModel.save(championSavePath)
print(f"  Champion model successfully saved to -> {championSavePath}")

jsonOutputPath = os.path.join(scriptDirectory, f"best_params_tcn_{modeShort}_{channelSuffix}.json")

exportReport = {**bestHyperParameters.values,
                "executionMode":           modeLabel,
                "channelCount":            numChannels,
                "totalParameters":         countTotalParams,
                "trainableParameters":     countTrainableParams,
                "frozenParameters":        countNonTrainableParams,
                "totalSearchTimeSeconds":  round(totalSearchTime, 2),
                "totalSearchTimeMinutes":  round(totalSearchTime / 60, 2)}

with open(jsonOutputPath, "w") as outputFileHandler:
    json.dump(exportReport, outputFileHandler, indent=4)

print(f"  Configuration report exported to -> {jsonOutputPath}")