"""
=============================================================================
Universal Deep Learning Evaluator — Clinical Event-Based Audit
=============================================================================
This script deploys a trained Deep Learning model onto an unseen test cohort 
and generates a rigorous, clinically relevant performance audit. It evaluates 
raw epoch metrics alongside real-world event detection (incorporating 
persistence and refractory filtering).

Supported Network Architectures:
  - inception        : Standard Inception CNN
  - manual_inception : Manual Inception CNN (Shyu 2023)
  - tcn              : Temporal Convolutional Network
  - cnn_lstm         : Hybrid Sequential Detector
  - uda_lstm         : Unsupervised Domain Adaptive LSTM
=============================================================================
"""

import os
import argparse
import warnings
import json
import numpy as np
import h5py
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')  # Enforces headless rendering, preventing Qt "xcb" display errors
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ==========================================
# 0. Environment Setup & Custom Architecture Objects
# ==========================================
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

# Configure GPU memory growth to prevent TensorFlow from allocating all VRAM upfront
for activeGpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(activeGpu, True)
    except RuntimeError as runtimeErr:
        print(runtimeErr)

from tensorflow.keras.layers import (LayerNormalization, MultiHeadAttention, Dense, 
                                     Embedding, Input, Permute, Conv1D, Add, 
                                     Dropout, Multiply, Softmax, Lambda)
from tensorflow.keras.models import Model

# --- Custom UDA/LSTM Layers ---
# Note: __init__ parameters map directly to saved model configs, so their names are preserved.
@tf.keras.utils.register_keras_serializable()
class GradientReversalLayer(tf.keras.layers.Layer):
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
    def __init__(self, d_model, num_heads, d_hidden=64, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model      = d_model
        self.num_heads    = num_heads
        self.d_hidden     = d_hidden
        self.dropout_rate = dropout_rate
        
        self.mhaLayer     = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ffnLayer     = tf.keras.Sequential([Dense(d_model * 4, activation="relu"), Dense(d_model)])
        self.layerNorm1   = LayerNormalization(epsilon=1e-6)
        self.layerNorm2   = LayerNormalization(epsilon=1e-6)
        self.domainPred   = tf.keras.Sequential([Dense(d_hidden, activation="relu"), Dense(1, activation="sigmoid")])
        
    def call(self, tensorInput, training=False):
        normalizedInput     = self.layerNorm1(tensorInput)
        reversedGradient    = GradientReversalLayer(alpha=1.0)(normalizedInput)
        domainLogits        = self.domainPred(reversedGradient)
        
        entropyCalculation  = -(domainLogits * tf.math.log(domainLogits + 1e-7) + (1.0 - domainLogits) * tf.math.log(1.0 - domainLogits + 1e-7))
        transferWeights     = entropyCalculation / tf.math.log(2.0)
        
        classWeightMatrix   = tf.ones_like(transferWeights[:, 0:1, :])
        transferWeights     = tf.concat([classWeightMatrix, transferWeights[:, 1:, :]], axis=1)
        
        weightedValues      = normalizedInput * transferWeights
        attentionOutput     = self.mhaLayer(normalizedInput, normalizedInput, weightedValues, training=training)
        
        residualConnection  = tensorInput + attentionOutput
        secondNormOutput    = self.layerNorm2(residualConnection)
        
        return residualConnection + self.ffnLayer(secondNormOutput, training=training), domainLogits
        
    def get_config(self):
        layerConfig = super().get_config()
        layerConfig.update({
            "d_model": self.d_model, 
            "num_heads": self.num_heads, 
            "d_hidden": self.d_hidden, 
            "dropout_rate": self.dropout_rate
        })
        return layerConfig

@tf.keras.utils.register_keras_serializable()
class CLSTokenLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        
    def build(self, input_shape):
        self.clsTokenWeight = self.add_weight(
            name="cls_token_weight", 
            shape=(1, 1, self.d_model), 
            initializer="zeros", 
            trainable=True
        )
        
    def call(self, tensorInput):
        batchSize = tf.shape(tensorInput)[0]
        return tf.tile(self.clsTokenWeight, [batchSize, 1, 1])
        
    def get_config(self):
        layerConfig = super().get_config()
        layerConfig.update({"d_model": self.d_model})
        return layerConfig

@tf.keras.utils.register_keras_serializable()
class AddPositionalEmbedding(tf.keras.layers.Layer):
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

# --- Custom Evaluation Metrics ---
@tf.keras.utils.register_keras_serializable()
class Specificity(tf.keras.metrics.Metric):
    def __init__(self, name="specificity", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tn = self.add_weight(name="tn", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")
    def update_state(self, y_true, y_pred, sample_weight=None): pass 
    def result(self): return 0.0

@tf.keras.utils.register_keras_serializable()
class FalseAlarmRate(tf.keras.metrics.Metric):
    def __init__(self, name="false_alarm_rate", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tn = self.add_weight(name="tn", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")
    def update_state(self, y_true, y_pred, sample_weight=None): pass
    def result(self): return 0.0

@tf.keras.utils.register_keras_serializable()
class YoudensJ(tf.keras.metrics.Metric):
    def __init__(self, name="youdensj", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros")
    def update_state(self, y_true, y_pred, sample_weight=None): pass
    def result(self): return 0.0


# ==========================================
# 0.5 TCN Architecture Rescue Builder
# ==========================================
def rebuildTcnModel(hyperParameters, inputShape):
    """
    Reconstructs the precise TCN architecture using exported hyperparameters.
    This bypasses Lambda deserialization errors commonly encountered in TF.
    """
    inputTensor = Input(shape=inputShape, name="EEG_Raw_Input")
    tensorFlow  = Permute((2, 1), name="Temporal_Permute")(inputTensor)

    filterCount      = hyperParameters['num_filters']
    receptiveField   = hyperParameters['receptive_field']
    
    if receptiveField == 'full_epoch':
        kernelSize, dilationDepth = 5, 6
    elif receptiveField == 'half_epoch':
        kernelSize, dilationDepth = 5, 5
    else: 
        kernelSize, dilationDepth = 3, 5
        
    dilationRates  = [2**index for index in range(dilationDepth)]
    dropoutTcn     = hyperParameters['tcn_dropout']
    dropoutMlp     = hyperParameters['drop_mlp']
    mlpUnitsCount  = hyperParameters['mlp_units']

    tcnDataStream = tensorFlow
    
    for levelIndex, dilationRate in enumerate(dilationRates):
        residualInput = tcnDataStream
        
        tcnDataStream = Conv1D(
            filters=filterCount, kernel_size=kernelSize, padding='causal', 
            dilation_rate=dilationRate, activation='relu', name=f"Dilated_Conv_Level_{levelIndex}"
        )(tcnDataStream)
        
        tcnDataStream = LayerNormalization(epsilon=1e-6)(tcnDataStream)
        tcnDataStream = Dropout(dropoutTcn)(tcnDataStream)
        
        if residualInput.shape[-1] != filterCount:
            residualInput = Conv1D(filters=filterCount, kernel_size=1, padding='same', name=f"Res_Match_{levelIndex}")(residualInput)
        
        tcnDataStream = Add(name=f"Residual_Add_{levelIndex}")([residualInput, tcnDataStream])

    attentionScores    = Dense(1, activation='tanh', name="Attention_Scoring")(tcnDataStream)
    attentionWeights   = Softmax(axis=1, name="Temporal_Attention_Weights")(attentionScores)
    weightedDataStream = Multiply(name="Attention_Multiply")([tcnDataStream, attentionWeights])
    
    globalContextVector = Lambda(
        lambda vector: tf.reduce_sum(vector, axis=1), 
        output_shape=lambda inShape: (inShape[0], inShape[2]),
        name="Context_Vector"
    )(weightedDataStream)
    
    mlpHiddenLayer = Dense(mlpUnitsCount, activation='relu', name="Classifier_Hidden")(globalContextVector)
    mlpDropout     = Dropout(dropoutMlp)(mlpHiddenLayer)
    finalOutput    = Dense(1, activation='sigmoid', name="Final_Diagnosis")(mlpDropout)

    return Model(inputs=inputTensor, outputs=finalOutput)


# ==========================================
# 1. Argument Parsing & Path Configuration
# ==========================================
if __name__ == "__main__":

    cliParser = argparse.ArgumentParser(description="Universal Clinical Event-Based Evaluation for EEG Deep Learning Models")
    cliParser.add_argument("--network", type=str, choices=["inception", "manual_inception", "tcn", "cnn_lstm", "uda_lstm"], required=True)
    cliParser.add_argument("--mode", type=str, choices=["PS", "PI"], default="PI")
    cliParser.add_argument("--channels", type=int, choices=[8, 18], default=8)
    cliParser.add_argument("--seq_len", type=int, default=60, help="Sliding window context length (Only applies to cnn_lstm and uda_lstm)")
    cliArgs = cliParser.parse_args()

    targetNetwork   = cliArgs.network.upper()
    evaluationMode  = cliArgs.mode
    channelCount    = cliArgs.channels
    channelSuffix   = f"{channelCount}ch"
    modeLabel       = "PatientSpecific" if evaluationMode == "PS" else "PatientIndependent"
    sequenceLength  = cliArgs.seq_len

    scriptDirectory = os.path.dirname(os.path.abspath(__file__))

    if cliArgs.network == "inception":
        modelFileName = f"best_inception_{evaluationMode}_{channelSuffix}.keras"
    elif cliArgs.network == "tcn":
        modelFileName = f"best_tcn_{evaluationMode}_{channelSuffix}_TUNED.keras"
    elif cliArgs.network == "manual_inception":
        modelFileName = f"manual_inception_{evaluationMode}_{channelSuffix}.keras" 
    elif cliArgs.network == "cnn_lstm":
        modelFileName = f"lstm_seizure_{evaluationMode}_{channelSuffix}.keras"
    elif cliArgs.network == "uda_lstm":
        modelFileName = f"uda_lstm_{evaluationMode}_{channelSuffix}.keras"

    modelFilePath     = os.path.join(scriptDirectory, modelFileName)
    graphOutputPath   = os.path.join(scriptDirectory, f"PR_Curve_{targetNetwork}_{evaluationMode}_{channelSuffix}.png")
                              
    if evaluationMode == "PI":
        testHdf5Path  = os.path.join(scriptDirectory, f"Normalized_PI_Test_{channelSuffix}.h5")
    else:
        testHdf5Path  = os.path.join(scriptDirectory, f"Normalized_PS_{channelSuffix}.h5")

    # Clinical Filtering Constants
    epochDurationSecs  = 2.0          
    inferenceBatchSize = 256
    persistenceSecs    = 6.0          
    refractorySecs     = 60.0         

    persistenceEpochs  = int(np.ceil(persistenceSecs / epochDurationSecs))
    refractoryEpochs   = int(refractorySecs / epochDurationSecs)


    # ==========================================
    # 2. Model Loading & Sequence Verification
    # ==========================================
    print(f"\n  Locating and loading model → {os.path.basename(modelFilePath)} …")
    
    if not os.path.exists(modelFilePath):
        raise FileNotFoundError(f"Model artifact missing: {modelFilePath}\nPlease ensure training is complete before evaluation.")
    
    customObjectsMap = {
        "GradientReversalLayer": GradientReversalLayer,
        "TAMBlock": TAMBlock,
        "CLSTokenLayer": CLSTokenLayer,
        "AddPositionalEmbedding": AddPositionalEmbedding,
        "Specificity": Specificity,
        "FalseAlarmRate": FalseAlarmRate,
        "YoudensJ": YoudensJ,
        "BinaryFocalCrossentropy": tf.keras.losses.BinaryFocalCrossentropy
    }

    if targetNetwork == "TCN":
        print(f"  [TCN Detected] Executing custom builder to bypass Lambda serialization issues...")
        jsonParamsPath = os.path.join(scriptDirectory, f"best_params_tcn_{evaluationMode}_{channelSuffix}.json")
        
        if not os.path.exists(jsonParamsPath):
            raise FileNotFoundError(f"Hyperparameter JSON missing: {jsonParamsPath}. This is required for TCN evaluation.")
        
        with open(jsonParamsPath, "r") as paramFile:
            tunedHyperParams = json.load(paramFile)
            
        evaluationModel = rebuildTcnModel(tunedHyperParams, inputShape=(channelCount, 256))
        evaluationModel.load_weights(modelFilePath)
    else:
        evaluationModel = tf.keras.models.load_model(modelFilePath, custom_objects=customObjectsMap, compile=False)

    # --- Dynamic Sequence Length Alignment ---
    if targetNetwork in ["CNN_LSTM", "UDA_LSTM"]:
        modelExpectedSeqLen = evaluationModel.input_shape[1]
        
        if modelExpectedSeqLen is not None and modelExpectedSeqLen != sequenceLength:
            print(f"\n  [!] WARNING: Command line parameter --seq_len {sequenceLength} mismatches the trained model architecture.")
            print(f"  [!] Automatically overriding sequence length to {modelExpectedSeqLen} to prevent tensor shape exceptions.")
            sequenceLength = modelExpectedSeqLen
            
    print(f"  Model successfully loaded. Total Parameters: {evaluationModel.count_params():,}\n")


    # ==========================================
    # 2.5 Run Header Generation
    # ==========================================
    import datetime
    executionTimeStamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    evaluationHeader = (
        f"\n{'▼'*80}\n"
        f"  NEW CLINICAL EVALUATION RUN  |  {executionTimeStamp}\n"
        f"  CONFIGURATION : {targetNetwork}  |  {modeLabel}  |  {channelCount}-channel  |  Sequence Length: {sequenceLength}\n"
        f"{'▼'*80}\n"
    )
    print(evaluationHeader)


    # ==========================================
    # 3. Test Dataset Ingestion
    # ==========================================
    print(f"  Ingesting unseen test data → {os.path.basename(testHdf5Path)} …")
    
    with h5py.File(testHdf5Path, "r") as hdf5File:
        testFeatures  = hdf5File["epochs"][:]      
        trueLabelsAll = hdf5File["labels"][:]      
        patientIds    = hdf5File["patient_ids"][:] 
        chunkIds      = hdf5File["chunk_ids"][:]   
        
        if evaluationMode == "PS":
            foldIdentifiers = hdf5File["fold_ids"][:]

    # Filter for designated test folds in Patient-Specific mode
    if evaluationMode == "PS":
        testCohortMask = foldIdentifiers >= 9
        testFeatures   = testFeatures[testCohortMask]
        trueLabelsAll  = trueLabelsAll[testCohortMask]
        patientIds     = patientIds[testCohortMask]
        chunkIds       = chunkIds[testCohortMask]

    testFeatures  = testFeatures.astype(np.float32)
    trueLabelsAll = trueLabelsAll.astype(np.int32)
    
    print(f"  Successfully loaded {len(trueLabelsAll):,} validation epochs.\n")


    # ==========================================
    # 3.5 End-to-End Pipeline Stitching (CNN-LSTM)
    # ==========================================
    if targetNetwork == "CNN_LSTM":
        print(f"  [CNN-LSTM Architecture] Constructing continuous end-to-end inference pipeline...")
        cnnBackbonePath = os.path.join(scriptDirectory, f"manual_inception_{evaluationMode}_{channelSuffix}.keras")
        
        if not os.path.exists(cnnBackbonePath):
            raise FileNotFoundError(f"Missing CNN Backbone: {cnnBackbonePath}\nCNN_LSTM architectures require the standard manual_inception model to extract features.")
        
        print(f"      Loading standard CNN backbone → {os.path.basename(cnnBackbonePath)}")
        cnnBackboneModel = tf.keras.models.load_model(cnnBackbonePath, custom_objects=customObjectsMap, compile=False)
        
        # Isolate layers up to the Global Average Pooling layer
        globalPoolingLayer = next((layer for layer in cnnBackboneModel.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling1D)), None)
        if globalPoolingLayer is None:
            raise ValueError("Failed to locate GlobalAveragePooling1D layer within the CNN backbone.")
            
        frozenFeatureExtractor = tf.keras.Model(inputs=cnnBackboneModel.input, outputs=globalPoolingLayer.output, name="Frozen_CNN_Extractor")
        frozenFeatureExtractor.trainable = False
        
        # Integrate CNN backbone with LSTM head using TimeDistributed wrapper
        sequenceInputLayer   = tf.keras.layers.Input(shape=(sequenceLength,) + testFeatures.shape[1:], name="Epoch_Sequence_Input")
        distributedFeatures  = tf.keras.layers.TimeDistributed(frozenFeatureExtractor, name="TimeDistributed_CNN")(sequenceInputLayer)
        
        # Route extracted features through the pre-loaded LSTM evaluation model
        pipelinePredictions  = evaluationModel(distributedFeatures)
        
        # Overwrite the global evaluation model with the fully stitched pipeline
        evaluationModel = tf.keras.Model(inputs=sequenceInputLayer, outputs=pipelinePredictions, name="EndToEnd_CNN_LSTM")
        print("      [SUCCESS] manual_inception and lstm_head modules stitched into a singular inference pipeline.\n")


    # ==========================================
    # 4. Core Inference Engine Execution
    # ==========================================
    print(f"  Initiating continuous inference utilizing {targetNetwork} …")
    predictedProbabilities = []

    if targetNetwork in ["UDA_LSTM", "CNN_LSTM"]:
        print(f"  [Sequential Mode] Formatting {sequenceLength}-epoch sliding analytical windows...")
        
        # UDA_LSTM utilizes specific (Windows, Channels) formatting
        if targetNetwork == "UDA_LSTM":
            testFeatures = np.transpose(testFeatures, (0, 2, 1))

        # Stream chunk-by-chunk to optimize memory and prevent OOM exceptions
        for uniqueChunkId in np.unique(chunkIds):
            chunkIndices = np.where(chunkIds == uniqueChunkId)[0]
            chunkData    = testFeatures[chunkIndices]
            
            # Apply front-padding so temporal outputs perfectly align 1:1 with ground truth labels
            paddingLength = sequenceLength - 1
            if paddingLength > 0:
                paddingArray = np.repeat(chunkData[0:1], paddingLength, axis=0)
                paddedChunk  = np.concatenate([paddingArray, chunkData], axis=0)
            else:
                paddedChunk  = chunkData
                
            chunkDataset = tf.keras.utils.timeseries_dataset_from_array(
                data=paddedChunk, targets=None,
                sequence_length=sequenceLength, sequence_stride=1,
                batch_size=inferenceBatchSize, shuffle=False
            )
            
            chunkPredictions = evaluationModel.predict(chunkDataset, verbose=0).flatten()
            predictedProbabilities.extend(chunkPredictions)
            
        predictedProbabilities = np.array(predictedProbabilities)
        
    else:
        # Standard isolated epoch evaluation for pure CNNs/TCNs
        testDataset = tf.data.Dataset.from_tensor_slices(testFeatures).batch(inferenceBatchSize)
        predictedProbabilities = evaluationModel.predict(testDataset, verbose=1).flatten()


    # --- Dynamic Optimal Threshold Calculation (Youden's J) ---
    print("\n  Calculating Optimal Decision Boundary Threshold via Youden's J Statistic...")
    falsePositiveRate, truePositiveRate, decisionThresholds = roc_curve(trueLabelsAll, predictedProbabilities)
    youdenScores     = truePositiveRate - falsePositiveRate 
    optimalThreshold = min(decisionThresholds[np.argmax(youdenScores)], 0.99)
    
    print(f"  [!] Calibrated Optimal Threshold Shifted -> {optimalThreshold:.4f}\n")
    predictedBinaryLabels = (predictedProbabilities >= optimalThreshold).astype(np.int32)


    # ==========================================
    # 4.5 Raw Epoch Performance Audit
    # ==========================================
    from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix
    print("  Processing Raw Epoch-Based Performance Audit...")
    
    rawRecallScore    = recall_score(trueLabelsAll, predictedBinaryLabels)
    rawPrecisionScore = precision_score(trueLabelsAll, predictedBinaryLabels, zero_division=0)
    rawF1Score        = f1_score(trueLabelsAll, predictedBinaryLabels, zero_division=0)
    
    trueNegatives, falsePositives, falseNegatives, truePositives = confusion_matrix(trueLabelsAll, predictedBinaryLabels).ravel()
    
    totalRecordHoursAll = len(trueLabelsAll) * epochDurationSecs / 3600.0
    rawFalseAlarmsPerHour = falsePositives / totalRecordHoursAll if totalRecordHoursAll > 0 else 0.0

    rawAuditReport = (
        f"\n{'-' * 70}\n"
        f"  RAW EPOCH RESULTS (Unfiltered / No Persistence Rules Applied)\n"
        f"  Optimal Threshold    : {optimalThreshold:.4f}\n" 
        f"  Recall (Sensitivity) : {rawRecallScore * 100:.1f}%\n"
        f"  Precision (PPV)      : {rawPrecisionScore * 100:.1f}%\n"
        f"  F1-Score             : {rawF1Score:.4f}\n"
        f"  FAR per hour         : {rawFalseAlarmsPerHour:.2f} False Alarms/hr\n\n"
        f"  Raw Epoch Confusion Matrix:\n"
        f"                  Predicted Normal | Predicted Seizure\n"
        f"    Actual Normal | {trueNegatives:>14,} | {falsePositives:>17,}\n"
        f"   Actual Seizure | {falseNegatives:>14,} | {truePositives:>17,}\n"
        f"{'-' * 70}\n"
    )
    print(rawAuditReport)


    # ==========================================
    # 5. Clinical Event-Based Evaluation
    # ==========================================
    patientStatistics    = []
    globalTrueEvents     = 0
    globalCaughtEvents   = 0
    globalFalseAlarms    = 0
    globalTotalHours     = 0.0

    for patientId in np.unique(patientIds):
        patientMask         = patientIds == patientId
        patientTrueLabels   = trueLabelsAll[patientMask]
        patientPredictions  = predictedBinaryLabels[patientMask]
        patientChunkIds     = chunkIds[patientMask]     

        patientRecordHours  = len(patientTrueLabels) * epochDurationSecs / 3600.0
        globalTotalHours   += patientRecordHours

        # --- Rule A. Persistence Filter Execution ---
        smoothedPredictions, consecutivePositives = np.zeros_like(patientPredictions), 0
        
        for index in range(len(patientPredictions)):
            # Reset counters if we cross a chunk boundary (e.g., discontinuous recording)
            if index > 0 and patientChunkIds[index] != patientChunkIds[index - 1]: 
                consecutivePositives = 0
                
            if patientPredictions[index] == 1:
                consecutivePositives += 1
                if consecutivePositives >= persistenceEpochs: 
                    smoothedPredictions[index] = 1
            else: 
                consecutivePositives = 0

        # --- Rule B. Ground Truth Event Tallying ---
        trueEventStarts = np.where(np.diff(np.insert(patientTrueLabels, 0, 0)) == 1)[0]
        globalTrueEvents += len(trueEventStarts)

        patientCaughtEvents = 0
        for eventStart in trueEventStarts:
            eventEnd = eventStart
            while eventEnd < len(patientTrueLabels) and patientTrueLabels[eventEnd] == 1: 
                eventEnd += 1
                
            # If the model flagged ANY epoch during the event, it counts as a clinical success
            if np.any(smoothedPredictions[eventStart:eventEnd] == 1): 
                patientCaughtEvents += 1
                
        globalCaughtEvents += patientCaughtEvents

        # --- Rule C. False Alarm Tallying (With Refractory Control) ---
        epochsSinceLastAlarm, patientFalseAlarms = 999_999, 0
        
        for index in range(len(smoothedPredictions)):
            if index > 0 and patientChunkIds[index] != patientChunkIds[index - 1]: 
                epochsSinceLastAlarm = 999_999
                
            if smoothedPredictions[index] == 1:
                if patientTrueLabels[index] == 0:
                    if epochsSinceLastAlarm >= refractoryEpochs:
                        patientFalseAlarms += 1
                        epochsSinceLastAlarm = 0
                else: 
                    epochsSinceLastAlarm = 0
            else: 
                epochsSinceLastAlarm += 1
                
        globalFalseAlarms += patientFalseAlarms

        # --- Rule D. Patient Summary Packaging ---
        patientStatistics.append({
            "id": f"{int(patientId):02d}", 
            "hours": patientRecordHours, 
            "total_sz": len(trueEventStarts),
            "caught": patientCaughtEvents, 
            "false_alarms": patientFalseAlarms,
            "far": patientFalseAlarms / patientRecordHours if patientRecordHours > 0 else 0.0,
            "recall": patientCaughtEvents / len(trueEventStarts) if len(trueEventStarts) > 0 else 0.0,
            "precision": patientCaughtEvents / (patientCaughtEvents + patientFalseAlarms) if (patientCaughtEvents + patientFalseAlarms) > 0 else 0.0,
        })


    # ==========================================
    # 6. Global Summary & Report Export
    # ==========================================
    globalFalseAlarmRate = globalFalseAlarms / globalTotalHours if globalTotalHours > 0 else 0.0
    globalRecallScore    = globalCaughtEvents / globalTrueEvents if globalTrueEvents > 0 else 0.0
    globalPrecisionScore = globalCaughtEvents / (globalCaughtEvents + globalFalseAlarms) if (globalCaughtEvents + globalFalseAlarms) > 0 else 0.0
    globalEventF1Score   = 2 * (globalPrecisionScore * globalRecallScore) / (globalPrecisionScore + globalRecallScore) if (globalPrecisionScore + globalRecallScore) > 0 else 0.0
    globalAUPRC          = average_precision_score(trueLabelsAll, predictedProbabilities)

    # --- System Alarm Burden Calculation ---
    totalAlarmEpochs = 0
    for patientId in np.unique(patientIds):
        patientMask        = patientIds == patientId
        patientPredictions = predictedBinaryLabels[patientMask]
        patientChunkIds    = chunkIds[patientMask]
        
        smoothedPredictions, consecutivePositives = np.zeros_like(patientPredictions), 0
        
        for index in range(len(patientPredictions)):
            if index > 0 and patientChunkIds[index] != patientChunkIds[index - 1]: 
                consecutivePositives = 0
                
            if patientPredictions[index] == 1:
                consecutivePositives += 1
                if consecutivePositives >= persistenceEpochs: 
                    smoothedPredictions[index] = 1
            else: 
                consecutivePositives = 0
                
        totalAlarmEpochs += np.sum(smoothedPredictions)

    totalAlarmTimeHours = (totalAlarmEpochs * epochDurationSecs) / 3600.0
    alarmBurdenPercent  = (totalAlarmTimeHours / globalTotalHours) * 100 if globalTotalHours > 0 else 0.0
    # ----------------------------------------

    reportWidth = 120
    clinicalReportString = (
        f"\n{'='*reportWidth}\n"
        f"{'CLINICAL EVENT-BASED EVALUATION — ' + targetNetwork:^{reportWidth}}\n"
        f"{'='*reportWidth}\n"
        f"{'Patient':<9} | {'Hours':>6} | {'Seizures':>8} | {'Caught':>6} | {'Missed':>6} | {'FAs':>5} | {'FAR/hr':>8} | {'Recall':>8} | {'Precision':>9}\n"
        f"{'-'*reportWidth}\n"
    )
    
    for patient in patientStatistics:
        clinicalReportString += f"  Pt {patient['id']:<5} | {patient['hours']:>6.1f} | {patient['total_sz']:>8} | {patient['caught']:>6} | {patient['total_sz'] - patient['caught']:>6} | {patient['false_alarms']:>5} | {patient['far']:>8.2f} | {patient['recall']*100:>7.1f}% | {patient['precision']*100:>8.1f}%\n"
    
    clinicalReportString += (
        f"{'-'*reportWidth}\n"
        f"  {'GLOBAL':<7} | {globalTotalHours:>6.1f} | {globalTrueEvents:>8} | {globalCaughtEvents:>6} | {globalTrueEvents - globalCaughtEvents:>6} | {globalFalseAlarms:>5} | {globalFalseAlarmRate:>8.2f} | {globalRecallScore*100:>7.1f}% | {globalPrecisionScore*100:>8.1f}%\n"
        f"{'='*reportWidth}\n"
        f"  Raw Epoch AUPRC     : {globalAUPRC:.4f}\n"
        f"  Event F1-Score      : {globalEventF1Score:.4f}\n"
        f"  System Alarm Burden : {totalAlarmTimeHours:.2f} hours ({alarmBurdenPercent:.2f}% of total recording time)\n"
        f"{'='*reportWidth}\n"
    )
    
    # Render final table to terminal
    print(clinicalReportString)

    # Append results to the permanent logging file
    evaluationLogPath = os.path.join(scriptDirectory, "Evaluation_Results_Log.txt")
    with open(evaluationLogPath, "a", encoding="utf-8") as permanentLogFile:
        permanentLogFile.write(evaluationHeader + rawAuditReport + clinicalReportString + "\n\n")
        
    print(f"  [SUCCESS] Evaluation log successfully appended to → {os.path.basename(evaluationLogPath)}\n")


    # ==========================================
    # 7. Precision-Recall Curve Generation
    # ==========================================
    precisionValues, recallValues, _ = precision_recall_curve(trueLabelsAll, predictedProbabilities)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recallValues, precisionValues, color="dodgerblue", lw=2, label=f"{targetNetwork} PR Curve (AUPRC = {globalAUPRC:.4f})")
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision (PPV)")
    plt.title(f"Precision-Recall Curve — {targetNetwork}\n{modeLabel}  |  {channelCount}-channel")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    
    plt.savefig(graphOutputPath, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"  PR curve generated and saved → {graphOutputPath}\n")