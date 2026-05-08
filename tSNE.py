"""
=============================================================================
Master t-SNE Visualization Pipeline
=============================================================================
Description:
Generates two-dimensional, balanced latent-space representations (t-SNE) for 
every major stage of the EEG processing and classification pipeline. 

Visualized Architectures & Feature Spaces:
  1. Baseline (Raw EEG Time-Series Data)
  2. Classical Machine Learning Features (e.g., VMD + Permutation Entropy)
  3. CNN Spatial Features (Inception Global Average Pooling Output)
  4. TCN Spatio-Temporal Features (Truncated End-to-End Extraction)
  5. CNN-LSTM Sequential Features (Truncated End-to-End Extraction)
  6. UDA-LSTM Sequential Features (Truncated End-to-End Extraction)

This script provides crucial interpretability, enabling visual verification 
of how effectively each successive architecture separates seizure and 
non-seizure clusters within the latent representation space.
=============================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import h5py
import matplotlib
# Enforce headless rendering to bypass Qt "xcb" display errors in server environments
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.manifold import TSNE
from tensorflow.keras.layers import (LayerNormalization, MultiHeadAttention, Dense, 
                                     Embedding, Input, Permute, Conv1D, Add, 
                                     Dropout, Multiply, Softmax, Lambda)
from tensorflow.keras.models import Model

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
np.random.seed(42)
tf.random.set_seed(42)

# ==========================================
# 1. Custom Keras Architecture Objects
# ==========================================
# These objects must be registered and defined exactly to allow seamless 
# deserialization and loading of the trained `.keras` artifact files.

@tf.keras.utils.register_keras_serializable()
class GradientReversalLayer(tf.keras.layers.Layer):
    def __init__(self, alpha=1.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = float(alpha)
    def call(self, tensorInput): 
        # Simplified bypass strictly for inference/visualization
        return tensorInput 
    def get_config(self): 
        return super().get_config() | {"alpha": self.alpha}

@tf.keras.utils.register_keras_serializable()
class TAMBlock(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, d_hidden=64, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model, self.num_heads, self.d_hidden, self.dropout_rate = d_model, num_heads, d_hidden, dropout_rate
        self.mhaLayer   = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ffnLayer   = tf.keras.Sequential([Dense(d_model * 4, activation="relu"), Dense(d_model)])
        self.layerNorm1 = LayerNormalization(epsilon=1e-6)
        self.layerNorm2 = LayerNormalization(epsilon=1e-6)
        self.domainPred = tf.keras.Sequential([Dense(d_hidden, activation="relu"), Dense(1, activation="sigmoid")])
        
    def call(self, tensorInput, training=False):
        normalizedInput = self.layerNorm1(tensorInput)
        patchLogits     = self.domainPred(normalizedInput)
        
        entropyCalculated = -(patchLogits * tf.math.log(patchLogits + 1e-7) + (1.0 - patchLogits) * tf.math.log(1.0 - patchLogits + 1e-7))
        transferWeights   = tf.concat([tf.ones_like(entropyCalculated[:, 0:1, :]), (entropyCalculated / tf.math.log(2.0))[:, 1:, :]], axis=1)
        
        attentionOutput   = self.mhaLayer(normalizedInput, normalizedInput, normalizedInput * transferWeights, training=training)
        
        return tensorInput + attentionOutput + self.ffnLayer(self.layerNorm2(tensorInput + attentionOutput), training=training), patchLogits
        
    def get_config(self): 
        return super().get_config() | {"d_model": self.d_model, "num_heads": self.num_heads, "d_hidden": self.d_hidden, "dropout_rate": self.dropout_rate}

@tf.keras.utils.register_keras_serializable()
class CLSTokenLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
    def build(self, input_shape): 
        self.clsTokenWeight = self.add_weight(shape=(1, 1, self.d_model), initializer="zeros", trainable=True)
    def call(self, tensorInput): 
        return tf.tile(self.clsTokenWeight, [tf.shape(tensorInput)[0], 1, 1])
    def get_config(self): 
        return super().get_config() | {"d_model": self.d_model}

@tf.keras.utils.register_keras_serializable()
class AddPositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, seq_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.seq_len, self.d_model = seq_len, d_model
        self.posEmbeddingLayer = Embedding(input_dim=seq_len + 1, output_dim=d_model)
    def call(self, tensorInput): 
        return tensorInput + self.posEmbeddingLayer(tf.range(self.seq_len + 1))
    def get_config(self): 
        return super().get_config() | {"seq_len": self.seq_len, "d_model": self.d_model}

# Dummy metric wrappers to satisfy Keras compilation requirements during load
class DummyMetric(tf.keras.metrics.Metric):
    def __init__(self, name="dummy", **kwargs): 
        super().__init__(name=name, **kwargs)
    def update_state(self, *args, **kwargs): 
        pass
    def result(self): 
        return 0.0

customObjectsMap = {
    "GradientReversalLayer": GradientReversalLayer, 
    "TAMBlock": TAMBlock, 
    "CLSTokenLayer": CLSTokenLayer,
    "AddPositionalEmbedding": AddPositionalEmbedding, 
    "Specificity": DummyMetric, 
    "FalseAlarmRate": DummyMetric,
    "YoudensJ": DummyMetric, 
    "BinaryFocalCrossentropy": tf.keras.losses.BinaryFocalCrossentropy
}


# ==========================================
# 1.5 TCN Architecture Rescue Builder
# ==========================================
def buildTcnModel(hyperParameters, inputShape):
    """
    Reconstructs the TCN architecture natively using exported hyperparameters.
    This prevents Lambda layer deserialization crashes in Keras 3.
    """
    inputTensor = Input(shape=inputShape, name="EEG_Raw_Input")
    tensorFlow  = Permute((2, 1), name="Temporal_Permute")(inputTensor)

    filterCount            = hyperParameters['num_filters']
    receptiveFieldStrategy = hyperParameters['receptive_field']
    
    if receptiveFieldStrategy == 'full_epoch':
        kernelSize, dilationDepth = 5, 6
    elif receptiveFieldStrategy == 'half_epoch':
        kernelSize, dilationDepth = 5, 5
    else: 
        kernelSize, dilationDepth = 3, 5
        
    dilationRates = [2**index for index in range(dilationDepth)]
    dropoutTcn    = hyperParameters['tcn_dropout']
    dropoutMlp    = hyperParameters['drop_mlp']
    mlpUnitsCount = hyperParameters['mlp_units']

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
# 2. Data Extraction & Sequence Balancing
# ==========================================
def getBalancedSequences(extractedFeatures, targetLabels, chunkIdentifiers, sequenceLength):
    """
    Identifies valid chronological sequences (preventing chunk boundary crossings) 
    and extracts a perfectly balanced 1:1 subset for unbiased t-SNE visualization.
    """
    validSeizures, validNormals = [], []
    for index in range(sequenceLength - 1, len(targetLabels)):
        if chunkIdentifiers[index] == chunkIdentifiers[index - sequenceLength + 1]:
            if targetLabels[index] == 1: 
                validSeizures.append(index)
            else: 
                validNormals.append(index)

    sampleCount = len(validSeizures)
    if sampleCount == 0: 
        raise ValueError("Critical Error: Zero seizure sequences identified for balancing.")
    
    sampledNormals  = np.random.choice(validNormals, sampleCount, replace=False)
    balancedIndices = np.sort(np.concatenate([validSeizures, sampledNormals]))

    # Construct sequences dynamically based on balanced indices to conserve RAM
    featuresSequence = np.array([extractedFeatures[index - sequenceLength + 1 : index + 1] for index in balancedIndices])
    
    # Compress the sequence dimension if processing isolated single epochs
    if sequenceLength == 1: 
        featuresSequence = featuresSequence.squeeze(axis=1)
    
    return featuresSequence, targetLabels[balancedIndices]


def extractFeaturesFromModel(modelFilePath, inputFeatures, isTcn=False):
    """
    Loads a designated model artifact, truncates the terminal classification layer, 
    and executes a forward pass to extract latent feature representations.
    """
    if isTcn:
        print(f"    -> [TCN Network Detected] Activating native architecture rebuild to bypass Lambda exception...")
        
        baseDirectory = os.path.dirname(modelFilePath)
        fileNameParts = os.path.basename(modelFilePath).split('_')
        executionMode = fileNameParts[2]
        channelSuffix = fileNameParts[3]
        
        jsonParamsPath = os.path.join(baseDirectory, f"best_params_tcn_{executionMode}_{channelSuffix}.json")
        if not os.path.exists(jsonParamsPath):
             raise FileNotFoundError(f"Hyperparameter JSON missing: {jsonParamsPath}. Required for TCN instantiation.")
             
        with open(jsonParamsPath, "r") as fileHandler:
            hyperParameters = json.load(fileHandler)
            
        numChannels = int(channelSuffix.replace("ch", ""))
        loadedModel = buildTcnModel(hyperParameters, inputShape=(numChannels, 256))
        loadedModel.load_weights(modelFilePath)
    else:
        loadedModel = tf.keras.models.load_model(modelFilePath, custom_objects=customObjectsMap, compile=False)
        
    # Isolate the output from the penultimate layer (immediately preceding the Dense(1) classifier)
    featureExtractor = tf.keras.Model(inputs=loadedModel.input, outputs=loadedModel.layers[-2].output)
    print(f"    -> Extracting latent representations via layer: {featureExtractor.layers[-1].name}...")
    
    return featureExtractor.predict(inputFeatures, batch_size=64, verbose=0)

# ==========================================
# 3. Visualization & Rendering Engine
# ==========================================
def runAndPlotTsne(extractedFeatures, targetLabels, plotTitle, outputFileName):
    """
    Executes the t-SNE dimensionality reduction algorithm and renders a cleanly 
    styled, high-contrast scatter plot artifact.
    """
    print(f"    -> Executing t-SNE reduction on tensor shape {extractedFeatures.shape}...")
    
    # Flatten multi-dimensional tensors (e.g., Raw EEG Data) into 2D matrices
    if extractedFeatures.ndim > 2: 
        extractedFeatures = extractedFeatures.reshape(extractedFeatures.shape[0], -1)

    tsneResults = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(extractedFeatures)

    plt.figure(figsize=(10, 8))
    normalMask, seizureMask = (targetLabels == 0), (targetLabels == 1)
    
    plt.scatter(tsneResults[normalMask, 0], tsneResults[normalMask, 1], c='red', label='Normal', alpha=0.6, s=15)
    plt.scatter(tsneResults[seizureMask, 0], tsneResults[seizureMask, 1], c='blue', label='Seizure', alpha=0.7, s=15)

    plt.title(plotTitle, fontsize=16, fontweight='bold')
    plt.legend(loc='best', fontsize=12)
    plt.xticks([]); plt.yticks([])
    plt.tight_layout()
    
    plt.savefig(outputFileName, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  [SUCCESS] Latent visualization exported to -> {outputFileName}\n")


# ==========================================
# 4. Master Pipeline Execution Controller
# ==========================================
if __name__ == "__main__":
    
    # Target configurations defined for 18-channel Patient-Independent validation data
    rawHdf5Path       = "Normalized_PI_Val_18ch.h5"
    cnnFeaturesHdf5Path = "LSTM_Features_PI_Val_18ch.h5"
    mlFeaturesCsvPath   = "Features_PI_Val_18ch.csv"
    
    scriptDirectory   = os.path.dirname(os.path.abspath(__file__))
    rawHdf5Path       = os.path.join(scriptDirectory, rawHdf5Path)
    cnnFeaturesHdf5Path = os.path.join(scriptDirectory, cnnFeaturesHdf5Path)
    mlFeaturesCsvPath   = os.path.join(scriptDirectory, mlFeaturesCsvPath)
    
    # Cache raw base data to minimize disk read operations
    print("Ingesting Baseline HDF5 Archives...")
    with h5py.File(rawHdf5Path, 'r') as hdf5File:
        rawFeatures = hdf5File['epochs'][:]
        rawLabels   = hdf5File['labels'][:]
        rawChunkIds = hdf5File['chunk_ids'][:]

    # ---------------------------------------------------------
    # 1. Baseline Phase (Raw EEG Matrix)
    # ---------------------------------------------------------
    print("1. Initiating Baseline Phase (Raw Data Representation)...")
    balancedFeatures, balancedLabels = getBalancedSequences(rawFeatures, rawLabels, rawChunkIds, sequenceLength=1)
    runAndPlotTsne(balancedFeatures, balancedLabels, "t-SNE: 1. Baseline (Raw EEG Time-Series)", "tsne_1_baseline.png")

    # ---------------------------------------------------------
    # 2. Machine Learning Pipeline (Classical Engineered Features)
    # ---------------------------------------------------------
    if os.path.exists(mlFeaturesCsvPath):
        print("2. Initiating Classical ML Pipeline Analysis...")
        dataFrame = pd.read_csv(mlFeaturesCsvPath)
        
        # Explicitly extract the classification target column
        mlLabels = dataFrame["Label"].values.astype(np.int32)
        
        # Strip metadata to cleanly isolate feature vectors
        mlFeatures = dataFrame.drop(columns=["Label", "Patient_ID", "Chunk_ID", "Fold_ID"], errors="ignore").values
        
        # Employ localized dummy chunking (Safe for sequenceLength=1)
        balancedFeatures, balancedLabels = getBalancedSequences(mlFeatures, mlLabels, np.zeros_like(mlLabels), sequenceLength=1)
        runAndPlotTsne(balancedFeatures, balancedLabels, "t-SNE: 2. Classical Machine Learning Features", "tsne_2_ml.png")

    # ---------------------------------------------------------
    # 3. Convolutional Pipeline (Inception Features)
    # ---------------------------------------------------------
    if os.path.exists(cnnFeaturesHdf5Path):
        print("3. Initiating CNN Spatial Pipeline Analysis...")
        with h5py.File(cnnFeaturesHdf5Path, 'r') as hdf5File:
            cnnFeatures = hdf5File['features'][:]
            cnnLabels   = hdf5File['labels'][:]
            cnnChunkIds = hdf5File['boundary_ids'][:]
            
        balancedFeatures, balancedLabels = getBalancedSequences(cnnFeatures, cnnLabels, cnnChunkIds, sequenceLength=1)
        runAndPlotTsne(balancedFeatures, balancedLabels, "t-SNE: 3. CNN Inception Spatial Features", "tsne_3_cnn.png")

    # ---------------------------------------------------------
    # 4. Temporal Convolutional Network Pipeline (End-to-End Extraction)
    # ---------------------------------------------------------
    tcnModelPath = os.path.join(scriptDirectory, "best_tcn_PI_18ch_TUNED.keras")
    if os.path.exists(tcnModelPath):
        print("4. Initiating TCN Pipeline Analysis...")
        balancedFeatures, balancedLabels = getBalancedSequences(rawFeatures, rawLabels, rawChunkIds, sequenceLength=1)
        
        tcnFeatures = extractFeaturesFromModel(tcnModelPath, balancedFeatures, isTcn=True) 
        runAndPlotTsne(tcnFeatures, balancedLabels, "t-SNE: 4. TCN Temporal Representation Features", "tsne_4_tcn.png")

    # ---------------------------------------------------------
    # 5. Hybrid CNN-LSTM Pipeline (End-to-End Extraction)
    # ---------------------------------------------------------
    cnnLstmModelPath = os.path.join(scriptDirectory, "lstm_seizure_PI_18ch.keras")
    if os.path.exists(cnnLstmModelPath) and os.path.exists(cnnFeaturesHdf5Path):
        print("5. Initiating Hybrid CNN-LSTM Pipeline Analysis...")
        
        # CNN-LSTM configuration requires sequence contexts spanning 60 epochs
        balancedFeatures, balancedLabels = getBalancedSequences(cnnFeatures, cnnLabels, cnnChunkIds, sequenceLength=60)
        lstmFeatures = extractFeaturesFromModel(cnnLstmModelPath, balancedFeatures)
        
        runAndPlotTsne(lstmFeatures, balancedLabels, "t-SNE: 5. Hybrid CNN-LSTM Temporal Features", "tsne_5_cnn_lstm.png")

    # ---------------------------------------------------------
    # 6. Unsupervised Domain Adaptive LSTM Pipeline (End-to-End Extraction)
    # ---------------------------------------------------------
    udaLstmModelPath = os.path.join(scriptDirectory, "uda_lstm_PI_18ch.keras")
    if os.path.exists(udaLstmModelPath):
        print("6. Initiating UDA-LSTM Pipeline Analysis...")
        
        try:
             tempModelBuffer   = tf.keras.models.load_model(udaLstmModelPath, custom_objects=customObjectsMap, compile=False)
             udaSequenceLength = tempModelBuffer.input_shape[1]
             if udaSequenceLength is None: 
                 udaSequenceLength = 30
        except Exception as exceptionData:
             print(f"      [Warning] Sequence context length dynamic read failed: {exceptionData}. Defaulting to length 30.")
             udaSequenceLength = 30
             
        balancedFeatures, balancedLabels = getBalancedSequences(rawFeatures, rawLabels, rawChunkIds, sequenceLength=udaSequenceLength)
        
        # UDA Architecture requires channel transposition: (Channels, Windows) -> (Windows, Channels)
        balancedFeatures = np.transpose(balancedFeatures, (0, 1, 3, 2))
        udaFeatures      = extractFeaturesFromModel(udaLstmModelPath, balancedFeatures)
        
        runAndPlotTsne(udaFeatures, balancedLabels, "t-SNE: 6. UDA-LSTM Feature Alignment", "tsne_6_uda_lstm.png")

    print("\nMaster Pipeline Visualization Sequence Completed. All t-SNE artifacts have been successfully generated!")