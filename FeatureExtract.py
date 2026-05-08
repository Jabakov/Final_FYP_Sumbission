"""
=============================================================================
EEG Feature Extraction Pipeline — VMD + Fast Statistics
=============================================================================
This script reads normalized HDF5 epoch files and extracts a comprehensive 
feature vector for each epoch across all specified channel configurations.

Feature Extraction Methodology:
  Variational Mode Decomposition (VMD) is applied independently to each EEG 
  channel, decomposing the signal into K (default 6) Intrinsic Mode Functions (IMFs).
  
  For every IMF, three core statistical features are computed:
    1. Permutation Entropy (m = 3): Measures signal complexity.
    2. Variance: Serves as a proxy for IMF energy distribution.
    3. Line Length: Calculates the sum of absolute successive differences.

Dimensionality per Epoch:
  8-Channel Setup : 6 IMFs * 3 features * 8 channels = 144 columns
  18-Channel Setup: 6 IMFs * 3 features * 18 channels = 324 columns

Data Architecture:
  The CSV output layout is structured as follows:
  [f0, f1 ... fN] | Label | Patient_ID | Chunk_ID | Fold_ID

Performance Optimization:
  To handle massive datasets without triggering Out-Of-Memory (OOM) errors, 
  processing is strictly epoch-batched and fully parallelized across all 
  available CPU cores. Extracted rows are streamed directly to the CSV file.
=============================================================================
"""

import os
import gc
import argparse
import numpy as np
import pandas as pd
import h5py
from vmdpy import VMD
import EntropyHub as EH
from joblib import Parallel, delayed

# ─────────────────────────────────────────────────────────────────────────────
# Global Hyperparameters & Configurations
# ─────────────────────────────────────────────────────────────────────────────

targetChannelConfigs = [8, 18]
executionModes       = ["PatientSpecific", "PatientIndependent"]
datasetSplits        = ["Train", "Val", "Test"]

# Variational Mode Decomposition (VMD) Parameters 
# (Pre-validated during baseline preprocessing)
vmdK     = 6
vmdAlpha = 2000
vmdTau   = 0.0
vmdDc    = 0
vmdInit  = 1
vmdTol   = 1e-7

# Batch size controls the number of epochs loaded into RAM simultaneously, 
# balancing memory consumption against parallel dispatch overhead.
extractionBatchSize = 256


# ─────────────────────────────────────────────────────────────────────────────
# Parallel Worker Module
# ─────────────────────────────────────────────────────────────────────────────

def extractEpochFeatures(epochData, targetLabel, patientId, chunkId, foldId):
    """
    Applies VMD and subsequent feature extraction to a single 2-second epoch.
    This function is designed to be mapped across isolated CPU cores.
    """
    featureRow  = []
    numChannels = epochData.shape[0]

    for channelIdx in range(numChannels):
        eegSignal = epochData[channelIdx, :]
        imfComponents, _, _ = VMD(eegSignal, vmdAlpha, vmdTau, vmdK, vmdDc, vmdInit, vmdTol)

        for imfIdx in range(vmdK):
            currentImf = imfComponents[imfIdx]

            # 1. Permutation Entropy (m=3)
            permutationEntropy = EH.PermEn(currentImf, m=3)[0][-1]

            # 2. Variance (Proxy for IMF energy)
            imfVariance = np.var(currentImf)

            # 3. Line Length (Successive-difference summation)
            lineLength = np.sum(np.abs(np.diff(currentImf)))

            featureRow.extend([permutationEntropy, imfVariance, lineLength])

    featureRow.extend([int(targetLabel), int(patientId), int(chunkId), int(foldId)])
    return featureRow


# ─────────────────────────────────────────────────────────────────────────────
# Disk I/O Handlers
# ─────────────────────────────────────────────────────────────────────────────

def appendBatchToCsv(featureRows, targetFilepath, numFeatures):
    """
    Appends a computed batch of feature rows directly to the target CSV. 
    Dynamically generates the header if the file does not yet exist.
    """
    if not featureRows:
        return

    featureColumns = [f"f{index}" for index in range(numFeatures)]
    dataFrame      = pd.DataFrame(featureRows, columns=featureColumns + ["Label", "Patient_ID", "Chunk_ID", "Fold_ID"])

    fileExists = os.path.isfile(targetFilepath)
    dataFrame.to_csv(targetFilepath, mode="a", index=False, header=not fileExists)


def iterateHdf5Batches(sourceFilepath, batchSizeLimit):
    """
    Yields strictly bounded batches of epochs and metadata from the HDF5 archive.
    Ensures the complete dataset is never instantiated in RAM simultaneously.
    """
    if not os.path.exists(sourceFilepath):
        return

    with h5py.File(sourceFilepath, "r") as hdf5File:
        totalEpochs = hdf5File["labels"].shape[0]

        for startIndex in range(0, totalEpochs, batchSizeLimit):
            endIndex = min(startIndex + batchSizeLimit, totalEpochs)
            yield (
                hdf5File["epochs"][startIndex:endIndex],
                hdf5File["labels"][startIndex:endIndex],
                hdf5File["patient_ids"][startIndex:endIndex],
                hdf5File["chunk_ids"][startIndex:endIndex],
                hdf5File["fold_ids"][startIndex:endIndex]
            )


# ─────────────────────────────────────────────────────────────────────────────
# Main Pipeline Execution
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    cliParser = argparse.ArgumentParser()
    cliParser.add_argument("--channels", type=int, choices=[8, 18], default=None,
                           help="Isolates extraction to a specific channel count. Omit to process all configurations.")
    cliArgs = cliParser.parse_args()

    activeChannelConfigs = [cliArgs.channels] if cliArgs.channels is not None else targetChannelConfigs
    scriptDirectory      = os.path.dirname(os.path.abspath(__file__))

    for numChannels in activeChannelConfigs:
        totalFeatureCount = vmdK * 3 * numChannels   

        for executionMode in executionModes:
            print(f"\n{'='*72}")
            print(f"  FEATURE EXTRACTION INIT: {numChannels}-Channel | {executionMode}")
            print(f"{'='*72}")

            # Compile the processing itinerary based on the current mode
            processingTasks = []
            if executionMode == "PatientSpecific":
                processingTasks.append((
                    "PS_All_Folds",
                    f"Normalized_PS_{numChannels}ch.h5",
                    f"Features_PS_{numChannels}ch.csv"
                ))
            else:
                for datasetSplit in datasetSplits:
                    processingTasks.append((
                        datasetSplit,
                        f"Normalized_PI_{datasetSplit}_{numChannels}ch.h5",
                        f"Features_PI_{datasetSplit}_{numChannels}ch.csv"
                    ))

            for taskLabel, hdf5FileName, csvFileName in processingTasks:
                hdf5FilePath = os.path.join(scriptDirectory, hdf5FileName)
                csvFilePath  = os.path.join(scriptDirectory, csvFileName)

                if not os.path.exists(hdf5FilePath):
                    print(f"  [!] Source missing: {os.path.basename(hdf5FilePath)} — Bypassing.")
                    continue

                # Purge stale outputs from previous runs
                if os.path.exists(csvFilePath):
                    os.remove(csvFilePath)

                # Acquire total epoch count for precise progress reporting
                with h5py.File(hdf5FilePath, "r") as hdf5File:
                    totalEpochsCount = hdf5File["labels"].shape[0]

                print(f"\n  Processing {taskLabel} — {totalEpochsCount:,} total epochs | Source: {os.path.basename(hdf5FilePath)}")

                processedEpochs = 0
                for batchIndex, (batchEpochs, batchLabels, batchPatientIds, batchChunkIds, batchFoldIds) in enumerate(iterateHdf5Batches(hdf5FilePath, extractionBatchSize)):

                    # Distribute batch feature extraction across all available CPU cores
                    extractedBatchRows = Parallel(n_jobs=-1, verbose=0)(
                        delayed(extractEpochFeatures)(
                            batchEpochs[index], batchLabels[index], batchPatientIds[index], batchChunkIds[index], batchFoldIds[index]
                        )
                        for index in range(len(batchLabels))
                    )

                    # Stream completed batch directly to disk
                    appendBatchToCsv(extractedBatchRows, csvFilePath, totalFeatureCount)

                    processedEpochs += len(batchLabels)
                    print(f"    Batch {batchIndex + 1:>4d} | "
                          f"Exported: {processedEpochs:>7,d} / {totalEpochsCount:,} epochs -> "
                          f"{os.path.basename(csvFilePath)}")

                    # Explicit garbage collection to maintain stable RAM footprint
                    del batchEpochs, batchLabels, batchPatientIds, batchChunkIds, batchFoldIds, extractedBatchRows
                    gc.collect()

                # Generate and output a per-file summary audit
                if os.path.exists(csvFilePath):
                    verificationDataFrame = pd.read_csv(csvFilePath, usecols=["Label"])
                    countSeizureRows      = int((verificationDataFrame["Label"] == 1).sum())
                    countNormalRows       = int((verificationDataFrame["Label"] == 0).sum())
                    
                    print(f"  -> Task {taskLabel} complete. Rows written: {countSeizureRows + countNormalRows:,} | "
                          f"Seizure: {countSeizureRows:,} | Normal: {countNormalRows:,} | "
                          f"Features per row: {totalFeatureCount}")
                          
                    del verificationDataFrame

    print("\n\nALL SPECIFIED FEATURE EXTRACTION TASKS COMPLETED SUCCESSFULLY.")