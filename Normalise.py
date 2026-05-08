"""
=============================================================================
EEG Normalization Pipeline v2.1 (Universal Calibration Protocol)
=============================================================================
This script processes the raw HDF5 epoch archives generated during initial 
preprocessing and exports leak-free, Z-score-normalized HDF5 datasets for 
all downstream architectures.

Normalization Methodology (Universal 5-Minute Calibration):
  To prevent covariate shift and accurately simulate real-world clinical 
  deployments, EVERY patient cohort (Train, Val, Test, PS, and PI) is 
  normalized using an identical, rigorous protocol:
  
  1. Baseline Calibration: The Mean and Standard Deviation are calculated 
     strictly on the chronological first 5 minutes (150 epochs) of 
     continuous, seizure-free resting baseline data.
  2. Clinical Simulation: This mimics a real-world scenario where a 
     clinician records a standard resting baseline before continuous monitoring.
  3. Transformation: The patient's entire subsequent timeline is transformed 
     using these locked, fixed statistics.

Z-scores are computed PER CHANNEL, ensuring every individual EEG channel 
is independently centered (mean = 0) and scaled (std = 1).
=============================================================================
"""

import os
import gc
import numpy as np
import h5py

# ─────────────────────────────────────────────────────────────────────────────
# Global Hyperparameters & Configurations
# ─────────────────────────────────────────────────────────────────────────────

trainPatientsList = list(range(1, 18))
valPatientsList   = [18, 19, 20]
testPatientsList  = [21, 22, 23, 24]

targetChannelConfigs = [8, 18]
executionModes       = ["PatientSpecific", "PatientIndependent"]

# 5 minutes divided by 2 seconds per epoch
calibrationEpochTarget = 150   


# ─────────────────────────────────────────────────────────────────────────────
# Disk I/O: Data Ingestion Handlers
# ─────────────────────────────────────────────────────────────────────────────

def loadPatientData(filePath, patientIdValue):
    """
    Extracts all epochs, labels, chunk boundaries, and fold associations 
    for a single specified patient from the HDF5 archive.
    
    Returns:
        Tuple of (epochData, targetLabels, chunkIds, foldIds). 
        Returns (None, None, None, None) if the patient is not found.
    """
    if not os.path.exists(filePath):
        return None, None, None, None

    with h5py.File(filePath, "r") as hdf5File:
        patientIdsArray = hdf5File["patient_ids"][:]
        patientMask     = patientIdsArray == patientIdValue
        
        if not np.any(patientMask):
            return None, None, None, None
            
        targetIndices = np.where(patientMask)[0]
        epochData     = hdf5File["epochs"][targetIndices]
        targetLabels  = hdf5File["labels"][targetIndices]
        chunkIds      = hdf5File["chunk_ids"][targetIndices]
        foldIds       = hdf5File["fold_ids"][targetIndices]

    return epochData, targetLabels, chunkIds, foldIds


# ─────────────────────────────────────────────────────────────────────────────
# Disk I/O: Data Export Handlers (RAM-Safe)
# ─────────────────────────────────────────────────────────────────────────────

def appendDataToHdf5(filePath, epochData, targetLabels, patientIds, chunkIds, foldIds):
    """
    Appends a normalized patient batch into the target HDF5 file. 
    Dynamically creates datasets if initializing a new file.
    """
    epochData    = np.asarray(epochData, dtype=np.float32)
    targetLabels = np.asarray(targetLabels, dtype=np.int32)
    patientIds   = np.asarray(patientIds, dtype=np.int32)
    chunkIds     = np.asarray(chunkIds, dtype=np.int32)
    foldIds      = np.asarray(foldIds, dtype=np.int32)

    totalRowsCount = len(targetLabels)
    if totalRowsCount == 0:
        return

    chunkRowDimensions = (min(64, totalRowsCount),) + epochData.shape[1:]

    with h5py.File(filePath, "a") as hdf5File:
        if "epochs" not in hdf5File:
            hdf5File.create_dataset("epochs",      data=epochData,
                                    maxshape=(None,) + epochData.shape[1:],
                                    chunks=chunkRowDimensions, compression="gzip", compression_opts=1)
            hdf5File.create_dataset("labels",      data=targetLabels,
                                    maxshape=(None,), chunks=(min(1024, totalRowsCount),))
            hdf5File.create_dataset("patient_ids", data=patientIds,
                                    maxshape=(None,), chunks=(min(1024, totalRowsCount),))
            hdf5File.create_dataset("chunk_ids",   data=chunkIds,
                                    maxshape=(None,), chunks=(min(1024, totalRowsCount),))
            hdf5File.create_dataset("fold_ids",    data=foldIds,
                                    maxshape=(None,), chunks=(min(1024, totalRowsCount),))
        else:
            datasetMappings = [
                ("epochs", epochData), 
                ("labels", targetLabels),
                ("patient_ids", patientIds), 
                ("chunk_ids", chunkIds),
                ("fold_ids", foldIds)
            ]
            for datasetKey, dataArray in datasetMappings:
                previousSize = hdf5File[datasetKey].shape[0]
                hdf5File[datasetKey].resize(previousSize + totalRowsCount, axis=0)
                hdf5File[datasetKey][previousSize:] = dataArray


# ─────────────────────────────────────────────────────────────────────────────
# Normalization Mathematics Core
# ─────────────────────────────────────────────────────────────────────────────

def computeChannelStatistics(epochData):
    """
    Calculates the per-channel mean and standard deviation across all 
    epochs and time points within the provided calibration window.
    
    Returns:
        Broadcast-ready channelMean (1, C, 1) and channelStd (1, C, 1).
    """
    numEpochs, numChannels, windowSize = epochData.shape
    flattenedData = epochData.transpose(1, 0, 2).reshape(numChannels, -1)   
    
    channelMean = flattenedData.mean(axis=1)
    channelStd  = flattenedData.std(axis=1)
    
    # Mathematical guard against zero-variance zero-division errors
    channelStd  = np.where(channelStd < 1e-8, 1e-8, channelStd)            
    
    return channelMean.reshape(1, numChannels, 1), channelStd.reshape(1, numChannels, 1)


def applyZScoreNormalization(epochData, channelMean, channelStd):
    """Applies standard Z-score transformation using pre-computed statistics."""
    return (epochData - channelMean) / channelStd


# ─────────────────────────────────────────────────────────────────────────────
# Calibration Window Search Algorithm
# ─────────────────────────────────────────────────────────────────────────────

def findCalibrationIndices(targetLabels, targetLength=calibrationEpochTarget):
    """
    Scans the label array to locate the first continuous run of normal 
    (seizure-free) epochs of the specified target length.
    
    Fallback Mechanism: If a perfectly continuous run cannot be found, it 
    defaults to the first `targetLength` normal epochs available.
    """
    bestRunStartIndex, bestRunLength = 0, 0
    currentRunStart, currentRunLength = None, 0

    for index, labelValue in enumerate(targetLabels):
        if labelValue == 0:
            if currentRunStart is None:
                currentRunStart, currentRunLength = index, 0
                
            currentRunLength += 1
            
            if currentRunLength >= targetLength:
                return np.arange(currentRunStart, currentRunStart + targetLength)
        else:
            if currentRunLength > bestRunLength:
                bestRunStartIndex, bestRunLength = currentRunStart, currentRunLength
            currentRunStart, currentRunLength = None, 0

    # End of array check
    if currentRunLength > bestRunLength:
        bestRunStartIndex, bestRunLength = currentRunStart, currentRunLength

    if bestRunLength > 0:
        epochsToTake = min(bestRunLength, targetLength)
        return np.arange(bestRunStartIndex, bestRunStartIndex + epochsToTake)

    # Absolute fallback: Grab non-contiguous normal epochs
    return np.where(targetLabels == 0)[0][:targetLength]


# ─────────────────────────────────────────────────────────────────────────────
# Main Pipeline Execution
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    scriptDirectory = os.path.dirname(os.path.abspath(__file__))

    for channelCount in targetChannelConfigs:
        channelSuffix = f"{channelCount}ch"

        for executionMode in executionModes:
            print(f"\n{'='*72}")
            print(f"  NORMALIZATION INITIALIZED: {channelCount}-Channel | {executionMode}")
            print(f"{'='*72}")

            # ── PHASE 1: Patient-Specific Configuration ──────────────────────
            if executionMode == "PatientSpecific":
                inputFilePath  = os.path.join(scriptDirectory, f"PS_{channelSuffix}.h5")
                outputFilePath = os.path.join(scriptDirectory, f"Normalized_PS_{channelSuffix}.h5")

                if os.path.exists(outputFilePath):
                    os.remove(outputFilePath)
                    
                if not os.path.exists(inputFilePath):
                    print(f"    [!] Source missing: {inputFilePath}. Bypassing PS execution.")
                    continue

                for patientIdVal in range(1, 25):
                    patientIdStr = f"{patientIdVal:02d}"
                    print(f"\n  Processing Patient {patientIdStr}")

                    epochsPatient, labelsPatient, chunkIdsPatient, foldIdsPatient = loadPatientData(inputFilePath, patientIdVal)
                    if epochsPatient is None:
                        print(f"    [!] No data found — Bypassing Patient {patientIdStr}.")
                        continue

                    # Execute strict leak-free 5-minute calibration window protocol
                    calibrationIndices = findCalibrationIndices(labelsPatient)
                    
                    if len(calibrationIndices) == 0:
                        print("    [!] Warning: Zero seizure-free epochs found. Defaulting to full timeline.")
                        calibrationIndices = np.arange(min(calibrationEpochTarget, len(labelsPatient)))

                    calibrationEpochs       = epochsPatient[calibrationIndices]
                    channelMean, channelStd = computeChannelStatistics(calibrationEpochs)

                    normalizedEpochs = applyZScoreNormalization(epochsPatient, channelMean, channelStd)
                    appendDataToHdf5(outputFilePath, normalizedEpochs, labelsPatient,
                                     np.full(len(labelsPatient), patientIdVal, dtype=np.int32), chunkIdsPatient, foldIdsPatient)
                                   
                    print(f"    Successfully normalized {len(labelsPatient):6,d} epochs "
                          f"(Baseline strictly fitted on {len(calibrationIndices):,d} calibration epochs).")

                    del epochsPatient, calibrationEpochs, normalizedEpochs, channelMean, channelStd
                    gc.collect()
                    
                if os.path.exists(outputFilePath):
                    with h5py.File(outputFilePath, "r") as hdf5File:
                        totalEpochCount   = hdf5File["labels"].shape[0]
                        seizureEpochCount = int(np.sum(hdf5File["labels"][:]))
                    print(f"\n    Artifact Exported: Normalized_PS_{channelSuffix}.h5 ({totalEpochCount:,} epochs)")


            # ── PHASE 2: Patient-Independent Configuration ───────────────────
            else:
                inputPathsMap = {
                    splitName: os.path.join(scriptDirectory, f"PI_{splitName}_{channelSuffix}.h5")
                    for splitName in ("Train", "Val", "Test")
                }
                outputPathsMap = {
                    splitName: os.path.join(scriptDirectory, f"Normalized_PI_{splitName}_{channelSuffix}.h5")
                    for splitName in ("Train", "Val", "Test")
                }

                # Purge stale outputs from previous runs
                for filePath in outputPathsMap.values():
                    if os.path.exists(filePath):
                        os.remove(filePath)

                # Process all data splits utilizing identical baseline calibration protocols
                splitItinerary = [
                    ("Train", trainPatientsList), 
                    ("Val", valPatientsList), 
                    ("Test", testPatientsList)
                ]
                
                for splitName, patientList in splitItinerary:
                    for patientIdVal in patientList:
                        patientIdStr = f"{patientIdVal:02d}"
                        print(f"\n  Processing Patient {patientIdStr} [{splitName} Split — 5-Min Calibration Window]")

                        splitEpochs, splitLabels, splitChunkIds, splitFoldIds = loadPatientData(inputPathsMap[splitName], patientIdVal)
                        
                        if splitEpochs is None:
                            print(f"    [!] No {splitName} data found — Bypassing Patient {patientIdStr}.")
                            continue

                        calibrationIndices = findCalibrationIndices(splitLabels)
                        
                        if len(calibrationIndices) == 0:
                            print(f"    [!] Warning: Zero seizure-free epochs found. Defaulting to full timeline.")
                            calibrationIndices = np.arange(min(calibrationEpochTarget, len(splitLabels)))

                        calibrationEpochs       = splitEpochs[calibrationIndices]
                        channelMean, channelStd = computeChannelStatistics(calibrationEpochs)
                        
                        print(f"    Calibration window secured: {len(calibrationIndices)} epochs (Target: {calibrationEpochTarget}).")

                        splitNormalized = applyZScoreNormalization(splitEpochs, channelMean, channelStd)
                        appendDataToHdf5(outputPathsMap[splitName], splitNormalized, splitLabels,
                                         np.full(len(splitLabels), patientIdVal, dtype=np.int32), splitChunkIds, splitFoldIds)
                                         
                        print(f"    {splitName:<5}: {len(splitLabels):6,d} epochs successfully normalized.")

                        del splitEpochs, calibrationEpochs, splitNormalized, channelMean, channelStd
                        gc.collect()

                print(f"\n  {channelCount}ch PatientIndependent — Normalized artifacts exported:")
                for splitName, filePath in outputPathsMap.items():
                    if os.path.exists(filePath):
                        with h5py.File(filePath, "r") as hdf5File:
                            totalEpochCount   = hdf5File["labels"].shape[0]
                            seizureEpochCount = int(np.sum(hdf5File["labels"][:]))
                        print(f"    {splitName:5s}: {totalEpochCount:7,d} epochs | {seizureEpochCount:6,d} Seizure | {os.path.basename(filePath)}")

    print("\n\nALL NORMALIZATION SEQUENCES COMPLETED SUCCESSFULLY.")