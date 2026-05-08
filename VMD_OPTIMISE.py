"""
=============================================================================
VMD Hyperparameter Optimization Strategy (Optimal K Search)
=============================================================================
Description:
This module determines the optimal number of Intrinsic Mode Functions (K) 
for Variational Mode Decomposition (VMD) applied to EEG signals. It ensures 
that modes are meaningfully separated without over-decomposing the signal 
into redundant, overlapping frequency bands.

Execution Flow:
  1. Data Ingestion: Randomly locates and extracts a verified seizure event 
     from the CHB-MIT dataset using the provided text summaries.
  2. Preprocessing: Applies standard clinical bandpass and notch filters.
  3. Spectral Analysis: Iteratively tests K values (from 2 up to maxK) on 
     both inter-ictal (normal) and ictal (seizure) epochs.
  4. Optimization Rule: Stops incrementing K when the distance between any 
     two final center frequencies falls below the defined threshold (2.0 Hz).
  5. Conclusion: Recommends the highest stable K value for downstream 
     feature extraction pipelines.
=============================================================================
"""

import mne
import os
import re
import numpy as np
import random
from vmdpy import VMD

# ==========================================
# 1. Global Configurations & Parameters
# ==========================================
datasetPath         = "chbmit_dataset" 
targetChannelName   = 'FP1-F7'
epochDurationSecs   = 2.0
samplingFrequency   = 256.0
numSamplesToTest    = 10

# ==========================================
# 2. Annotation Parser & File Selector
# ==========================================
def getRandomSeizureFile(targetDatasetPath):
    """
    Scans the CHB-MIT dataset directories, parses the clinical summary text files, 
    and returns a randomized EDF file path containing a verified seizure, 
    along with its start and end timestamps.
    """
    patientDirectories = [dirName for dirName in os.listdir(targetDatasetPath) 
                          if dirName.startswith('chb') and os.path.isdir(os.path.join(targetDatasetPath, dirName))]
    
    random.shuffle(patientDirectories) 
    
    for patientDir in patientDirectories:
        summaryFilePath = os.path.join(targetDatasetPath, patientDir, f"{patientDir}-summary.txt")
        if not os.path.exists(summaryFilePath):
            continue
            
        with open(summaryFilePath, 'r') as fileHandler:
            summaryLines = fileHandler.readlines()
            
        currentEdfFile = None
        for lineIndex, lineContent in enumerate(summaryLines):
            
            if lineContent.startswith("File Name:"):
                currentEdfFile = lineContent.split(":")[1].strip()
                
            elif lineContent.startswith("Number of Seizures in File:") and int(lineContent.split(":")[1].strip()) > 0:
                try:
                    startLineContent = summaryLines[lineIndex + 1]
                    endLineContent   = summaryLines[lineIndex + 2]
                    
                    # Extract the integer timestamps using regex
                    seizureStartSec = int(re.findall(r'\d+', startLineContent)[-1])
                    seizureEndSec   = int(re.findall(r'\d+', endLineContent)[-1])
                    
                    fullEdfPath = os.path.join(targetDatasetPath, patientDir, currentEdfFile)
                    
                    if os.path.exists(fullEdfPath):
                        print(f"--> Target Acquired: {patientDir}/{currentEdfFile}")
                        print(f"--> Seizure Window: {seizureStartSec}s to {seizureEndSec}s")
                        return fullEdfPath, seizureStartSec, seizureEndSec
                except Exception as parseException:
                    continue
                    
    raise FileNotFoundError("Critical Error: Unable to locate any valid seizure records within the specified dataset path.")

# ==========================================
# 3. VMD Optimization Engine
# ==========================================
def findOptimalKValue(inputSignal, samplingFreq, maxKValue=10, frequencyThresholdHz=2.0):
    """
    Iteratively decomposes the signal to find the optimal K. 
    Halts decomposition when two modes share center frequencies closer 
    than the defined threshold, indicating redundant mode splitting.
    """
    alphaVal, tauVal, dcVal, initVal, toleranceVal = 2000, 0.0, 0, 1, 1e-7
    optimalK = 2  
    
    for testK in range(2, maxKValue + 1):
        uComponents, uHatComponents, omegaValues = VMD(inputSignal, alphaVal, tauVal, testK, dcVal, initVal, toleranceVal)
        
        finalOmegasHz = omegaValues[-1, :] * samplingFreq
        finalOmegasHz.sort()
        frequencyDistances = np.diff(finalOmegasHz)
        
        # If modes are splitting too closely, the previous K was the optimal ceiling
        if np.any(frequencyDistances < frequencyThresholdHz):
            optimalK = testK - 1
            break
        else:
            optimalK = testK
            
    return optimalK

# ==========================================
# 4. Main Execution Pipeline
# ==========================================
def main():
    # 1. Locate a validated seizure artifact
    edfFilePath, startSecond, endSecond = getRandomSeizureFile(datasetPath)
    
    # 2. Ingest and filter the EEG data
    print("\nInitializing EEG data ingestion and filtering sequence...")
    rawEdfData = mne.io.read_raw_edf(edfFilePath, preload=True, verbose='ERROR')
    rawEdfData.notch_filter(freqs=[60.0], verbose='ERROR')
    rawEdfData.filter(l_freq=1.0, h_freq=40.0, verbose='ERROR')
    
    # 3. Generate uniform epochs
    print("Segmenting continuous telemetry into uniform epochs...")
    fixedLengthEpochs = mne.make_fixed_length_epochs(rawEdfData, duration=epochDurationSecs, preload=True, verbose='ERROR')
    eegDataMatrix     = fixedLengthEpochs.get_data()
    totalEpochsCount  = eegDataMatrix.shape[0]
    
    # 4. Calculate chronological epoch indices
    seizureStartIndex = int(startSecond // epochDurationSecs)
    seizureEndIndex   = int(endSecond // epochDurationSecs)
    
    seizureEpochIndices = list(range(seizureStartIndex, min(seizureEndIndex + 1, totalEpochsCount)))
    
    # Secure a safe baseline prior to the seizure event
    safeNormalEndIndex   = max(0, seizureStartIndex - 10)
    normalEpochIndices   = list(range(0, safeNormalEndIndex))
    
    if len(normalEpochIndices) < numSamplesToTest or len(seizureEpochIndices) == 0:
        print("\n[!] WARNING: The selected file lacks sufficient safe baseline epochs for rigorous testing.")
        print("Please re-execute the script to sample a different clinical record.")
        return

    # 5. Execute Randomized Subsampling
    random.seed(42)
    testNormalIndices  = random.sample(normalEpochIndices, min(numSamplesToTest, len(normalEpochIndices)))
    testSeizureIndices = random.sample(seizureEpochIndices, min(numSamplesToTest, len(seizureEpochIndices)))
    
    print(f"\nEvaluating {len(testNormalIndices)} Normal epochs and {len(testSeizureIndices)} Seizure epochs...")
    
    targetChannelIdx = fixedLengthEpochs.ch_names.index(targetChannelName)
    
    # 6. Analyze Normal (Inter-ictal) Epochs
    print("\n--- INITIATING NORMAL EPOCH ANALYSIS ---")
    normalKResults = []
    for iteration, epochIdx in enumerate(testNormalIndices):
        targetSignal = eegDataMatrix[epochIdx, targetChannelIdx, :]
        calculatedK  = findOptimalKValue(targetSignal, samplingFrequency)
        normalKResults.append(calculatedK)
        print(f"Normal Epoch {iteration + 1}/{len(testNormalIndices)} -> Optimal K Calculated: {calculatedK}")

    # 7. Analyze Seizure (Ictal) Epochs
    print("\n--- INITIATING SEIZURE EPOCH ANALYSIS ---")
    seizureKResults = []
    for iteration, epochIdx in enumerate(testSeizureIndices):
        targetSignal = eegDataMatrix[epochIdx, targetChannelIdx, :]
        calculatedK  = findOptimalKValue(targetSignal, samplingFrequency)
        seizureKResults.append(calculatedK)
        print(f"Seizure Epoch {iteration + 1}/{len(testSeizureIndices)} -> Optimal K Calculated: {calculatedK}")

    # 8. Output Final Verdict
    print("\n=============================================")
    print("           FINAL OPTIMAL K VERDICT             ")
    print("=============================================")
    print(f"Normal Epochs (Average K):  {np.mean(normalKResults):.2f} (Max Ceiling: {max(normalKResults)})")
    print(f"Seizure Epochs (Average K): {np.mean(seizureKResults):.2f} (Max Ceiling: {max(seizureKResults)})")
    
    recommendedKValue = max(max(normalKResults), max(seizureKResults))
    print(f"\n>>> Recommended Hardcoded K for ML Pipeline: K = {recommendedKValue} <<<")

if __name__ == "__main__":
    main()