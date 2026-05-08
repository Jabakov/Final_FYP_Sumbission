"""
=============================================================================
EEG Raw Epoch Extraction Pipeline v2.0 — Dual Paradigm
=============================================================================
Description:
Produces raw 2-second EEG epochs tailored for two fundamentally different 
clinical evaluation paradigms, supporting both 8-channel and 18-channel 
montage configurations.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PARADIGM 1: PATIENT-INDEPENDENT (PI)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Objective: Evaluate generalization capabilities on entirely unseen patients.
  - Train Cohort (Patients 1-17): Balanced ictal and matched baseline data.
    * Ictal Chunks: [50% pre-buffer | seizure | 50% post-buffer]. Seizure events 
      are retained as atomic chunks (never bisected).
    * Baseline: Chronologically-first inter-ictal epochs, volume matched 1:1.
    * Target Balance: 12.5% pre / 25% seizure / 12.5% post / 50% baseline.
  - Val/Test Cohorts (Patients 18-20, 21-24): Full continuous chronological timeline.
    * Preserves real-world class imbalance (~1-5% seizure ratio).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PARADIGM 2: PATIENT-SPECIFIC (PS) — Walk-Forward 10-Fold CV
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Objective: Evaluate model calibration on a patient's historical recordings to 
predict future seizures for that identical patient.
  - All 24 Patients: Retain full continuous chronological timelines.
  - Fold Assignment (Epoch-Weighted):
    * Recording timeline is divided into 10 equal temporal deciles.
    * Fold assignment occurs at the chunk level to prevent seizure bisection.
  - Walk-Forward Scheme:
    * Fold N evaluates on Fold N, validates on Fold N-1, trains on 1 to N-2.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PIPELINE EFFICIENCY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
To optimize disk I/O, the pipeline reads each patient's EDF archives exactly 
once. It assigns fold IDs in-memory, derives the PI balanced subsets without 
secondary disk reads, and aggressively flushes RAM between patients.
=============================================================================
"""

import mne
import os
import re
import gc
import warnings
import numpy as np
import h5py

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Global Configuration & Constants
# ─────────────────────────────────────────────────────────────────────────────

channelConfig8 = [
    "FP1-F7", "T7-P7", "FP2-F8", "T8-P8",
    "F3-C3",  "C3-P3", "F4-C4",  "C4-P4",
]

channelConfig18 = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",   # Left Temporal
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",   # Left Parasagittal
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",   # Right Parasagittal
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",   # Right Temporal
    "FZ-CZ",  "CZ-PZ",                     # Central
]

samplingRate      = 128.0
epochDurationSecs = 2.0
windowSizeSamples = int(epochDurationSecs * samplingRate)   # Evaluates to 256 samples

piTrainPatients   = list(range(1, 18))   # Patients 1 through 17
piValPatients     = [18, 19, 20]
piTestPatients    = [21, 22, 23, 24]
numCvFolds        = 10


# ─────────────────────────────────────────────────────────────────────────────
# Annotation Parsers
# ─────────────────────────────────────────────────────────────────────────────

def getSeizureWindows(summaryFilePath, edfFileName):
    """
    Parses the CHB-MIT summary text file for a specific EDF file.
    Returns a list of integer tuples representing (start_second, end_second).
    """
    seizureWindows = []
    if not os.path.exists(summaryFilePath):
        return seizureWindows

    with open(summaryFilePath, "r") as fileHandler:
        summaryLines = fileHandler.readlines()

    fileFound, seizureCount = False, 0
    for lineIndex, lineContent in enumerate(summaryLines):
        if lineContent.startswith("File Name:") and edfFileName in lineContent:
            fileFound = True
            continue
            
        if fileFound:
            if lineContent.startswith("File Name:"):
                break
            if lineContent.startswith("Number of Seizures in File:"):
                seizureCount = int(re.findall(r"\d+", lineContent)[-1])
                if seizureCount == 0:
                    break
            elif seizureCount > 0 and lineContent.startswith("Seizure") and "Start Time" in lineContent:
                startTime = int(re.findall(r"\d+", lineContent)[-1])
                endTime   = int(re.findall(r"\d+", summaryLines[lineIndex + 1])[-1])
                seizureWindows.append((startTime, endTime))
                
    return seizureWindows


# ─────────────────────────────────────────────────────────────────────────────
# EDF Signal Ingestion & Filtering
# ─────────────────────────────────────────────────────────────────────────────

def loadEdfFile(filePath, targetChannels, numChannels):
    """
    Ingests a single EDF file and applies standard preprocessing:
      - 0.5-50 Hz zero-phase bandpass filter
      - 60 Hz notch filter (powerline interference)
      - Downsamples to 128 Hz
      - Isolates and reorders channels to match the target montage
      
    Returns a float64 ndarray of shape (numChannels, numSamples). 
    Returns None if the EDF lacks the required channels.
    """
    try:
        rawEdf = mne.io.read_raw_edf(filePath, preload=True, verbose="ERROR")

        rawEdf.filter(l_freq=0.5, h_freq=50.0, verbose="ERROR")
        rawEdf.notch_filter(freqs=[60.0], verbose="ERROR")

        rawEdf.rename_channels(
            {channelName: channelName.replace("EEG ", "").replace(" ", "").upper()
             for channelName in rawEdf.ch_names}
        )

        matchedChannels = []
        for baseChannel in targetChannels:
            hit = next((channel for channel in rawEdf.ch_names if baseChannel in channel), None)
            if hit:
                matchedChannels.append(hit)

        if len(matchedChannels) != numChannels:
            return None

        rawEdf.pick_channels(matchedChannels, verbose="ERROR")
        rawEdf.reorder_channels(matchedChannels)
        rawEdf.resample(samplingRate, verbose="ERROR")

        return rawEdf.get_data()

    except Exception as exceptionData:
        print(f"    [X] Error loading {os.path.basename(filePath)}: {exceptionData}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# RAM-Safe Disk I/O Exporter
# ─────────────────────────────────────────────────────────────────────────────

def appendDataToHdf5(filePath, epochData, targetLabels, patientIds, chunkIds, foldIds):
    """
    Appends a patient-batch to the HDF5 archive via in-place dataset resizing.
    Ensures memory stability by only holding the current batch in RAM.
    Applies gzip level 1 compression (~50% size reduction for EEG float32 arrays).
    """
    epochData    = np.array(epochData,    dtype=np.float32)
    targetLabels = np.array(targetLabels, dtype=np.int32)
    patientIds   = np.array(patientIds,   dtype=np.int32)
    chunkIds     = np.array(chunkIds,     dtype=np.int32)
    foldIds      = np.array(foldIds,      dtype=np.int32)

    totalRowsCount = len(targetLabels)
    if totalRowsCount == 0:
        return

    rowChunkDimensions = (min(64, totalRowsCount),) + epochData.shape[1:]

    with h5py.File(filePath, "a") as hdf5File:
        if "epochs" not in hdf5File:
            hdf5File.create_dataset(
                "epochs", data=epochData,
                maxshape=(None,) + epochData.shape[1:],
                chunks=rowChunkDimensions, compression="gzip", compression_opts=1,
            )
            for metadataKey, dataArray in [("labels",      targetLabels),
                                           ("patient_ids", patientIds),
                                           ("chunk_ids",   chunkIds),
                                           ("fold_ids",    foldIds)]:
                hdf5File.create_dataset(metadataKey, data=dataArray,
                                        maxshape=(None,), chunks=(min(2048, totalRowsCount),))
        else:
            for metadataKey, dataArray in [("epochs",      epochData), 
                                           ("labels",      targetLabels),
                                           ("patient_ids", patientIds),
                                           ("chunk_ids",   chunkIds),
                                           ("fold_ids",    foldIds)]:
                previousSize = hdf5File[metadataKey].shape[0]
                hdf5File[metadataKey].resize(previousSize + totalRowsCount, axis=0)
                hdf5File[metadataKey][previousSize:] = dataArray


# ─────────────────────────────────────────────────────────────────────────────
# Core Extraction Engine
# ─────────────────────────────────────────────────────────────────────────────

def extractFullChronologicalTimeline(patientIdValue, baseDirectory, targetChannels, numChannels, globalChunkCounter):
    """
    Extracts every 2-second epoch for a patient in strict recording order.

    Chunk Structuring:
      Epochs are grouped into maximal consecutive runs of identical type:
      - is_ictal=True: Covers the context window 
        [seizure_start - 50%_duration ... seizure_end + 50%_duration]
      - is_ictal=False: Inter-ictal baseline epochs.
      Overlapping windows are merged to prevent epoch duplication and seizure bisection.
    """
    patientIdString = f"{patientIdValue:02d}"
    patientFolder   = os.path.join(baseDirectory, f"chb{patientIdString}")
    summaryFilePath = os.path.join(patientFolder, f"chb{patientIdString}-summary.txt")

    if not os.path.exists(patientFolder):
        return [], globalChunkCounter

    edfFileList        = sorted(fileName for fileName in os.listdir(patientFolder) if fileName.endswith(".edf"))
    extractedChunks    = []
    totalEpochsCount   = 0
    totalSeizureEpochs = 0

    for fileIndex, edfName in enumerate(edfFileList):
        edfFilePath    = os.path.join(patientFolder, edfName)
        seizureWindows = getSeizureWindows(summaryFilePath, edfName)

        eegDataMatrix = loadEdfFile(edfFilePath, targetChannels, numChannels)
        if eegDataMatrix is None:
            print(f"    [!] Skipping {edfName} — missing required channels.")
            continue

        totalSamplesCount = eegDataMatrix.shape[1]
        availableEpochs   = totalSamplesCount // windowSizeSamples

        if availableEpochs == 0:
            del eegDataMatrix
            continue

        # --- Phase 1: Annotate every epoch ---
        seizureSamplesBounds = [(int(startSec * samplingRate), int(endSec * samplingRate)) for startSec, endSec in seizureWindows]
        epochLabelsArray     = np.zeros(availableEpochs, dtype=np.int32)

        for epochIndex in range(availableEpochs):
            epochStartSample = epochIndex * windowSizeSamples
            epochEndSample   = epochStartSample + windowSizeSamples
            
            if any(epochEndSample > seizStart and epochStartSample < seizEnd for seizStart, seizEnd in seizureSamplesBounds):
                epochLabelsArray[epochIndex] = 1

        # --- Phase 2: Construct the Ictal Context Mask ---
        ictalContextRegions = []
        for seizStart, seizEnd in seizureSamplesBounds:
            seizDuration     = seizEnd - seizStart
            contextStartSamp = max(0, seizStart - seizDuration // 2)
            contextEndSamp   = min(totalSamplesCount, seizEnd + seizDuration // 2)
            
            contextStartEpoch = contextStartSamp // windowSizeSamples
            contextEndEpoch   = min(availableEpochs, (contextEndSamp + windowSizeSamples - 1) // windowSizeSamples)
            ictalContextRegions.append([contextStartEpoch, contextEndEpoch])

        # Merge overlapping/adjacent context windows
        ictalContextRegions.sort()
        mergedContextRegions = []
        for startIdx, endIdx in ictalContextRegions:
            if mergedContextRegions and startIdx <= mergedContextRegions[-1][1]:
                mergedContextRegions[-1][1] = max(mergedContextRegions[-1][1], endIdx)
            else:
                mergedContextRegions.append([startIdx, endIdx])

        isIctalMask = np.zeros(availableEpochs, dtype=bool)
        for startIdx, endIdx in mergedContextRegions:
            isIctalMask[startIdx:endIdx] = True

        # --- Phase 3: Segment epochs into contiguous chunks ---
        currentEpochIndex = 0
        while currentEpochIndex < availableEpochs:
            isIctalState = bool(isIctalMask[currentEpochIndex])
            scanIndex    = currentEpochIndex
            
            while scanIndex < availableEpochs and bool(isIctalMask[scanIndex]) == isIctalState:
                scanIndex += 1

            chunkEpochsData = [eegDataMatrix[:, k * windowSizeSamples:(k + 1) * windowSizeSamples] for k in range(currentEpochIndex, scanIndex)]
            chunkLabelsData = epochLabelsArray[currentEpochIndex:scanIndex].tolist()

            extractedChunks.append({
                "epochs":   chunkEpochsData,
                "labels":   chunkLabelsData,
                "chunk_id": globalChunkCounter,
                "sort_key": (fileIndex, currentEpochIndex),
                "is_ictal": isIctalState,
                "fold_id":  0,           # Placeholder, updated by assignFoldIdentifiers() for PS mode
            })

            totalSeizureEpochs += int(np.sum(chunkLabelsData))
            totalEpochsCount   += len(chunkLabelsData)
            globalChunkCounter += 1
            currentEpochIndex   = scanIndex

        del eegDataMatrix
        gc.collect()

    seizurePercentage = 100.0 * totalSeizureEpochs / totalEpochsCount if totalEpochsCount > 0 else 0.0
    print(f"    [Full Timeline] {totalEpochsCount} epochs | "
          f"{totalSeizureEpochs} seizure ({seizurePercentage:.1f}%) | "
          f"{len(extractedChunks)} chunks")

    return extractedChunks, globalChunkCounter


# ─────────────────────────────────────────────────────────────────────────────
# Memory-Efficient Balanced Subsetting (PI-Train Only)
# ─────────────────────────────────────────────────────────────────────────────

def deriveBalancedTimeline(allChunks):
    """
    Subsets a full timeline chunk list to achieve a ~30% seizure epoch ratio.
    Retains all ictal chunks and slices chronologically-ordered baseline chunks 
    to match the target volume precisely without massive boundary overshoot.
    """
    ictalChunks    = [chunk for chunk in allChunks if chunk["is_ictal"]]
    baselineChunks = [chunk for chunk in allChunks if not chunk["is_ictal"]]

    totalIctalEpochs = sum(len(chunk["epochs"]) for chunk in ictalChunks)

    if totalIctalEpochs == 0:
        return []

    # Calculate target baseline volume (Approximately 66% of ictal volume)
    targetBaselineEpochs = int((2.0 / 3.0) * totalIctalEpochs)

    selectedBaselineChunks = []
    collectedEpochs        = 0

    for chunk in baselineChunks:
        if collectedEpochs >= targetBaselineEpochs:
            break
        
        chunkLength    = len(chunk["epochs"])
        epochsToAccept = min(chunkLength, targetBaselineEpochs - collectedEpochs)
        
        if epochsToAccept == chunkLength:
            selectedBaselineChunks.append(chunk)
        else:
            slicedChunk = {
                "epochs":   chunk["epochs"][:epochsToAccept],
                "labels":   chunk["labels"][:epochsToAccept],
                "chunk_id": chunk["chunk_id"], 
                "sort_key": chunk["sort_key"],
                "is_ictal": chunk["is_ictal"],
                "fold_id":  chunk["fold_id"]
            }
            selectedBaselineChunks.append(slicedChunk)
            
        collectedEpochs += epochsToAccept

    combinedTimeline = sorted(ictalChunks + selectedBaselineChunks, key=lambda c: c["sort_key"])

    finalIctalCount    = sum(len(chunk["epochs"]) for chunk in ictalChunks)
    finalBaselineCount = sum(len(chunk["epochs"]) for chunk in selectedBaselineChunks)
    finalSeizureCount  = sum(sum(chunk["labels"]) for chunk in ictalChunks)
    
    finalTotalEpochs   = finalIctalCount + finalBaselineCount
    finalSeizureRatio  = 100.0 * finalSeizureCount / finalTotalEpochs if finalTotalEpochs > 0 else 0.0
    
    print(f"    [Balanced PI-Train] "
          f"Ictal: {finalIctalCount} ep | Baseline: {finalBaselineCount} ep | "
          f"Seizure Epochs: {finalSeizureCount} ({finalSeizureRatio:.1f}%)")

    return combinedTimeline


# ─────────────────────────────────────────────────────────────────────────────
# Walk-Forward Fold Assignment (Patient-Specific Mode)
# ─────────────────────────────────────────────────────────────────────────────

def assignFoldIdentifiers(allChunks, numFolds=numCvFolds):
    """
    Assigns a fold ID [1, numFolds] to every chunk based on its temporal position.
    Uses cumulative epoch midpoints to guarantee each fold represents equal 
    recording time regardless of variable chunk sizes.
    """
    totalEpochsCount = sum(len(chunk["epochs"]) for chunk in allChunks)
    if totalEpochsCount == 0:
        return allChunks

    cumulativeEpochs = 0
    for chunk in allChunks:
        chunkLength = len(chunk["epochs"])
        midpoint    = cumulativeEpochs + chunkLength / 2.0
        foldIdVal   = min(numFolds, int(midpoint / totalEpochsCount * numFolds) + 1)
        
        chunk["fold_id"] = foldIdVal
        cumulativeEpochs += chunkLength

    # Fold diagnostic validation
    foldSeizureTally = {}
    foldEpochTally   = {}
    for chunk in allChunks:
        fid = chunk["fold_id"]
        foldEpochTally[fid]   = foldEpochTally.get(fid, 0) + len(chunk["epochs"])
        foldSeizureTally[fid] = foldSeizureTally.get(fid, 0) + sum(chunk["labels"])

    activeSeizureFolds = sorted(fid for fid, count in foldSeizureTally.items() if count > 0)
    emptySeizureFolds  = sorted(set(range(1, numFolds + 1)) - set(activeSeizureFolds))

    print(f"    [Fold IDs 1-{numFolds}] Folds containing >=1 seizure: {activeSeizureFolds}")
    if emptySeizureFolds:
        print(f"    [!] Warning - Zero-seizure test folds detected: {emptySeizureFolds} "
              f"-> Specificity and FAR metrics only for these folds.")

    return allChunks


# ─────────────────────────────────────────────────────────────────────────────
# Disk Extraction Batch Writer
# ─────────────────────────────────────────────────────────────────────────────

def exportChunksToHdf5(filePath, chunkList, patientIdValue, foldOverride=None):
    """
    Flattens chunk dictionaries into parallel NumPy arrays and streams them to HDF5.
    If foldOverride is provided (e.g., 0 for PI files), it forces that fold ID 
    irrespective of the chunk's internal state to prevent metadata contamination.
    """
    if not chunkList:
        return 0

    epochsBuffer, labelsBuffer, pidsBuffer, cidsBuffer, fidsBuffer = [], [], [], [], []
    for chunk in chunkList:
        chunkSize = len(chunk["epochs"])
        activeFid = foldOverride if foldOverride is not None else chunk["fold_id"]
        
        epochsBuffer.extend(chunk["epochs"])
        labelsBuffer.extend(chunk["labels"])
        pidsBuffer.extend([patientIdValue]      * chunkSize)
        cidsBuffer.extend([chunk["chunk_id"]]   * chunkSize)
        fidsBuffer.extend([activeFid]           * chunkSize)

    appendDataToHdf5(filePath, epochsBuffer, labelsBuffer, pidsBuffer, cidsBuffer, fidsBuffer)
    return len(labelsBuffer)


# ─────────────────────────────────────────────────────────────────────────────
# Audit Summary Generator
# ─────────────────────────────────────────────────────────────────────────────

def printFileSummaryAudit(displayLabel, filePath):
    """Outputs comprehensive dataset dimensions, balance, and metadata coverage."""
    if not os.path.exists(filePath):
        print(f"    {displayLabel:20s}  — Execution bypassed (No artifact present)")
        return

    with h5py.File(filePath, "r") as hdf5File:
        totalEpochsCount   = hdf5File["labels"].shape[0]
        seizureEpochsCount = int(np.sum(hdf5File["labels"][:]))
        normalEpochsCount  = totalEpochsCount - seizureEpochsCount
        seizurePercentage  = 100.0 * seizureEpochsCount / totalEpochsCount if totalEpochsCount > 0 else 0.0
        
        uniqueChunkCount   = len(np.unique(hdf5File["chunk_ids"][:]))
        foldIdentifiers    = hdf5File["fold_ids"][:]
        activeFoldCount    = len(np.unique(foldIdentifiers[foldIdentifiers > 0]))

    foldStringStatus = f"{activeFoldCount} folds" if activeFoldCount > 0 else "no fold metadata"
    print(f"    {displayLabel:20s}  {totalEpochsCount:8,d} epochs | "
          f"{seizureEpochsCount:6,d} seizure ({seizurePercentage:5.1f}%) | "
          f"{normalEpochsCount:8,d} normal | "
          f"{uniqueChunkCount:4d} chunks | {foldStringStatus}")


# ─────────────────────────────────────────────────────────────────────────────
# Main Execution Controller
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    scriptDirectory = os.path.dirname(os.path.abspath(__file__))
    baseDatasetDir  = os.path.abspath(os.path.join(scriptDirectory, "..", "..", "chbmit_dataset"))

    for numChannels in [8, 18]:
        targetChannelsList = channelConfig8 if numChannels == 8 else channelConfig18

        print(f"\n{'='*72}")
        print(f"  PROCESSING CHANNEL CONFIGURATION : {numChannels}-channel")
        print(f"{'='*72}")

        # --- Define Output Architecture ---
        piOutputPaths = {
            splitName: os.path.join(scriptDirectory, f"PI_{splitName}_{numChannels}ch.h5")
            for splitName in ("Train", "Val", "Test")
        }
        psOutputPath = os.path.join(scriptDirectory, f"PS_{numChannels}ch.h5")

        # Purge stale artifacts
        for artifactPath in list(piOutputPaths.values()) + [psOutputPath]:
            if os.path.exists(artifactPath):
                os.remove(artifactPath)

        # Initialize global chunk identifier (Guarantees cross-file uniqueness)
        globalChunkCounter = 1

        # --- Iterative Patient Processing Sequence ---
        for patientIdVal in range(1, 25):
            patientIdStr = f"{patientIdVal:02d}"
            splitLabel   = 'PI-Train' if patientIdVal in piTrainPatients else 'PI-Val' if patientIdVal in piValPatients else 'PI-Test'
            print(f"\n  ─── Patient {patientIdStr} ({splitLabel} | PS-all) ───")

            # --- PHASE 1: Extract Chronological Timeline (Single Disk Read) ---
            fullTimelineChunks, globalChunkCounter = extractFullChronologicalTimeline(
                patientIdVal, baseDatasetDir, targetChannelsList, numChannels, globalChunkCounter
            )

            if not fullTimelineChunks:
                print(f"    [!] No valid data recovered for Patient {patientIdStr}. Bypassing.")
                continue

            # --- PHASE 2: Export Patient-Specific Modality ---
            assignFoldIdentifiers(fullTimelineChunks, numFolds=numCvFolds)
            epochsWrittenPs = exportChunksToHdf5(psOutputPath, fullTimelineChunks, patientIdVal)
            print(f"    [PS Mode] -> PS_{numChannels}ch.h5         : {epochsWrittenPs:,} epochs exported")

            # --- PHASE 3: Export Patient-Independent Modality ---
            if patientIdVal in piTrainPatients:
                piExportChunks   = deriveBalancedTimeline(fullTimelineChunks)
                destinationSplit = "Train"
            else:
                piExportChunks   = fullTimelineChunks
                destinationSplit = "Val" if patientIdVal in piValPatients else "Test"

            # Apply foldOverride=0 to prevent metadata cross-contamination
            epochsWrittenPi = exportChunksToHdf5(piOutputPaths[destinationSplit], piExportChunks, patientIdVal, foldOverride=0)
            print(f"    [PI Mode] -> PI_{destinationSplit}_{numChannels}ch.h5  : {epochsWrittenPi:,} epochs exported")

            # --- PHASE 4: Enforce RAM Cleanup ---
            del fullTimelineChunks, piExportChunks
            gc.collect()

        # --- Configuration Final Audit ---
        print(f"\n  {'─'*68}")
        print(f"  FINAL SUMMARY AUDIT — {numChannels}-channel  "
              f"(Total unique chunks generated: {globalChunkCounter - 1:,})")
        print(f"  {'─'*68}")

        print("  Patient-Independent Artifacts:")
        for splitName in ("Train", "Val", "Test"):
            printFileSummaryAudit(f"  PI_{splitName}_{numChannels}ch.h5", piOutputPaths[splitName])

        print("  Patient-Specific Artifacts:")
        printFileSummaryAudit(f"  PS_{numChannels}ch.h5", psOutputPath)

        # Export Detailed Walk-Forward Fold Analysis
        if os.path.exists(psOutputPath):
            print(f"\n  PS Walk-Forward Fold Breakdown (Test Folds 3–{numCvFolds}):")
            with h5py.File(psOutputPath, "r") as hdf5File:
                allLabels = hdf5File["labels"][:]
                allFolds  = hdf5File["fold_ids"][:]
                
            print(f"  {'Fold':>5}  {'Epochs':>8}  {'Seizure':>8}  {'Normal':>8}  "
                  f"{'Seiz%':>6}  {'Valid test?':>11}")
            print(f"  {'─'*5}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*6}  {'─'*11}")
            
            for foldIdVal in range(1, numCvFolds + 1):
                foldMask    = allFolds == foldIdVal
                epochCount  = int(np.sum(foldMask))
                seizCount   = int(np.sum(allLabels[foldMask]))
                normCount   = epochCount - seizCount
                seizPercent = 100.0 * seizCount / epochCount if epochCount > 0 else 0.0
                
                validStatus = "yes" if (foldIdVal >= 3 and seizCount > 0) else \
                              ("FAR/Spec only" if foldIdVal >= 3 else "seed (skip)")
                              
                print(f"  {foldIdVal:>5}  {epochCount:>8,}  {seizCount:>8,}  {normCount:>8,}  "
                      f"{seizPercent:>5.1f}%  {validStatus:>11}")

    print(f"\n\n{'='*72}")
    print("  ALL PIPELINE CONFIGURATIONS COMPLETED SUCCESSFULLY")
    print(f"{'='*72}")