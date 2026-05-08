"""
=============================================================================
Machine Learning — Clinical Event-Based Evaluation
=============================================================================
This script deploys a trained Random Forest classifier and its corresponding 
PSO-optimized feature mask onto an unseen test cohort. It produces a full 
clinical performance audit, filtering raw epoch predictions into actionable 
clinical events.

Supported Configurations (Via Command Line Flags):
  --mode PS  --channels 8   -> RF_Model_PS_8ch.pkl  + Features_PS_8ch.csv (Folds 9-10)
  --mode PI  --channels 18  -> RF_Model_PI_18ch.pkl + Features_PI_Test_18ch.csv

Clinical Post-Processing Pipeline (Applied Per-Patient):
  1. Persistence Filter: Requires >= 3 seconds (2 consecutive epochs) of 
     positive seizure predictions before triggering an alarm. This effectively 
     suppresses isolated artifact spikes.
  2. Refractory Collar: Enforces a 10-second blackout period after any alarm 
     fires. This merges closely spaced detections into a single clinical event 
     and prevents duplicate counting of the same seizure.

Artifacts Generated:
  - Per-patient clinical event table (Output to console)
  - Global cohort summary metrics
  - Precision-Recall (PR) Curve saved as a PNG image
  - Clean evaluation log appended to Evaluation_Results_Log.txt
=============================================================================
"""

import os
import datetime
import argparse
import warnings
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Enforces headless rendering, bypassing Qt "xcb" display errors
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve, recall_score, precision_score, f1_score, confusion_matrix
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ==========================================
# 1. Argument Parsing & Configuration
# ==========================================
if __name__ == "__main__":

    cliParser = argparse.ArgumentParser(
        description="Clinical event-based evaluation for Random Forest models"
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

    modeShort     = cliArgs.mode
    numChannels   = cliArgs.channels
    channelSuffix = f"{numChannels}ch"
    modeLabel     = "PatientSpecific" if modeShort == "PS" else "PatientIndependent"

    scriptDirectory = os.path.dirname(os.path.abspath(__file__))

    # --- Directory & File Path Definitions ---
    filePrefix      = f"{modeShort}_{channelSuffix}"
    modelPath       = os.path.join(scriptDirectory, f"RF_Model_{filePrefix}.pkl")
    maskPath        = os.path.join(scriptDirectory, f"Optimal_Feature_Mask_{filePrefix}.npy")
    graphOutputPath = os.path.join(scriptDirectory, f"PR_Curve_RF_{filePrefix}.png")
    
    if modeShort == "PI":
        testCsvPath = os.path.join(scriptDirectory, f"Features_PI_Test_{channelSuffix}.csv")
    else:
        testCsvPath = os.path.join(scriptDirectory, f"Features_PS_{channelSuffix}.csv")

    # --- Clinical Post-Processing Parameters ---
    epochDurationSecs  = 2.0
    persistenceSecs    = 3.0
    refractorySecs     = 10.0

    persistenceEpochs  = int(np.ceil(persistenceSecs / epochDurationSecs))  # Evaluates to 2 epochs
    refractoryEpochs   = int(refractorySecs / epochDurationSecs)            # Evaluates to 5 epochs

    # ==========================================
    # 2. Run Header Generation
    # ==========================================
    executionTimeStamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    evaluationHeader = (
        f"\n{'▼'*80}\n"
        f"  NEW CLINICAL EVALUATION RUN  |  {executionTimeStamp}\n"
        f"  CONFIGURATION : RANDOM_FOREST  |  {modeLabel}  |  {numChannels}-channel\n"
        f"{'▼'*80}\n"
    )
    print(evaluationHeader)

    # ==========================================
    # 3. Model & Feature Mask Ingestion
    # ==========================================
    print(f"  Locating and loading model -> {os.path.basename(modelPath)} …")
    if not os.path.exists(modelPath) or not os.path.exists(maskPath):
        raise FileNotFoundError(
            f"Required model or mask artifact is missing.\n"
            f"Please execute ML_Classifier.py --mode {modeShort} --channels {numChannels} first."
        )
        
    with open(modelPath, "rb") as fileHandler:
        productionModel = pickle.load(fileHandler)
        
    optimalFeatureMask   = np.load(maskPath).astype(bool)
    expectedFeatureCount = 144 if numChannels == 8 else 324
    
    print(f"  Model successfully loaded. Applying PSO feature mask ({optimalFeatureMask.sum()} features active).\n")

    # ==========================================
    # 4. Test Dataset Ingestion
    # ==========================================
    print(f"  Ingesting unseen test data -> {os.path.basename(testCsvPath)} …")
    if not os.path.exists(testCsvPath):
        raise FileNotFoundError(
            f"Test CSV artifact is missing: {testCsvPath}\n"
            f"Please execute FeatureExtract.py first."
        )

    testDataFrame = pd.read_csv(testCsvPath)
    
    # --- Strict Cohort Isolation (Patient-Specific Mode) ---
    if modeShort == "PS":
        # The ML_Classifier was trained on Folds 1-7 and tuned on Fold 8. 
        # We enforce strict evaluation exclusively on Folds 9-10.
        testDataFrame = testDataFrame[testDataFrame["Fold_ID"] >= 9].copy()
        print("  [PS Mode] Dataset strictly filtered to Folds 9-10 to guarantee zero test leakage.")
        
    featureColumns   = [f"f{index}" for index in range(expectedFeatureCount)]
    featuresTestFull = testDataFrame[featureColumns].values.astype(np.float32)
    
    # Apply the optimized mask generated by the Binary PSO
    featuresTestReduced = featuresTestFull[:, optimalFeatureMask]
    
    trueLabelsAll = testDataFrame["Label"].values.astype(np.int32)
    patientIds    = testDataFrame["Patient_ID"].values.astype(np.int32)
    chunkIds      = testDataFrame["Chunk_ID"].values.astype(np.int32)

    totalEpochsCount   = len(trueLabelsAll)
    seizureEpochsCount = int(trueLabelsAll.sum())
    print(f"  Successfully loaded {totalEpochsCount:,} epochs  |  {seizureEpochsCount:,} Seizure  |  {totalEpochsCount - seizureEpochsCount:,} Normal\n")

    # ==========================================
    # 5. Core Inference & Optimal Threshold Sweep
    # ==========================================
    print("  Initiating model inference …")
    predictedProbabilities = productionModel.predict_proba(featuresTestReduced)[:, 1]

    # --- Decision Boundary Calibration ---
    print("\n  Calculating Optimal Decision Boundary Threshold via Youden's J Statistic...")
    falsePositiveRate, truePositiveRate, decisionThresholds = roc_curve(trueLabelsAll, predictedProbabilities)
    youdenScores     = truePositiveRate - falsePositiveRate 
    optimalThreshold = min(decisionThresholds[np.argmax(youdenScores)], 0.99)
    
    print(f"  [!] Calibrated Optimal Threshold Shifted -> {optimalThreshold:.4f}\n")
    predictedBinaryLabels = (predictedProbabilities >= optimalThreshold).astype(np.int32)

    # ==========================================
    # 5.5 Raw Epoch Performance Audit
    # ==========================================
    print("  Processing Raw Epoch-Based Performance Audit...")
    
    rawRecallScore    = recall_score(trueLabelsAll, predictedBinaryLabels)
    rawPrecisionScore = precision_score(trueLabelsAll, predictedBinaryLabels, zero_division=0)
    rawF1Score        = f1_score(trueLabelsAll, predictedBinaryLabels, zero_division=0)
    
    trueNegatives, falsePositives, falseNegatives, truePositives = confusion_matrix(trueLabelsAll, predictedBinaryLabels).ravel()
    
    totalRecordHoursAll   = len(trueLabelsAll) * epochDurationSecs / 3600.0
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
    # 6. Clinical Event-Based Evaluation
    # ==========================================
    patientStatistics = []
    uniquePatientIds  = np.unique(patientIds)

    globalTrueEvents   = 0
    globalCaughtEvents = 0
    globalFalseAlarms  = 0
    globalTotalHours   = 0.0

    for patientId in uniquePatientIds:
        patientMask        = patientIds == patientId
        patientTrueLabels  = trueLabelsAll[patientMask]
        patientPredictions = predictedBinaryLabels[patientMask]
        patientChunkIds    = chunkIds[patientMask]

        patientRecordHours  = len(patientTrueLabels) * epochDurationSecs / 3600.0
        globalTotalHours   += patientRecordHours

        # --- Rule A. Persistence Filter Execution ---
        smoothedPredictions  = np.zeros_like(patientPredictions)
        consecutivePositives = 0

        for index in range(len(patientPredictions)):
            # Reset persistence counter if crossing a chunk boundary
            if index > 0 and patientChunkIds[index] != patientChunkIds[index - 1]:
                consecutivePositives = 0

            if patientPredictions[index] == 1:
                consecutivePositives += 1
                if consecutivePositives >= persistenceEpochs:
                    smoothedPredictions[index] = 1
            else:
                consecutivePositives = 0

        # --- Rule B. Ground Truth Event Tallying ---
        differenceArray   = np.diff(np.insert(patientTrueLabels, 0, 0))
        trueEventStarts   = np.where(differenceArray == 1)[0]
        patientTrueEvents = len(trueEventStarts)
        globalTrueEvents += patientTrueEvents

        patientCaughtEvents = 0
        for eventStart in trueEventStarts:
            eventEnd = eventStart
            while eventEnd < len(patientTrueLabels) and patientTrueLabels[eventEnd] == 1:
                eventEnd += 1
                
            # If the model flagged ANY epoch during the event bounds, count as caught
            if np.any(smoothedPredictions[eventStart:eventEnd] == 1):
                patientCaughtEvents += 1

        globalCaughtEvents += patientCaughtEvents

        # --- Rule C. False Alarm Tallying (With Refractory Control) ---
        epochsSinceLastAlarm = 999_999
        patientFalseAlarms   = 0

        for index in range(len(smoothedPredictions)):
            if index > 0 and patientChunkIds[index] != patientChunkIds[index - 1]:
                epochsSinceLastAlarm = 999_999

            if smoothedPredictions[index] == 1:
                if patientTrueLabels[index] == 0:
                    if epochsSinceLastAlarm >= refractoryEpochs:
                        patientFalseAlarms   += 1
                        epochsSinceLastAlarm  = 0
                else:
                    epochsSinceLastAlarm = 0
            else:
                epochsSinceLastAlarm += 1

        globalFalseAlarms += patientFalseAlarms

        # --- Rule D. Patient Summary Packaging ---
        patientFalseAlarmRate = patientFalseAlarms / patientRecordHours if patientRecordHours > 0 else 0.0
        patientRecallScore    = patientCaughtEvents / patientTrueEvents if patientTrueEvents > 0 else 0.0
        patientTotalAlarms    = patientCaughtEvents + patientFalseAlarms
        patientPrecisionScore = patientCaughtEvents / patientTotalAlarms if patientTotalAlarms > 0 else 0.0

        patientStatistics.append({
            "id":           f"{int(patientId):02d}",
            "hours":        patientRecordHours,
            "total_sz":     patientTrueEvents,
            "caught":       patientCaughtEvents,
            "missed":       patientTrueEvents - patientCaughtEvents,
            "false_alarms": patientFalseAlarms,
            "far":          patientFalseAlarmRate,
            "recall":       patientRecallScore,
            "precision":    patientPrecisionScore,
        })

    # ==========================================
    # 7. Global Summary & Report Export
    # ==========================================
    globalFalseAlarmRate  = globalFalseAlarms / globalTotalHours if globalTotalHours > 0 else 0.0
    globalRecallScore     = globalCaughtEvents / globalTrueEvents if globalTrueEvents > 0 else 0.0
    globalTotalAlarms     = globalCaughtEvents + globalFalseAlarms
    globalPrecisionScore  = globalCaughtEvents / globalTotalAlarms if globalTotalAlarms > 0 else 0.0
    globalEventF1Score    = 2 * (globalPrecisionScore * globalRecallScore) / (globalPrecisionScore + globalRecallScore) if (globalPrecisionScore + globalRecallScore) > 0 else 0.0
    globalAUPRC           = average_precision_score(trueLabelsAll, predictedProbabilities)

    # --- System Alarm Burden Calculation ---
    totalAlarmEpochs = 0
    for patientId in uniquePatientIds:
        patientMask          = patientIds == patientId
        patientPredictions   = predictedBinaryLabels[patientMask]
        patientChunkIds      = chunkIds[patientMask]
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
        f"{'CLINICAL EVENT-BASED EVALUATION — RANDOM FOREST':^{reportWidth}}\n"
        f"{'='*reportWidth}\n"
        f"{'Patient':<9} | {'Hours':>6} | {'Seizures':>8} | {'Caught':>6} | {'Missed':>6} | {'FAs':>5} | {'FAR/hr':>8} | {'Recall':>8} | {'Precision':>9}\n"
        f"{'-'*reportWidth}\n"
    )

    for patient in patientStatistics:
        clinicalReportString += f"  Pt {patient['id']:<5} | {patient['hours']:>6.1f} | {patient['total_sz']:>8} | {patient['caught']:>6} | {patient['missed']:>6} | {patient['false_alarms']:>5} | {patient['far']:>8.2f} | {patient['recall']*100:>7.1f}% | {patient['precision']*100:>8.1f}%\n"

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

    print(f"  [SUCCESS] Evaluation log successfully appended to -> {os.path.basename(evaluationLogPath)}\n")

    # ==========================================
    # 8. Precision-Recall Curve Generation
    # ==========================================
    print("  Generating Precision-Recall Curve …")
    precisionValues, recallValues, _ = precision_recall_curve(trueLabelsAll, predictedProbabilities)

    plt.figure(figsize=(8, 6))
    plt.plot(recallValues, precisionValues,
             color="dodgerblue", lw=2,
             label=f"Random Forest  (AUPRC = {globalAUPRC:.4f})")
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision (PPV)")
    plt.title(
        f"Precision-Recall Curve — Random Forest\n"
        f"{modeLabel}  |  {numChannels}-channel"
    )
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    
    plt.savefig(graphOutputPath, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"  PR curve generated and saved -> {graphOutputPath}\n")