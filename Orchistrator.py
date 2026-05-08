"""
=============================================================================
Master Orchestrator — DL (GPU) & ML (CPU) Execution Pipelines
=============================================================================
Description:
This script acts as the master orchestrator for the entire training pipeline 
following data preprocessing and normalization. It isolates execution streams 
to maximize hardware utilization without triggering memory overflow.

Execution Flow:
1. CPU Thread (Background): 
   Executes FeatureExtract.py followed by ML_Classifier.py. 
   (These modules inherently process all 8/18ch and PI/PS combinations internally).
2. GPU Thread (Foreground - Sequential):
   Iterates sequentially through CNN_Train.py, TCN_Train.py, Hybrid_Train.py, 
   and UDA_Train.py. For each architecture, it cycles through 8 and 18 channels, 
   for both PI and PS paradigms. Strict sequential execution prevents GPU 
   Out-Of-Memory (OOM) exceptions.
=============================================================================
"""

import subprocess
import sys
import os
import threading
import time

# ==========================================
# 1. Configuration & Path Definitions
# ==========================================
scriptDirectory = os.path.dirname(os.path.abspath(__file__))

# Deep Learning Scripts (GPU Bound Architecture)
dlScriptsList = [
    "Hybrid_Train.py",
    "UDA_Train.py"
]

# Machine Learning Scripts (CPU Bound Architecture)
featureExtractionScript = os.path.join(scriptDirectory, "FeatureExtract.py")
mlClassifierScript      = os.path.join(scriptDirectory, "ML_Classifier.py")

# Iteration Targets
targetChannels = [8, 18]
executionModes = ["PI", "PS"]

# ── Execution Checkpoint ──────────────────────────────────────────────────
# Include (script, mode, channels) tuples below to bypass configurations 
# completed in a previous session. Clear this list for a full clean run.
completedDlRuns = {
    ("CNN_Train.py", "PI", 8),
    ("CNN_Train.py", "PS", 8),
    ("CNN_Train.py", "PI", 18),
}


# ==========================================
# 2. Subprocess Execution Handlers
# ==========================================
def runDlStage(scriptName, executionMode, channelCount):
    """
    Executes a target Deep Learning Python script as a blocking foreground subprocess.
    """
    scriptPath = os.path.join(scriptDirectory, scriptName)

    print(f"\n{'='*70}")
    print(f" [GPU STAGE] LAUNCHING: {scriptName} | MODE: {executionMode} | CHANNELS: {channelCount}")
    print(f"{'='*70}")
    
    try:
        # Domain-specific handler for UDA script to mitigate VRAM fragmentation
        if scriptName == "UDA_Train.py":
            print(f"  [UDA] Executing Phase A: Pretext SSL...")
            cmdPretext = [sys.executable, scriptPath, "--mode", executionMode, "--channels", str(channelCount), "--phase", "pretext"]
            subprocess.run(cmdPretext, check=True)
            
            print(f"  [VRAM COOLDOWN] Enforcing 15s sleep cycle between UDA Phases...")
            time.sleep(15)
            
            print(f"  [UDA] Executing Phase B: UDA Fine-tuning...")
            weightPath = os.path.join(scriptDirectory, "models", f"{executionMode}_{channelCount}ch", "pretext_weights.h5")
            cmdFinetune = [sys.executable, scriptPath, "--mode", executionMode, "--channels", str(channelCount), "--phase", "finetune", "--pretext_weights", weightPath]
            subprocess.run(cmdFinetune, check=True)

        # Standard handler for the Hybrid and basic scripts
        else:
            executionCmd = [sys.executable, scriptPath, "--mode", executionMode, "--channels", str(channelCount)]
            subprocess.run(executionCmd, check=True)
            
        print(f"\n [GPU STAGE] COMPLETE: {scriptName} ({executionMode} {channelCount}ch) finalized successfully.\n")
        
    except subprocess.CalledProcessError as processError:
        print(f"\n [!] FATAL DL PIPELINE CRASH: {scriptName} terminated with exit code {processError.returncode}.")
        print(f"     Halting the Master Orchestrator to prevent cascading state errors.")
        sys.exit(1)

def runMlPipelineBackground():
    """
    Deploys the CPU-intensive Machine Learning pipeline in an isolated background thread.
    Note: Based on the internal architecture of FeatureExtract.py and ML_Classifier.py,
    they inherently loop over all 4 configurations (8/18ch and PI/PS). 
    Consequently, a single invocation handles the complete matrix.
    """
    print("\n  [CPU THREAD] 🚀 Initiating Background ML Pipeline...")
    try:
        # Phase 1: Feature Extraction (Targeting 18ch specifically — 8ch artifacts assumed complete)
        print(f"  [CPU THREAD] Launching {os.path.basename(featureExtractionScript)} --channels 18 ...")
        subprocess.run([sys.executable, featureExtractionScript, "--channels", "18"], check=True)
        
        # Phase 2: PSO Feature Selection & Random Forest Generation
        print(f"  [CPU THREAD] Launching {os.path.basename(mlClassifierScript)}...")
        subprocess.run([sys.executable, mlClassifierScript], check=True)
        
        print("\n  [CPU THREAD] Background ML Pipeline Completed Successfully!")
        
    except subprocess.CalledProcessError as processError:
        print(f"\n  [!] FATAL ML WORKER CRASH: Exit code {processError.returncode}")
        print(f"      Background CPU processing sequence halted.")


# ==========================================
# 3. Main Execution Flow
# ==========================================
if __name__ == "__main__":
    print("\n" + "X"*70)
    print(" INITIATING MASTER ORCHESTRATOR: PARALLEL GPU & CPU PIPELINES")
    print("X"*70 + "\n")
    
    # ── Pre-Flight Safety Verification ────────────────────────────────────────
    requiredScriptsList = [os.path.join(scriptDirectory, script) for script in dlScriptsList] + [featureExtractionScript, mlClassifierScript]
    for targetScriptPath in requiredScriptsList:
        if not os.path.exists(targetScriptPath):
            print(f"[!] FATAL ERROR: Unable to locate {os.path.basename(targetScriptPath)} within {scriptDirectory}")
            sys.exit(1)

# ── 1. Initialize Background CPU Thread ───────────────────────────────────
    # mlThread = threading.Thread(target=runMlPipelineBackground, daemon=True)
    # mlThread.start()

    # Enforce brief pause to ensure console logs render without collision
    time.sleep(2) 

    # ── 2. Execute Foreground GPU Deep Learning Loop ──────────────────────────
    for dlScript in dlScriptsList:
        
        print("\n" + "#"*70)
        print(f" STARTING ARCHITECTURE WING: {dlScript}")
        print("#"*70)
        
        for channel in targetChannels:
            for executionMode in executionModes:
                if (dlScript, executionMode, channel) in completedDlRuns:
                    print(f"\n  [SKIP] {dlScript} | MODE: {executionMode} | CHANNELS: {channel}ch — Validated as complete.")
                    continue
                runDlStage(dlScript, executionMode, channel)
                print(f"  [VRAM COOLDOWN] Enforcing 15s sleep cycle before subsequent stage...")
                time.sleep(15)


# ── 3. Synchronization & Task Awaiting ────────────────────────────────────
    print("\n" + "="*70)
    print(" ALL DEEP LEARNING (GPU) STAGES COMPLETE.")
    # print(" Checking status of Background ML (CPU) Thread...")
    print("="*70)

    # if mlThread.is_alive():
    #     print("  [WAITING] ML Pipeline is actively crunching features/PSO. Awaiting finalization...")
    #     mlThread.join()
    # else:
    #     print("  [SUCCESS] ML Pipeline operations already finalized.")
    print("\n\n" + "X"*70)
    
    print(" ENTIRE MARATHON ORCHESTRATION SEQUENCE COMPLETE! EVALUATIONS MAY COMMENCE.")
    print("X"*70 + "\n")