"""
=============================================================================
EEG Signal Visualization Module
=============================================================================
Description:
Generates high-quality, standardized visualizations of EEG signals across 
different clinical states (Baseline, Artefact, Seizure). It extracts specific 
time windows from EDF archives, applies necessary bandpass and notch filters, 
and renders both stacked comparative plots and isolated single-state views.

Key Features:
  - Strict scale enforcement across subplots (sharey=True) to allow accurate 
    visual amplitude comparison.
  - Generates multiple channel configurations (Curated, Chaotic, Mixed) to 
    highlight different physiological and technical artifacts.
  - Outputs finalized charts in both PDF (vector) and PNG formats.
=============================================================================
"""

import mne
import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib

# Enforce headless rendering to bypass Qt/X11 display requirements in server environments
matplotlib.use('Agg')

# ==========================================
# 1. Configuration & Path Definitions
# ==========================================
scriptDirectory = os.path.dirname(os.path.abspath(__file__))
targetFilePath  = os.path.abspath(os.path.join(scriptDirectory, "..", "..", "chbmit_dataset", "chb01", "chb01_03.edf"))

windowLengthSeconds = 5.0

seizureStartTime  = 2996.0       
baselineStartTime = 1000.0      
artefactStartTime = 150.0       

# ==========================================
# 2. Data Ingestion & Preprocessing
# ==========================================
rawEdfData = mne.io.read_raw_edf(targetFilePath, preload=True)

# Apply standard clinical bandpass and powerline notch filters
rawEdfData.filter(l_freq=0.5, h_freq=50.0)
rawEdfData.notch_filter(freqs=60.0)

# Extract standard 10-20 system channel identifiers (First 23 channels)
allChannelNames = rawEdfData.ch_names[:23]

# ==========================================
# 3. Temporal Window Extraction
# ==========================================
rawBaseline = rawEdfData.copy().crop(tmin=baselineStartTime, tmax=baselineStartTime + windowLengthSeconds)
rawArtefact = rawEdfData.copy().crop(tmin=artefactStartTime, tmax=artefactStartTime + windowLengthSeconds)
rawSeizure  = rawEdfData.copy().crop(tmin=seizureStartTime,  tmax=seizureStartTime + windowLengthSeconds)

dataBaselineFull, timeArray = rawBaseline.get_data(return_times=True)
dataArtefactFull = rawArtefact.get_data()
dataSeizureFull  = rawSeizure.get_data()

# ==========================================
# 4. Target Channel Configurations
# ==========================================
# Configuration 1: Curated selection demonstrating clear examples of all states
curatedChannelList = ['FP1-F7', 'FP2-F4', 'F7-T7', 'F4-C4', 'FT9-FT10']

# Configuration 2: Inferior Temporal focus showcasing massive colliding spikes
chaoticChannelList = ['P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8', 'F7-T7']

# Configuration 3: Right hemisphere focus showing muscle artifact during ictal discharge
mixedChannelList   = ['FP2-F8', 'F8-T8', 'FP2-F4', 'F4-C4', 'C4-P4']

# ==========================================
# 5. Visualization Generation Functions
# ==========================================
def plotComparison(channelList, fileNameSuffix):
    """
    Renders all three clinical states stacked vertically for a designated channel subset.
    Enforces shared axes to guarantee scale consistency.
    """
    channelIndices = [allChannelNames.index(channel) for channel in channelList]
    
    dataBaseline = dataBaselineFull[channelIndices, :]
    dataArtefact = dataArtefactFull[channelIndices, :]
    dataSeizure  = dataSeizureFull[channelIndices, :]
    
    # Enforce shared Y-axis to strictly align vertical scales across all subplots
    figureObj, axesList = plt.subplots(3, 1, figsize=(10, 8), sharex=True, sharey=True)
    voltageOffset = 150e-6  
    
    datasetMappings = [
        (dataBaseline, 'Baseline (Inter-ictal)', axesList[0]),
        (dataArtefact, 'Artefact (e.g., Eye Blink/Muscle)', axesList[1]),
        (dataSeizure, 'Seizure (Ictal)', axesList[2])
    ]

    for dataMatrix, plotTitle, axisObj in datasetMappings:
        for index in range(len(channelList)):
            axisObj.plot(timeArray, dataMatrix[index, :] - (index * voltageOffset), color='black', linewidth=0.8)
        
        axisObj.set_title(plotTitle, loc='left', fontweight='bold')
        axisObj.set_yticks([-index * voltageOffset for index in range(len(channelList))])
        axisObj.set_yticklabels(channelList)
        
        # Clean up chart borders
        axisObj.spines['top'].set_visible(False)
        axisObj.spines['right'].set_visible(False)
        axisObj.spines['bottom'].set_visible(False)
        
        if axisObj != axesList[2]:
            axisObj.tick_params(bottom=False)

    axesList[2].set_xlabel('Time (seconds)', fontweight='bold')
    axesList[2].spines['bottom'].set_visible(True)
    
    # Establish a global Y-axis label encompassing all subplots
    figureObj.supylabel('Voltage (Channels offset by 150 $\mu$V)', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(f'scaled_comparison_{fileNameSuffix}.pdf', dpi=300)
    plt.savefig(f'scaled_comparison_{fileNameSuffix}.png', dpi=300)
    plt.close(figureObj)

def plotSingleState(fullDataMatrix, channelList, stateTitle, fileNameSuffix):
    """
    Renders an isolated clinical state with increased vertical spacing to 
    prevent signal overlap during high-amplitude events.
    """
    channelIndices = [allChannelNames.index(channel) for channel in channelList]
    isolatedData   = fullDataMatrix[channelIndices, :]
    
    figureObj, axisObj = plt.subplots(1, 1, figsize=(10, 6))
    voltageOffset      = 300e-6 
    
    for index in range(len(channelList)):
        axisObj.plot(timeArray, isolatedData[index, :] - (index * voltageOffset), color='black', linewidth=1.0)
    
    axisObj.set_title(stateTitle, loc='left', fontweight='bold', fontsize=14)
    axisObj.set_yticks([-index * voltageOffset for index in range(len(channelList))])
    axisObj.set_yticklabels(channelList)
    
    # Clean up chart borders
    axisObj.spines['top'].set_visible(False)
    axisObj.spines['right'].set_visible(False)
    axisObj.spines['left'].set_visible(False) 
    
    axisObj.set_xlabel('Time (seconds)', fontweight='bold')
    axisObj.set_ylabel('Voltage (Channels offset by 300 $\mu$V)', fontweight='bold', labelpad=20)
    
    plt.tight_layout()
    plt.savefig(f'scaled_single_{fileNameSuffix}.pdf', dpi=300)
    plt.savefig(f'scaled_single_{fileNameSuffix}.png', dpi=300)
    plt.close(figureObj)

# ==========================================
# 6. Artifact Generation Execution
# ==========================================

# Render Comparative Stacked Plots
plotComparison(curatedChannelList, "1_Curated_Best")
plotComparison(chaoticChannelList, "2_Chaotic_Seizure")
plotComparison(mixedChannelList, "3_Seizure_With_Artefact")

# Render Isolated State Plots (Expanded Spacing)
# 1. Baseline View (Broad regional coverage)
plotSingleState(dataBaselineFull, curatedChannelList, 'Baseline (Inter-ictal)', 'baseline_curated')

# 2. Artefact View (Highlights ocular and muscular interference)
plotSingleState(dataArtefactFull, curatedChannelList, 'Artefacts (Blinks & Muscle)', 'artefact_curated')

# 3. Seizure View - Clean Morphology
plotSingleState(dataSeizureFull, curatedChannelList, 'Clean Rhythmic Seizure (Ictal)', 'seizure_clean')

# 4. Seizure View - Chaotic High-Amplitude Morphology
plotSingleState(dataSeizureFull, chaoticChannelList, 'Chaotic High-Amplitude Seizure (Ictal)', 'seizure_chaotic')

print("Successfully generated all 7 requested PDF and PNG visualization artifacts!")