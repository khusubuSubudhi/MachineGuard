from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

# Dataset configuration
FILE_PATH = Path("ml/data/raw/105.mat")
SAMPLING_RATE = 12000

# Load MATLAB file
data = loadmat(FILE_PATH)
signal = data["X105_DE_time"].flatten()

# Create time axis
time = np.arange(len(signal)) / SAMPLING_RATE

# Calculate basic signal properties
rms = np.sqrt(np.mean(signal ** 2))
duration = len(signal) / SAMPLING_RATE

print("FILE: 105.mat")
print("Fault: Inner Race, 0.007 inch")
print(f"Sampling rate: {SAMPLING_RATE} Hz")
print(f"Number of samples: {len(signal)}")
print(f"Duration: {duration:.4f} seconds")
print(f"RMS: {rms:.6f}")

# Plot full signal and a zoomed section
fig, axes = plt.subplots(2, 1, figsize=(12, 7))

axes[0].plot(time, signal, linewidth=0.5)
axes[0].set_title("CWRU 105 - Full Drive-End Vibration Signal")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True, alpha=0.3)

zoom_samples = 2000
axes[1].plot(time[:zoom_samples], signal[:zoom_samples], linewidth=0.8)
axes[1].set_title("Zoomed View - First 2000 Samples")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Amplitude")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()

# Save visualization
output_path = Path("ml/results/105_de_waveform.png")
plt.savefig(output_path, dpi=150)
print(f"\nPlot saved to: {output_path}")
