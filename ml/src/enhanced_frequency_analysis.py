from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.fft import rfft, rfftfreq
from scipy.signal import detrend, windows, find_peaks

# -------------------------------------------------
# 1. Configuration
# -------------------------------------------------
FILE_PATH = Path("ml/data/raw/105.mat")
FS = 12000
RPM = 1797

OUTPUT_DIR = Path("ml/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# 2. Load vibration signal
# -------------------------------------------------
data = loadmat(FILE_PATH)
signal = data["X105_DE_time"].flatten()

# Remove DC/trend
signal = detrend(signal)

# Apply Hann window
window = windows.hann(len(signal))
windowed_signal = signal * window

# -------------------------------------------------
# 3. FFT calculation
# -------------------------------------------------
fft_values = rfft(windowed_signal)
frequencies = rfftfreq(len(signal), d=1 / FS)

amplitude = 2 * np.abs(fft_values) / np.sum(window)

# Correct DC and Nyquist scaling
amplitude[0] /= 2
if len(signal) % 2 == 0:
    amplitude[-1] /= 2

# -------------------------------------------------
# 4. Shaft rotational frequency
# -------------------------------------------------
shaft_frequency = RPM / 60

print("\n========== SIGNAL INFORMATION ==========")
print(f"Sampling frequency: {FS} Hz")
print(f"Number of samples: {len(signal)}")
print(f"Recording duration: {len(signal) / FS:.4f} seconds")
print(f"Frequency resolution: {FS / len(signal):.4f} Hz")
print(f"Nyquist frequency: {FS / 2:.2f} Hz")
print(f"Motor speed: {RPM} RPM")
print(f"Shaft rotational frequency: {shaft_frequency:.3f} Hz")

# -------------------------------------------------
# 5. Identify dominant frequency peaks
# -------------------------------------------------
peaks, properties = find_peaks(amplitude, prominence=0.001)

# Sort peaks by amplitude
sorted_indices = peaks[np.argsort(amplitude[peaks])[::-1]]
top_indices = sorted_indices[:10]

peak_data = []

print("\n========== TOP 10 FREQUENCY PEAKS ==========")

for rank, index in enumerate(top_indices, start=1):
    frequency = frequencies[index]
    peak_amplitude = amplitude[index]

    peak_data.append({
        "rank": rank,
        "frequency_hz": frequency,
        "amplitude": peak_amplitude
    })

    print(
        f"{rank:2d}. Frequency: {frequency:9.2f} Hz"
        f" | Amplitude: {peak_amplitude:.6f}"
    )

# Save peak table
peak_df = pd.DataFrame(peak_data)
peak_df.to_csv(OUTPUT_DIR / "105_top_frequency_peaks.csv", index=False)

# -------------------------------------------------
# 6. Plot low and high frequency regions
# -------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(13, 9))

# Low frequency
low_mask = frequencies <= 1000
axes[0].plot(
    frequencies[low_mask],
    amplitude[low_mask],
    linewidth=0.8
)
axes[0].axvline(
    shaft_frequency,
    linestyle="--",
    label=f"Shaft frequency: {shaft_frequency:.2f} Hz"
)
axes[0].set_title("Low-Frequency Spectrum (0–1000 Hz)")
axes[0].set_xlabel("Frequency (Hz)")
axes[0].set_ylabel("Amplitude")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# High frequency
high_mask = frequencies >= 1000
axes[1].plot(
    frequencies[high_mask],
    amplitude[high_mask],
    linewidth=0.7
)
axes[1].set_title("High-Frequency Spectrum (1000–6000 Hz)")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()

plot_path = OUTPUT_DIR / "105_enhanced_fft.png"
plt.savefig(plot_path, dpi=150)
plt.close()

print("\n========== OUTPUT FILES ==========")
print(f"FFT plot: {plot_path}")
print(f"Peak CSV: {OUTPUT_DIR / '105_top_frequency_peaks.csv'}")
print("\nAnalysis completed successfully.")
