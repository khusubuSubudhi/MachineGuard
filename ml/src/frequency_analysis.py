from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.fft import rfft, rfftfreq
from scipy.signal import detrend, windows

FS = 12000

data = loadmat("ml/data/raw/105.mat")
signal = data["X105_DE_time"].flatten()

signal = detrend(signal)
window = windows.hann(len(signal))

fft_values = rfft(signal * window)
frequencies = rfftfreq(len(signal), d=1 / FS)

amplitude = 2 * np.abs(fft_values) / np.sum(window)
amplitude[0] /= 2

index = np.argmax(amplitude[1:]) + 1

print("FFT ANALYSIS")
print(f"Sampling rate: {FS} Hz")
print(f"Frequency resolution: {FS / len(signal):.4f} Hz")
print(f"Nyquist frequency: {FS / 2} Hz")
print(f"Dominant frequency: {frequencies[index]:.2f} Hz")

plt.figure(figsize=(12, 5))
plt.plot(frequencies, amplitude, linewidth=0.7)
plt.title("CWRU 105 - Drive-End Frequency Spectrum")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.xlim(0, FS / 2)
plt.grid(True, alpha=0.3)
plt.tight_layout()

output = Path("ml/results/105_de_fft.png")
plt.savefig(output, dpi=150)
print(f"Plot saved to: {output}")
