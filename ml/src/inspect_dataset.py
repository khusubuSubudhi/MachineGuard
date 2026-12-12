from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("ml/data/raw")

files = ["97.mat", "105.mat", "118.mat", "130.mat"]

print("\n========== CWRU DATASET INSPECTION ==========\n")

for filename in files:
    path = DATA_DIR / filename
    data = loadmat(path)

    de_keys = [k for k in data if k.endswith("_DE_time")]

    print(f"\nFile: {filename}")

    if not de_keys:
        print("Drive-end signal not found!")
        continue

    signal = data[de_keys[0]].flatten()
    rpm_keys = [k for k in data if k.endswith("RPM")]

    print(f"DE variable: {de_keys[0]}")
    print(f"Samples: {len(signal)}")
    print(f"Mean: {np.mean(signal):.6f}")
    print(f"Standard deviation: {np.std(signal):.6f}")
    print(f"RMS: {np.sqrt(np.mean(signal**2)):.6f}")

    if rpm_keys:
        print(f"RPM: {data[rpm_keys[0]].flatten()}")

print("\n========== INSPECTION COMPLETE ==========")
