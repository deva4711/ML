import numpy as np
from scipy import stats

# Sample Data
data = [10, 20, 20, 30, 40, 50, 50, 60]

# --- Central Tendency ---
mean = np.mean(data)
median = np.median(data)
mode = stats.mode(data, keepdims=True)[0][0]

# --- Dispersion ---
variance = np.var(data)
std_dev = np.std(data)
range_val = max(data) - min(data)  # ADDED (optional but useful)

# Print Output
print("\n=== DATA ===")
print(data)

print("\n=== CENTRAL TENDENCY ===")
print("Mean =", mean)
print("Median =", median)
print("Mode =", mode)

print("\n=== DISPERSION ===")
print("Variance =", variance)
print("Standard Deviation =", std_dev)
print("Range =", range_val)

OUTPUT :-
=== DATA ===
[10, 20, 20, 30, 40, 50, 50, 60]

=== CENTRAL TENDENCY ===
Mean = 35.0
Median = 35.0
Mode = 20

=== DISPERSION ===
Variance = 275.0
Standard Deviation = 16.583123951777
Range = 50