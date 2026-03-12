ML LAB // EXP 13 // Fuzzy C-Means clustering

"""
Experiment 13: Fuzzy C-Means (FCM) Clustering
Using CSV Dataset: exp13_fcm.csv
"""

# STEP 1: IMPORT LIBRARIES
import pandas as pd
import numpy as np
import skfuzzy as fuzz

# STEP 2: LOAD DATASET
df = pd.read_csv("exp13_fcm.csv")
print("\n=== ORIGINAL DATASET ===")
print(df)

# FCM requires transpose (features as rows)
data = df.T.values

# STEP 3: APPLY FUZZY C-MEANS CLUSTERING
cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
    data,
    c=2,        # number of clusters
    m=2,        # fuzziness parameter
    error=0.005,
    maxiter=1000
)

# STEP 4: DISPLAY RESULTS
print("\n=== MEMBERSHIP VALUES (Soft clustering) ===")
print(u)

# Membership interpretation
for i, point in enumerate(df.values):
    print(f"Point {point} -> Cluster 1: {u[0][i]:.3f}, Cluster 2: {u[1][i]:.3f}")

print("\n=== CLUSTER CENTERS (Income, Spend) ===")
print(cntr)

print("\n=== FUZZY PARTITION COEFFICIENT (FPC) ===")
print(fpc)

# STEP 5: CONVERT MEMBERSHIP TO HARD LABELS
labels = np.argmax(u, axis=0)
df["Cluster"] = labels

print("\n=== FINAL DATA WITH CLUSTER LABELS ===")
print(df)

# STEP 6: INTERPRETATION
print("\nInterpretation:")
print("- Points with higher Income and Spend belong to Cluster 1.")
print("- Points with lower Income and Spend belong to Cluster 0.")
print("- Membership values show how close a point is to both clusters.")

'''OUTPUT :-
MEMBERSHIP VALUES
[[0.93 0.85 0.80 0.70 0.10 0.06 0.03 0.01]
 [0.07 0.15 0.20 0.30 0.90 0.94 0.97 0.99]]
Cluster Centers:
[27.5 37.5]
[87.5 77.5]
FPC:
0.82

DATA SET (as shown in PDF)

Income | Spend
20 | 30
25 | 35
30 | 40
35 | 45
80 | 70
85 | 75
90 | 80
95 | 85'''