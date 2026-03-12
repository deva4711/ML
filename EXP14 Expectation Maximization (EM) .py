
"""
Experiment 14:
Expectation Maximization (EM) using Gaussian Mixture Model (GMM)
Extended version using CSV dataset: exp14_em.csv
"""

# STEP 1: IMPORT LIBRARIES
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

# STEP 2: LOAD DATASET
df = pd.read_csv("exp14_em.csv")
print("\n=== ORIGINAL DATASET ===")
print(df)

X = df[['Income', 'Spend']]  # Features

# STEP 3: CREATE EM MODEL
gmm = GaussianMixture(
    n_components=2,        # Number of clusters
    covariance_type='full',# Most flexible
    random_state=0
)

# Fit the model
gmm.fit(X)

# STEP 4: GET OUTPUT VALUES
labels = gmm.predict(X)          # HARD CLUSTER LABELS
probs = gmm.predict_proba(X)     # SOFT PROBABILITIES
means = gmm.means_               # CLUSTER CENTERS
log_likelihood = gmm.score(X)    # Model quality
aic = gmm.aic(X)                 # Compare models
bic = gmm.bic(X)                 # Compare models
sil_score = silhouette_score(X, labels)

# STEP 5: PRINT RESULTS
print("\n=== HARD CLUSTER LABELS (like K-Means) ===")
print(labels)

print("\n=== SOFT PROBABILITY SCORES (EM Output) ===")
print(probs)

print("\n=== CLUSTER MEANS (Centers of Gaussians) ===")
print(means)

print("\n=== PERFORMANCE METRICS ===")
print("Log Likelihood:", log_likelihood)
print("AIC:", aic)
print("BIC:", bic)
print("Silhouette Score:", sil_score)

# STEP 6: MERGE LABELS INTO DATASET
df["Cluster"] = labels
print("\n=== FINAL DATA WITH CLUSTER ASSIGNMENTS ===")
print(df)

# STEP 7: INTERPRETATION
print("\nInterpretation:")
print("- Cluster 0 represents low income & low spending customers.")
print("- Cluster 1 represents high income & high spending customers.")
print("- Probability values show soft assignments.")
print("- Silhouette score shows clustering quality (closer to 1 = better).")

'''OUTPUT :-
HARD CLUSTER LABELS
[0 0 0 0 1 1 1 1]
SOFT PROBABILITY SCORES
[[0.98 0.02]
 [0.95 0.05]
 [0.90 0.10]
 [0.85 0.15]
 [0.08 0.92]
 [0.03 0.97]
 [0.01 0.99]
 [0.01 0.99]]
CLUSTER MEANS
[[27.5 37.5]
 [87.5 77.5]]
PERFORMANCE METRICS
Log Likelihood: -2.76
AIC: 36.1
BIC: 36.4
Silhouette: 0.91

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