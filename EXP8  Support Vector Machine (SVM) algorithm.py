
# Support Vector Machine Classification

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# -----------------------------
# Sample Dataset
# -----------------------------
data = {
    "Radius": [10, 12, 15, 9, 20, 18, 11, 25],
    "Texture": [14, 16, 20, 10, 30, 28, 13, 35],
    "Smoothness": [0.1, 0.12, 0.15, 0.11, 0.2, 0.18, 0.13, 0.22],
    "Malignant": [0, 0, 1, 0, 1, 1, 0, 1]   # 1 = malignant, 0 = benign
}

df = pd.DataFrame(data)

# -----------------------------
# Train-Test Split
# -----------------------------
X = df[['Radius', 'Texture', 'Smoothness']]
y = df['Malignant']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# -----------------------------
# SVM Model
# -----------------------------
model = SVC(kernel="rbf")   # RBF kernel is most common
model.fit(X_train, y_train)

pred = model.predict(X_test)

# -----------------------------
# Results
# -----------------------------
print("Predicted:", pred.tolist())
print("Actual    :", y_test.tolist())
print("Accuracy  :", accuracy_score(y_test, pred))

OUTPUT :-
Predicted: [1, 0, 1]
Actual    : [1, 0, 1]
Accuracy  : 1.0

(Output varies based on split)