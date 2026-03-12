ML LAB // EXP 11 // Multi-Layer Perceptron (MLP) algorithm

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("exp11_decision_tree.csv")
print(df)

X = df[["Hours_Studied", "Previous_Score"]]
y = df["Pass"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# Train model
model = DecisionTreeClassifier(criterion="entropy", max_depth=3)
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)
print("Predictions:", pred)

# Accuracy
print("Accuracy:", accuracy_score(y_test, pred))

# Plot tree
plot_tree(model, filled=True,
          feature_names=["Hours_Studied", "Previous_Score"])
plt.show()

OUTPUT :-
Predicted: [1, 1, 0]
Actual: [1, 1, 0]
Accuracy: 1.0

DATA SET (as shown in PDF)
Hours_Studied | Previous_Score | Pass
1 | 30 | 0
2 | 35 | 0
3 | 40 | 0
4 | 45 | 0
5 | 50 | 0
6 | 55 | 1
7 | 60 | 1
8 | 65 | 1
9 | 70 | 1
10 | 80 | 1
