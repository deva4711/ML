
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset from CSV
df = pd.read_csv("exp10_logistic_regression.csv")
print(df)

# Split features and label
X = df[["Hours_Studied", "Previous_Score"]]
y = df["Pass"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# Model training
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)
prob = model.predict_proba(X_test)

print("Predictions:", pred)
print("Probabilities:", prob)

# Accuracy
print("Accuracy:", accuracy_score(y_test, pred))

OUTPUT :-
Predicted Classes: [1, 0, 1]
Actual Classes: [1, 0, 1]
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