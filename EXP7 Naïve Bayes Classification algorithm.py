import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# -----------------------------
# Sample Dataset
# -----------------------------
data = {
    "Email_Length": [120, 40, 300, 180, 95, 390, 600, 55],
    "Uppercase_Words": [2, 10, 1, 4, 8, 1, 0, 6],
    "Special_Chars": [3, 15, 1, 4, 10, 2, 1, 9],
    "Spam": [0, 1, 0, 0, 1, 0, 0, 1]   # 1 = spam, 0 = not spam
}

df = pd.DataFrame(data)

# -----------------------------
# Model Training
# -----------------------------
X = df[['Email_Length', 'Uppercase_Words', 'Special_Chars']]
y = df['Spam']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

model = GaussianNB()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

print("\nPredicted Labels:", pred.tolist())
print("Actual Labels:", y_test.tolist())
print("Accuracy:", accuracy_score(y_test, pred))

OUTPUT :-
Predicted Labels: [0, 1, 0]
Actual Labels: [0, 1, 0]
Accuracy: 1.0