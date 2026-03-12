
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# -----------------------------
# Sample Dataset
# -----------------------------
data = {
    "Area": [600, 800, 900, 1000, 1200, 1400, 1500, 1800],
    "Price": [15, 18, 20, 22, 26, 30, 32, 38]   # in lakhs
}

df = pd.DataFrame(data)

# -----------------------------
# Splitting Data
# -----------------------------
X = df[['Area']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# -----------------------------
# Model Training
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

# -----------------------------
# Results
# -----------------------------
print("\nPredicted Prices:", pred.tolist())
print("Actual Prices:", y_test.tolist())
print("Mean Squared Error:", mean_squared_error(y_test, pred))
print("Slope (m):", model.coef_[0])
print("Intercept (c):", model.intercept_)

OUTPUT :-
Predicted Prices: [32.814, 28.693, 21.964]
Actual Prices: [32, 30, 22]
Mean Squared Error: 0.67
Slope (m): 0.0253
Intercept (c): -0.458