# model.py

import yfinance as yf
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# -----------------------------
# Download Data
# -----------------------------
ticker = "AAPL"
start_date = "2015-01-01"
end_date = "2024-01-01"

df = yf.download(ticker, start=start_date, end=end_date)

# -----------------------------
# Feature Engineering
# -----------------------------

df['Return'] = df['Close'].pct_change()
df['SMA_10'] = df['Close'].rolling(10).mean()
df['SMA_20'] = df['Close'].rolling(20).mean()
df['EMA_10'] = df['Close'].ewm(span=10).mean()
df['Volatility'] = df['Close'].rolling(10).std()

df['Lag1'] = df['Return'].shift(1)
df['Lag2'] = df['Return'].shift(2)
df['Lag3'] = df['Return'].shift(3)

# RSI
delta = df['Close'].diff()
gain = delta.where(delta > 0, 0).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / loss
df['RSI'] = 100 - (100 / (1 + rs))

# Target
df['Target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)

df.dropna(inplace=True)

features = ['SMA_10','SMA_20','EMA_10','Volatility',
            'Lag1','Lag2','Lag3','RSI']

X = df[features]
y = df['Target']

# -----------------------------
# Scaling
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, shuffle=False
)

# -----------------------------
# Train Models
# -----------------------------

# Logistic
lr = LogisticRegression(max_iter=2000)
lr.fit(X_train, y_train)

# Random Forest (stronger)
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=12,
    min_samples_split=5,
    random_state=42
)
rf.fit(X_train, y_train)

# Naive Bayes
nb = GaussianNB()
nb.fit(X_train, y_train)

# -----------------------------
# Evaluate
# -----------------------------

models = {
    "Logistic": lr,
    "RandomForest": rf,
    "NaiveBayes": nb
}

best_model = None
best_accuracy = 0

print("\nModel Accuracies:\n")

for name, model in models.items():
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"{name}: {acc*100:.2f}%")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model

print("\nBest Model Accuracy:", best_accuracy*100)

# -----------------------------
# Save Everything
# -----------------------------

joblib.dump(best_model, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(rf, "rf_model.pkl")   # for feature importance
joblib.dump(models, "all_models.pkl")

print("\nSaved successfully.")