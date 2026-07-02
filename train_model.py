import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

# Load dataset
data = pd.read_csv("dataset/AQI.csv")

# Separate features and target
X = data.drop("AQI", axis=1)
y = data["AQI"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create models
rf = RandomForestRegressor(random_state=42)
lr = LinearRegression()
xgb = XGBRegressor(random_state=42)

# Hybrid model
hybrid = VotingRegressor([
    ("rf", rf),
    ("lr", lr),
    ("xgb", xgb)
])

# Train
hybrid.fit(X_train, y_train)

# Save model
joblib.dump(hybrid, "model/hybrid_model.pkl")

print("Hybrid model trained successfully!") 