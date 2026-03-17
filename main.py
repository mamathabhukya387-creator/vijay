import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = pd.read_csv("water_potability.csv")

print("Dataset Loaded Successfully")
print(data.head())

# Separate features and target
X = data.drop("Potability", axis=1)
y = data["Potability"]

# Handle missing values
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# Save model and imputer
joblib.dump(model, "model.pkl")
joblib.dump(imputer, "imputer.pkl")

print("Model and Imputer Saved Successfully")