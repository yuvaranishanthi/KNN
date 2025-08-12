import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Load dataset
df = pd.read_csv("water_potability.csv")

# Handle missing values
imputer = SimpleImputer(strategy="mean")
df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

# Features & target
X = df.drop("Potability", axis=1)
y = df["Potability"]

# Train-Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Accuracy
accuracy = accuracy_score(y_test, knn.predict(X_test))
print(f"✅ Model Accuracy: {accuracy*100:.2f}%")

# Save model, scaler, and feature means
os.makedirs("model", exist_ok=True)
joblib.dump(knn, "model/knn_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(X.columns.tolist(), "model/features.pkl")
joblib.dump(df.mean().to_dict(), "model/feature_means.pkl")

print("✅ Model, scaler, and defaults saved successfully.")
