import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Create sample dataset
data = {
    "Time": ["Morning", "Evening", "Night", "Morning", "Night", "Evening", "Morning", "Night"],
    "Location": ["City", "Highway", "City", "Highway", "City", "Highway", "City", "Highway"],
    "Weather": ["Clear", "Rain", "Fog", "Clear", "Rain", "Fog", "Clear", "Rain"],
    "Speed": [60, 100, 80, 120, 50, 110, 70, 130],
    "Severity": ["Minor", "Serious", "Serious", "Critical", "Minor", "Critical", "Minor", "Critical"]
}

df = pd.DataFrame(data)

# Encode categorical variables
le = LabelEncoder()

for column in ["Time", "Location", "Weather", "Severity"]:
    df[column] = le.fit_transform(df[column])

# Features and target
X = df.drop("Severity", axis=1)
y = df["Severity"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)
