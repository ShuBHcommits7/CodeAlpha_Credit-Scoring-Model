import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Create dataset
data = {
    "income": [5000, 4000, 3000, 7000],
    "debt": [1000, 5000, 2500, 2000],
    "payment_history": ["good", "poor", "good", "poor"],
    "Creditworthy": ["yes", "no", "yes", "no"]
}

# Create DataFrame
df = pd.DataFrame(data)

# Encode categorical columns
le_payment = LabelEncoder()
df["payment_history"] = le_payment.fit_transform(df["payment_history"])

le_credit = LabelEncoder()
df["Creditworthy"] = le_credit.fit_transform(df["Creditworthy"])

# Features and target
X = df.drop("Creditworthy", axis=1)
y = df["Creditworthy"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Predictions:", y_pred)
print("Actual Values:", y_test.values)
print("Accuracy:", accuracy)