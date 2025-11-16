import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Q1–Q5 = survey questions (1–5 rating scale)
# target: 0 = Introvert, 1 = Extrovert

data = {
    "Q1": [2, 5, 1, 4, 3, 5, 1, 2],
    "Q2": [2, 4, 1, 5, 3, 5, 1, 2],
    "Q3": [1, 5, 2, 4, 3, 5, 2, 1],
    "Q4": [2, 5, 1, 4, 2, 5, 1, 2],
    "Q5": [2, 4, 1, 5, 3, 5, 1, 2],
    "target": [0, 1, 0, 1, 0, 1, 0, 0]
}

df = pd.DataFrame(data)

X = df.drop("target", axis=1)
y = df["target"]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42)


model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# Prediction for a new user
new_user = [[4, 5, 4, 5, 4]]  
new_user_scaled = scaler.transform(new_user)

print("Predicted personality (0=Introvert, 1=Extrovert):", model.predict(new_user_scaled))
