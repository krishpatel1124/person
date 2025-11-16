import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# dataset
data = {
    "income": [30000, 60000, 25000, 80000, 45000, 90000, 30000, 75000],
    "loan_amount": [100000, 150000, 80000, 200000, 120000, 250000, 90000, 180000],
    "credit_history": [1, 1, 0, 1, 1, 1, 0, 1],
    "dependents": [0, 1, 2, 0, 1, 3, 2, 1],
    "approved": [1, 1, 0, 1, 1, 1, 0, 1]
}

df = pd.DataFrame(data)


X = df[['income', 'loan_amount', 'credit_history', 'dependents']]
y = df['approved']


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42)


model = LogisticRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# New loan application
new_applicant = [[50000, 120000, 1, 1]]
new_scaled = scaler.transform(new_applicant)
print("Loan Approval Prediction (1=Approved, 0=Rejected):", model.predict(new_scaled))
