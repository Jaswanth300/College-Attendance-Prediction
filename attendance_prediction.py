# FIX for matplotlib (no GUI / no Tkinter issues)
import matplotlib
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
data = pd.read_csv("data/attendance.csv")

# Features and target
X = data[["Attendance_Percentage"]]
y = data["Status"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# Test with new data
test_attendance = [[72]]
prediction = model.predict(test_attendance)
print("Prediction for attendance 72%:", prediction[0])

# Visualization: Actual vs Predicted
plt.figure(figsize=(6, 4))
plt.scatter(range(len(y_test)), y_test, color='blue', label='Actual')
plt.scatter(range(len(y_pred)), y_pred, color='red', label='Predicted')
plt.title("Actual vs Predicted Attendance")
plt.xlabel("Test Samples")
plt.ylabel("Attendance Result")
plt.legend()
plt.savefig("attendance_prediction.png")
print("Visualization saved as attendance_prediction.png")

