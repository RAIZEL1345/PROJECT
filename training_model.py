import os
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

os.makedirs("Model", exist_ok=True)

csv_pth = "Data/student_performance_dataset.csv"
df = pd.read_csv(csv_pth)

print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.to_list())
print("\nFirst few rows:")
print(df.head())

# Select relevant features for prediction
featurecolumns = [
    "age", "study_hours_per_day", "deep_work_sessions", 
    "assignment_completion_rate", "attendance_percentage",
    "social_media_hours", "doomscrolling_before_sleep", 
    "notification_distractions", "ai_tool_usage_hours", "gaming_hours",
    "stress_level", "motivation_level", "focus_score", 
    "procrastination_index", "sleep_hours", "caffeine_intake",
    "physical_activity_hours", "burnout_risk", "consistency_score"
]

targetcolumn = "performance_category"

# Encode categorical features if needed
label_encoders = {}
categorical_features = ["gender", "city_type", "mental_state", "learning_style", "career_goal"]

for col in categorical_features:
    if col in df.columns:
        le = LabelEncoder()
        df[col + "_encoded"] = le.fit_transform(df[col])
        label_encoders[col] = le
        featurecolumns.append(col + "_encoded")

x = df[featurecolumns]
y = df[targetcolumn]

# Handle missing values
print(f"\nMissing values before handling:")
print(x.isnull().sum()[x.isnull().sum() > 0])

# Fill missing values with median for numeric columns
x = x.fillna(x.median())

print(f"\nMissing values after handling: {x.isnull().sum().sum()}")
print(f"Target classes: {y.unique()}")

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

print("\nTraining model with different K values...")
kval = range(1, 21)
accuracy_scores = []

for k in kval:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(x_train_scaled, y_train)
    y_pred = knn.predict(x_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    accuracy_scores.append(accuracy)
    if k % 5 == 0:
        print(f"K={k}: Accuracy = {accuracy:.2%}")

best_k = list(kval)[accuracy_scores.index(max(accuracy_scores))]
print(f"\nBest K value: {best_k}")
print(f"Best K accuracy: {max(accuracy_scores):.2%}")

final_model = KNeighborsClassifier(n_neighbors=best_k)
final_model.fit(x_train_scaled, y_train)

finalPredict = final_model.predict(x_test_scaled)
finalaccuracy = accuracy_score(y_test, finalPredict)
print(f"\nFinal Model Accuracy: {finalaccuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, finalPredict))

model_data = {
    "model": final_model,
    "scaler": scaler,
    "features": featurecolumns,
    "label_encoders": label_encoders,
    "accuracy": finalaccuracy,
    "classes": list(final_model.classes_)
}

with open("Model/knn_model.pkl", "wb") as f:
    pickle.dump(model_data, f)
    print("\nModel saved to Model/knn_model.pkl")
    print(f"Model can predict: {final_model.classes_}")