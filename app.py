import pickle
import pandas as pd

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Student Performance Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.on_event("startup")
def load_model_on_startup():
    import os
   
    model_files = [
        ("Model/svm_model.pkl", "SVM"),
        ("Model/knn_model.pkl", "KNN")
    ]
    
    for pth, model_type in model_files:
        if os.path.exists(pth):
            try:
                with open(pth, "rb") as f:
                    model_data = pickle.load(f)
                app.state.model = model_data.get("model")
                app.state.scaler = model_data.get("scaler")
                app.state.features = model_data.get("features", [])
                app.state.label_encoders = model_data.get("label_encoders", {})
                app.state.model_accuracy = model_data.get("accuracy")
                app.state.classes = model_data.get("classes", [])
                app.state.algorithm = model_data.get("algorithm", model_type)
                print(f" {model_type} model loaded successfully")
                print(f"   Algorithm: {app.state.algorithm}")
                print(f"   Accuracy: {app.state.model_accuracy:.2%}")
                print(f"   Classes: {app.state.classes}")
                return
            except Exception as e:
                print(f"Failed to load {model_type} model: {e}")
                continue
    
    # No model found
    print(" No model file found")
    app.state.model = None
    app.state.scaler = None
    app.state.features = []
    app.state.label_encoders = {}
    app.state.model_accuracy = None
    app.state.classes = []
    app.state.algorithm = None

class StudentInput(BaseModel):
    age: int
    gender: str
    city_type: str
    study_hours_per_day: float
    deep_work_sessions: int
    assignment_completion_rate: float
    attendance_percentage: float
    social_media_hours: float
    doomscrolling_before_sleep: int
    notification_distractions: int
    ai_tool_usage_hours: float
    gaming_hours: float
    stress_level: int
    motivation_level: int
    focus_score: float
    procrastination_index: int
    mental_state: str
    sleep_hours: float
    caffeine_intake: int
    physical_activity_hours: float
    burnout_risk: int
    consistency_score: int
    learning_style: str
    career_goal: str



@app.get("/")
def home():
    return {"message": "Welcome to the Student Performance Prediction API!"}

@app.get("/model-info")
def model_info():
    accuracy = getattr(app.state, "model_accuracy", None)
    classes = getattr(app.state, "classes", [])
    features = getattr(app.state, "features", [])
    algorithm = getattr(app.state, "algorithm", "Unknown")
    
    return {
        "accuracy": round(accuracy * 100, 2) if accuracy else None,
        "classes": classes,
        "num_features": len(features),
        "algorithm": algorithm
    }

@app.post("/predict")
def predict_student_performance(input_data: StudentInput):
    model = getattr(app.state, "model", None)
    scaler = getattr(app.state, "scaler", None)
    features = getattr(app.state, "features", [])
    label_encoders = getattr(app.state, "label_encoders", {})

    if model is None or scaler is None or not features:
        return {"error": "Model not loaded"}, 503

  
    input_dict = {
        "age": input_data.age,
        "study_hours_per_day": input_data.study_hours_per_day,
        "deep_work_sessions": input_data.deep_work_sessions,
        "assignment_completion_rate": input_data.assignment_completion_rate,
        "attendance_percentage": input_data.attendance_percentage,
        "social_media_hours": input_data.social_media_hours,
        "doomscrolling_before_sleep": input_data.doomscrolling_before_sleep,
        "notification_distractions": input_data.notification_distractions,
        "ai_tool_usage_hours": input_data.ai_tool_usage_hours,
        "gaming_hours": input_data.gaming_hours,
        "stress_level": input_data.stress_level,
        "motivation_level": input_data.motivation_level,
        "focus_score": input_data.focus_score,
        "procrastination_index": input_data.procrastination_index,
        "sleep_hours": input_data.sleep_hours,
        "caffeine_intake": input_data.caffeine_intake,
        "physical_activity_hours": input_data.physical_activity_hours,
        "burnout_risk": input_data.burnout_risk,
        "consistency_score": input_data.consistency_score
    }
    
 
    categorical_mapping = {
        "gender": input_data.gender,
        "city_type": input_data.city_type,
        "mental_state": input_data.mental_state,
        "learning_style": input_data.learning_style,
        "career_goal": input_data.career_goal
    }
    
    for col, value in categorical_mapping.items():
        if col in label_encoders:
            try:
                encoded_value = label_encoders[col].transform([value])[0]
                input_dict[col + "_encoded"] = encoded_value
            except:
                # If value not seen during training, use most common class
                input_dict[col + "_encoded"] = 0
    
   
    input_df = pd.DataFrame([input_dict])
    input_df = input_df[features]
    
    # Scale and predict
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]
    class_labels = model.classes_

    probability_result = {
        class_labels[i]: round(probability[i] * 100, 2) for i in range(len(class_labels))
    }

    prediction_confidence = round(max(probability) * 100, 2)

    return {
        "predicted_performance": prediction,
        "prediction_confidence": prediction_confidence,
        "probabilities": probability_result
    }