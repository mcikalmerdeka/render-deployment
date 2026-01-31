"""
Iris Classification API using FastAPI
A simple ML demo app with FastAPI backend
Model is saved using joblib and loaded on startup
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import uvicorn

# Initialize FastAPI app
app = FastAPI(
    title="Iris Classifier API",
    description="A simple ML classification API using the Iris dataset",
    version="1.0.0"
)

# Add CORS middleware to allow Gradio frontend to access the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model file path
MODEL_PATH = "iris_model.joblib"
METADATA_PATH = "model_metadata.joblib"

# Global variables
model = None
iris_data = None
model_accuracy = None


# Pydantic models for request/response
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict


class ModelInfo(BaseModel):
    accuracy: float
    classes: List[str]
    feature_names: List[str]


def train_and_save_model():
    """Train the model and save it to disk"""
    global iris_data, model_accuracy
    
    print("🔄 Training new model...")
    
    # Load Iris dataset
    iris_data = load_iris()
    X, y = iris_data.data, iris_data.target
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train a Random Forest classifier
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Calculate accuracy
    y_pred = rf_model.predict(X_test)
    model_accuracy = accuracy_score(y_test, y_pred)
    
    # Save the model
    joblib.dump(rf_model, MODEL_PATH)
    print(f"💾 Model saved to {MODEL_PATH}")
    
    # Save metadata (accuracy, target names, feature names)
    metadata = {
        "accuracy": model_accuracy,
        "target_names": list(iris_data.target_names),
        "feature_names": list(iris_data.feature_names)
    }
    joblib.dump(metadata, METADATA_PATH)
    print(f"💾 Model metadata saved to {METADATA_PATH}")
    
    print(f"✅ Model trained successfully! Accuracy: {model_accuracy:.2%}")
    
    return rf_model


def load_saved_model():
    """Load the model from disk"""
    global model_accuracy, iris_data
    
    print(f"📂 Loading model from {MODEL_PATH}...")
    
    # Load the model
    loaded_model = joblib.load(MODEL_PATH)
    
    # Load metadata
    metadata = joblib.load(METADATA_PATH)
    model_accuracy = metadata["accuracy"]
    
    # Recreate iris_data structure
    iris_data = type('obj', (object,), {
        'target_names': np.array(metadata["target_names"]),
        'feature_names': np.array(metadata["feature_names"])
    })()
    
    print(f"✅ Model loaded successfully! Accuracy: {model_accuracy:.2%}")
    
    return loaded_model


@app.on_event("startup")
def initialize_model():
    """Initialize the model on startup - load if exists, otherwise train and save"""
    global model
    
    # Check if model files exist
    if os.path.exists(MODEL_PATH) and os.path.exists(METADATA_PATH):
        try:
            model = load_saved_model()
        except Exception as e:
            print(f"⚠️ Failed to load saved model: {e}")
            print("🔄 Training new model...")
            model = train_and_save_model()
    else:
        print("📭 No saved model found. Training new model...")
        model = train_and_save_model()


@app.get("/")
def root():
    """Root endpoint"""
    return {
        "message": "Iris Classification API",
        "docs": "/docs",
        "model_saved": os.path.exists(MODEL_PATH),
        "endpoints": [
            "/health",
            "/predict",
            "/model-info",
            "/retrain"
        ]
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_saved": os.path.exists(MODEL_PATH),
        "accuracy": model_accuracy
    }


@app.get("/model-info", response_model=ModelInfo)
def get_model_info():
    """Get model information"""
    if model is None or iris_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return ModelInfo(
        accuracy=model_accuracy,
        classes=list(iris_data.target_names),
        feature_names=list(iris_data.feature_names)
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures):
    """Make a prediction based on iris features"""
    if model is None or iris_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Prepare input data
        input_data = np.array([
            [
                features.sepal_length,
                features.sepal_width,
                features.petal_length,
                features.petal_width
            ]
        ])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
        # Get class name and confidence
        class_name = iris_data.target_names[prediction]
        confidence = float(probabilities[prediction])
        
        # Create probability dictionary
        prob_dict = {
            name: float(prob)
            for name, prob in zip(iris_data.target_names, probabilities)
        }
        
        return PredictionResponse(
            prediction=class_name,
            confidence=confidence,
            probabilities=prob_dict
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/retrain")
def retrain_model():
    """Force retrain the model (useful for updates)"""
    global model
    
    try:
        model = train_and_save_model()
        return {
            "message": "Model retrained successfully",
            "accuracy": model_accuracy,
            "model_path": MODEL_PATH
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retraining error: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
