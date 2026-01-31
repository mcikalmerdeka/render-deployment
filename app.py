"""
Combined FastAPI + Gradio App for Iris Classification
Runs both backend and frontend in a single application
Model is saved using joblib for faster startup
"""

import os
import gradio as gr
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from threading import Thread
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Initialize FastAPI app
app = FastAPI(
    title="Iris Classifier API",
    description="A simple ML classification API using the Iris dataset",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model file paths
MODEL_PATH = "iris_model.joblib"
METADATA_PATH = "model_metadata.joblib"

# Global variables
model = None
iris_data = None
model_accuracy = None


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
    
    # Train Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Calculate accuracy
    y_pred = rf_model.predict(X_test)
    model_accuracy = accuracy_score(y_test, y_pred)
    
    # Save the model
    joblib.dump(rf_model, MODEL_PATH)
    print(f"💾 Model saved to {MODEL_PATH}")
    
    # Save metadata
    metadata = {
        "accuracy": model_accuracy,
        "target_names": list(iris_data.target_names),
        "feature_names": list(iris_data.feature_names)
    }
    joblib.dump(metadata, METADATA_PATH)
    print(f"💾 Model metadata saved to {METADATA_PATH}")
    
    print(f"✅ Model trained! Accuracy: {model_accuracy:.2%}")
    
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
    
    print(f"✅ Model loaded! Accuracy: {model_accuracy:.2%}")
    
    return loaded_model


def initialize_model():
    """Initialize model - load if exists, otherwise train and save"""
    global model
    
    if os.path.exists(MODEL_PATH) and os.path.exists(METADATA_PATH):
        try:
            model = load_saved_model()
        except Exception as e:
            print(f"⚠️ Failed to load saved model: {e}")
            model = train_and_save_model()
    else:
        print("📭 No saved model found. Training new model...")
        model = train_and_save_model()


def predict_iris(sepal_length, sepal_width, petal_length, petal_width):
    """Make prediction using the trained model"""
    global model, iris_data
    
    if model is None:
        return "❌ Model not loaded!"
    
    try:
        input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
        class_name = iris_data.target_names[prediction]
        confidence = float(probabilities[prediction])
        
        # Format output
        prob_text = "\n### Class Probabilities:\n"
        for name, prob in zip(iris_data.target_names, probabilities):
            bar_length = int(prob * 30)
            bar = "█" * bar_length + "░" * (30 - bar_length)
            prob_text += f"\n**{name}**: {prob:.2%}\n`{bar}`"
        
        return f"""
## 🌸 Prediction Result

**Predicted Class:** {class_name}

**Confidence:** {confidence:.2%}

{prob_text}
        """
    except Exception as e:
        return f"❌ Error: {str(e)}"


def create_gradio_interface():
    """Create Gradio interface"""
    
    with gr.Blocks(title="Iris Flower Classifier") as demo:
        
        gr.Markdown(f"""
        # 🌸 Iris Flower Classification Demo
        
        **Model Accuracy:** {model_accuracy:.2%}
        
        This demo uses a **Random Forest classifier** to predict iris species.
        """)
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📏 Enter Measurements")
                
                sepal_length = gr.Slider(4.0, 8.0, value=5.1, step=0.1, label="Sepal Length (cm)")
                sepal_width = gr.Slider(2.0, 4.5, value=3.5, step=0.1, label="Sepal Width (cm)")
                petal_length = gr.Slider(1.0, 7.0, value=1.4, step=0.1, label="Petal Length (cm)")
                petal_width = gr.Slider(0.1, 2.5, value=0.2, step=0.1, label="Petal Width (cm)")
                
                predict_btn = gr.Button("🔮 Classify Flower", variant="primary")
                
                gr.Markdown("### 📝 Quick Examples")
                with gr.Row():
                    ex1 = gr.Button("Setosa", size="sm")
                    ex2 = gr.Button("Versicolor", size="sm")
                    ex3 = gr.Button("Virginica", size="sm")
            
            with gr.Column():
                gr.Markdown("### 🎯 Prediction Result")
                output = gr.Markdown("Click 'Classify Flower' to get a prediction!")
        
        predict_btn.click(
            fn=predict_iris,
            inputs=[sepal_length, sepal_width, petal_length, petal_width],
            outputs=output
        )
        
        # Example buttons
        ex1.click(fn=lambda: (5.1, 3.5, 1.4, 0.2), outputs=[sepal_length, sepal_width, petal_length, petal_width])
        ex2.click(fn=lambda: (5.9, 3.0, 4.2, 1.5), outputs=[sepal_length, sepal_width, petal_length, petal_width])
        ex3.click(fn=lambda: (6.5, 3.0, 5.2, 2.0), outputs=[sepal_length, sepal_width, petal_length, petal_width])
    
    return demo


def run_gradio():
    """Run Gradio in a separate thread"""
    demo = create_gradio_interface()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


@app.on_event("startup")
def startup_event():
    """Initialize on startup"""
    initialize_model()
    
    # Start Gradio in background thread
    gradio_thread = Thread(target=run_gradio, daemon=True)
    gradio_thread.start()
    print("🚀 Gradio interface starting on http://localhost:7860")


@app.get("/")
def root():
    return {
        "message": "Iris Classification API",
        "gradio_ui": "http://localhost:7860",
        "model_saved": os.path.exists(MODEL_PATH),
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {"status": "healthy", "accuracy": model_accuracy}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
