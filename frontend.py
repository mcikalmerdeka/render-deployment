"""
Gradio Frontend for Iris Classification
A simple web interface for the Iris classifier API
"""

import gradio as gr
import requests
import json

# API endpoint
API_URL = "http://localhost:8000"


def check_api_health():
    """Check if the API is running"""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return f"✅ API is healthy! Model accuracy: {data.get('accuracy', 'N/A'):.2%}"
        return "❌ API is not responding correctly"
    except requests.exceptions.ConnectionError:
        return "❌ Cannot connect to API. Is the backend running on port 8000?"
    except Exception as e:
        return f"❌ Error: {str(e)}"


def get_model_info():
    """Get model information from API"""
    try:
        response = requests.get(f"{API_URL}/model-info", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data
        return None
    except:
        return None


def classify_iris(sepal_length, sepal_width, petal_length, petal_width):
    """Send prediction request to API"""
    try:
        # Prepare the request
        payload = {
            "sepal_length": float(sepal_length),
            "sepal_width": float(sepal_width),
            "petal_length": float(petal_length),
            "petal_width": float(petal_width)
        }
        
        # Send request to API
        response = requests.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            
            # Format the output
            prediction = result["prediction"]
            confidence = result["confidence"]
            probabilities = result["probabilities"]
            
            # Create probability bar chart text
            prob_text = "\n### Class Probabilities:\n"
            for class_name, prob in probabilities.items():
                bar_length = int(prob * 30)
                bar = "█" * bar_length + "░" * (30 - bar_length)
                prob_text += f"\n**{class_name}**: {prob:.2%}\n`{bar}`"
            
            output = f"""
## 🌸 Prediction Result

**Predicted Class:** {prediction}

**Confidence:** {confidence:.2%}

{prob_text}
            """
            
            return output
        else:
            error_data = response.json()
            return f"❌ Error: {error_data.get('detail', 'Unknown error')}"
            
    except requests.exceptions.ConnectionError:
        return "❌ Cannot connect to API. Please make sure the backend is running on port 8000."
    except Exception as e:
        return f"❌ Error: {str(e)}"


def create_interface():
    """Create the Gradio interface"""
    
    # Check API health first
    health_status = check_api_health()
    
    # Try to get model info
    model_info = get_model_info()
    
    # Create the interface
    with gr.Blocks(title="Iris Flower Classifier", css="""
        .container { max-width: 800px; margin: auto; }
        .input-group { background: #f0f0f0; padding: 20px; border-radius: 10px; }
        .output-group { background: #e8f5e9; padding: 20px; border-radius: 10px; }
    """) as demo:
        
        gr.Markdown("""
        # 🌸 Iris Flower Classification Demo
        
        This demo uses a **Random Forest classifier** trained on the famous Iris dataset to predict 
        the species of an iris flower based on its measurements.
        
        ### Model Information:
        - **Algorithm:** Random Forest (100 estimators)
        - **Classes:** Setosa, Versicolor, Virginica
        - **Features:** Sepal & Petal measurements (length & width in cm)
        """)
        
        # API Status
        gr.Markdown(f"### API Status: {health_status}")
        
        if model_info:
            gr.Markdown(f"**Model Accuracy:** {model_info['accuracy']:.2%}")
        
        gr.Markdown("---")
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📏 Enter Measurements")
                
                sepal_length = gr.Slider(
                    minimum=4.0, maximum=8.0, value=5.1, step=0.1,
                    label="Sepal Length (cm)",
                    info="Range: 4.3 - 7.9 cm"
                )
                
                sepal_width = gr.Slider(
                    minimum=2.0, maximum=4.5, value=3.5, step=0.1,
                    label="Sepal Width (cm)",
                    info="Range: 2.0 - 4.4 cm"
                )
                
                petal_length = gr.Slider(
                    minimum=1.0, maximum=7.0, value=1.4, step=0.1,
                    label="Petal Length (cm)",
                    info="Range: 1.0 - 6.9 cm"
                )
                
                petal_width = gr.Slider(
                    minimum=0.1, maximum=2.5, value=0.2, step=0.1,
                    label="Petal Width (cm)",
                    info="Range: 0.1 - 2.5 cm"
                )
                
                predict_btn = gr.Button(
                    "🔮 Classify Flower",
                    variant="primary",
                    size="lg"
                )
                
                # Example buttons
                gr.Markdown("### 📝 Quick Examples")
                with gr.Row():
                    example_setosa = gr.Button("Setosa Example", size="sm")
                    example_versicolor = gr.Button("Versicolor Example", size="sm")
                    example_virginica = gr.Button("Virginica Example", size="sm")
            
            with gr.Column():
                gr.Markdown("### 🎯 Prediction Result")
                output = gr.Markdown(
                    label="Result",
                    value="Click 'Classify Flower' to get a prediction!"
                )
        
        # Bind the predict function
        predict_btn.click(
            fn=classify_iris,
            inputs=[sepal_length, sepal_width, petal_length, petal_width],
            outputs=output
        )
        
        # Example button handlers
        def set_example(values):
            return values
        
        # Setosa: 5.1, 3.5, 1.4, 0.2
        example_setosa.click(
            fn=lambda: (5.1, 3.5, 1.4, 0.2),
            outputs=[sepal_length, sepal_width, petal_length, petal_width]
        )
        
        # Versicolor: 5.9, 3.0, 4.2, 1.5
        example_versicolor.click(
            fn=lambda: (5.9, 3.0, 4.2, 1.5),
            outputs=[sepal_length, sepal_width, petal_length, petal_width]
        )
        
        # Virginica: 6.5, 3.0, 5.2, 2.0
        example_virginica.click(
            fn=lambda: (6.5, 3.0, 5.2, 2.0),
            outputs=[sepal_length, sepal_width, petal_length, petal_width]
        )
        
        gr.Markdown("""
        ---
        ### 📚 About the Iris Dataset
        
        The Iris flower dataset is a classic dataset in machine learning, containing 150 samples 
        of three species of iris flowers:
        
        - **Iris Setosa**: Distinctively small petals, easily separable
        - **Iris Versicolor**: Medium-sized flowers
        - **Iris Virginica**: Largest flowers with longest petals
        
        The model uses Random Forest algorithm to classify flowers based on their 
        sepal and petal measurements.
        """)
    
    return demo


if __name__ == "__main__":
    print("🚀 Starting Gradio interface...")
    print("Make sure the FastAPI backend is running on port 8000!")
    print("Run: python main.py (in another terminal)")
    print("")
    
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
