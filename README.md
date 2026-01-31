# 🌸 Iris Classification Demo

A simple ML classification application using **FastAPI** as the backend and **Gradio** as the frontend, demonstrating the classic Iris flower dataset classification problem.

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- uv (recommended) or pip

### Installation

1. **Install dependencies:**

```bash
# Using uv (recommended)
uv pip install -e ".[dev]"

# Or using pip
pip install -e ".[dev]"
```

### Running the Application

You have three options to run the application:

#### Option 1: Separate Backend and Frontend (Recommended for Development)

**Terminal 1 - Start the FastAPI backend:**
```bash
python backend.py
```
The API will be available at: http://localhost:8000

**Terminal 2 - Start the Gradio frontend:**
```bash
python frontend.py
```
The UI will be available at: http://localhost:7860

#### Option 2: Run Everything Together (Easiest)

```bash
python app.py
```

This starts both services:
- API: http://localhost:8000
- UI: http://localhost:7860

#### Option 3: Using uvicorn directly

```bash
# Backend only
uvicorn backend:app --reload

# Combined app
uvicorn app:app --reload
```

## 📁 Project Structure

```
.
├── backend.py           # FastAPI backend only
├── frontend.py          # Gradio frontend only (standalone)
├── app.py               # Combined backend + frontend
├── pyproject.toml       # Project dependencies
├── Dockerfile          # Docker configuration
├── .dockerignore       # Docker ignore file
└── README.md           # This file
```

## 🎯 Features

- **FastAPI Backend**:
  - RESTful API for predictions
  - Health check endpoint
  - Model information endpoint
  - Automatic model training on startup
  - CORS enabled for frontend access

- **Gradio Frontend**:
  - Interactive sliders for measurements
  - Real-time predictions
  - Confidence scores with probability bars
  - Quick example buttons for each species
  - Beautiful, responsive UI

- **Machine Learning**:
  - Random Forest classifier (100 estimators)
  - Trained on classic Iris dataset
  - 3 classes: Setosa, Versicolor, Virginica
  - 4 features: Sepal/Petal length & width

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root with API info |
| `/health` | GET | Health check |
| `/model-info` | GET | Model details |
| `/predict` | POST | Make prediction |

### Example API Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }'
```

### Example Response

```json
{
  "prediction": "setosa",
  "confidence": 0.98,
  "probabilities": {
    "setosa": 0.98,
    "versicolor": 0.01,
    "virginica": 0.01
  }
}
```

## 📊 About the Iris Dataset

The Iris flower dataset is a classic in machine learning:

- **150 samples** (50 per species)
- **3 species**: Setosa, Versicolor, Virginica
- **4 features**: 
  - Sepal length (cm)
  - Sepal width (cm)
  - Petal length (cm)
  - Petal width (cm)

### Species Characteristics

- **Iris Setosa**: Small petals, easily separable
- **Iris Versicolor**: Medium-sized flowers
- **Iris Virginica**: Largest flowers with longest petals

## 🛠️ Technologies Used

- **FastAPI**: Modern, fast web framework for building APIs
- **Gradio**: Simple web UI for ML models
- **scikit-learn**: Machine learning library
- **Uvicorn**: ASGI server
- **Pydantic**: Data validation

## 📝 Development

### Running Tests

```bash
pytest
```

### API Documentation

When the backend is running, visit:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## 🌐 Deployment

### Docker (Recommended)

Docker provides the most consistent and reliable deployment experience.

#### Build and Run Locally

```bash
# Build the Docker image
docker build -t iris-classifier .

# Run the container
docker run -p 8000:8000 iris-classifier
```

The application will be available at http://localhost:8000

#### Docker Features

- **Python 3.12-slim** base image (smaller size)
- **Non-root user** for security
- **Health checks** included
- **Multi-stage optimized** for faster builds
- **Automatic port detection** (uses Render's PORT env var)

### Render.com (Recommended for Production)

Render supports both Docker and native Python deployments. Docker is recommended for better control.

#### Option A: Deploy with Docker (Recommended)

1. Push your code to GitHub
2. Go to [Render Dashboard](https://dashboard.render.com)
3. Click "New" → "Web Service"
4. Connect your GitHub repository
5. Configure settings:
   - **Name**: `iris-classifier` (or your preferred name)
   - **Runtime**: `Docker`
   - **Plan**: `Free` (or paid for production)
   - Everything else: leave defaults

Render will automatically:
- Build from your Dockerfile
- Deploy the container
- Provide a public URL

#### Option B: Deploy with Native Python

1. Push code to GitHub
2. Create new Web Service on Render
3. Use the following settings:
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -e .`
   - **Start Command**: `python app.py`
   - **Plan**: `Free`

The app will be available at your Render URL (e.g., `https://iris-classifier.onrender.com`)

### Important Deployment Notes

- **Free tier**: Render free instances spin down after 15 minutes of inactivity. First request may take 30-60 seconds to wake up.
- **Gradio on Render**: The Gradio UI runs on port 7860 internally, but is proxied through your main app on port 8000.
- **API + UI**: Both the REST API and Gradio UI are accessible from the same URL
- **Model persistence**: The model is saved to disk after first training, making subsequent startups faster

## 📄 License

MIT License

## 🤝 Contributing

Feel free to open issues or submit pull requests!

## 📚 Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Gradio Documentation](https://www.gradio.app/docs)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris)
