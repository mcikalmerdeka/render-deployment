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
- **Automatic port detection** (uses the container platform's PORT env var)

### Railway.app (Recommended for Production)

Railway provides simple, fast deployments with automatic HTTPS and scaling. Docker is recommended for full control.

#### Deploy with Docker

1. Push your code to GitHub (including `.joblib` model files)
2. Go to [Railway Dashboard](https://railway.app/dashboard)
3. Click "New" → "Deploy from GitHub repo"
4. Select your repository
5. Railway automatically detects the Dockerfile and deploys

That's it! Railway will:
- Build from your Dockerfile
- Deploy the container
- Generate a public URL automatically

The app will be available at your Railway URL (e.g., `https://iris-classifier.up.railway.app`)

### Important Deployment Notes

- **Free tier**: Railway provides 500 execution hours per month on the free tier
- **Gradio on Railway**: The Gradio UI runs on port 7860 internally, but is proxied through your main app on port 8000
- **API + UI**: Both the REST API and Gradio UI are accessible from the same URL
- **Model persistence**: The model is saved to disk after first training, making subsequent startups faster
- **Environment variables**: Railway automatically sets the `PORT` environment variable

## 📄 License

MIT License

## 🤝 Contributing

Feel free to open issues or submit pull requests!

## 📚 Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Gradio Documentation](https://www.gradio.app/docs)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris)
