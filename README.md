# Loan Default Prediction API

A machine learning API that predicts loan default probability using LightGBM. Built with FastAPI and containerized with Docker.

## Features

- Predicts loan default probability (0-1)
- Returns binary classification (default/no default)
- Fast response time (< 0.2 seconds)
- Interactive API documentation (Swagger UI)
- Containerized with Docker for easy deployment

## Tech Stack

- **Framework**: FastAPI
- **Model**: LightGBM
- **Language**: Python 3.10
- **Container**: Docker
- **CI/CD**: GitHub Actions

## Model Performance

| Metric | Score |
|--------|-------|
| ROC-AUC | 0.7716 |
| Accuracy | 75% |
| Precision (Default) | 19% |
| Recall (Default) | 64% |

**Best Threshold:** 0.52

## Quick Start

### Using Docker (Recommended)

```bash
# Pull the image
docker pull amiitkr/loan-default-api:latest

# Run the container
docker run -p 8000:8000 amiitkr/loan-default-api:latest

# Local Development

# Clone the repository
git clone https://github.com/AmitKr-06/04-loan-default-classification.git
cd 04-loan-default-classification

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Run the API
uvicorn api.main:app --reload

# API Endpoints
POST /predict
Predict loan default probability

Request Body Example: {
    "AMT_INCOME_TOTAL": 5000,
    "AMT_CREDIT": 200000,
    "AMT_ANNUITY": 50000,
    "EXT_SOURCE_1": 0.1,
    "EXT_SOURCE_2": 0.1,
    "EXT_SOURCE_3": 0.1,
    "AGE_YEARS": 45,
    "DAYS_BIRTH": -16425,
    "DAYS_EMPLOYED": -1000,
    "DAYS_REGISTRATION": -5000,
    "DAYS_ID_PUBLISH": -3000,
    "DAYS_LAST_PHONE_CHANGE": -1000,
    "CNT_CHILDREN": 3,
    "CNT_FAM_MEMBERS": 5,
    "REGION_POPULATION_RELATIVE": 0.5,
    "HOUR_APPR_PROCESS_START": 10,
    "DAYS_EMPLOYED_ANOMALY": 0,
    "CODE_GENDER": "F",
    "NAME_CONTRACT_TYPE": "Cash loans",
    "FLAG_OWN_CAR": "N",
    "FLAG_OWN_REALTY": "Y",
    "NAME_TYPE_SUITE": "Unaccompanied",
    "NAME_INCOME_TYPE": "Pensioner",
    "NAME_EDUCATION_TYPE": "Secondary",
    "NAME_FAMILY_STATUS": "Single",
    "NAME_HOUSING_TYPE": "Rented",
    "OCCUPATION_TYPE": "Laborers",
    "WEEKDAY_APPR_PROCESS_START": "MONDAY",
    "ORGANIZATION_TYPE": "Other" }

Response: {
    "default_probability": 0.733,
    "threshold_used": 0.52,
    "is_default": 1,
    "processing_time": 0.1044 }


GET /health
Health check endpoint

Response: {
    "status": "healthy",
    "model_loaded": true }


GET /docs
Interactive Swagger UI documentation

🐳 Docker Deployment
Build Locally
# Docker Command
docker build -t amiitkr/loan-default-api:latest -f docker/Dockerfile .


# Run Container
docker run -p 8000:8000 amiitkr/loan-default-api:latest

# Docker Compose
cd docker
docker-compose up

# Project Structure
04-loan-default-classification/
├── api/
│   ├── main.py          # FastAPI application
│   └── schemas.py       # Pydantic models
├── src/
│   └── pipeline/        # ML pipeline
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yaml
├── artifacts/           # Trained model
├── .github/workflows/   # CI/CD pipeline
├── requirements.txt
└── README.md

# Run Tests
pytest tests/ -v

# Acknowledgements
Dataset: Home Credit Default Risk
Framework: FastAPI
Model: LightGBM