from fastapi import FastAPI, HTTPException
from api.schemas import ApplicantInput, DefaultPredictionOutput

from src.pipeline.predict_pipeline import PredictPipeline
from src.logger import logging
import time

app = FastAPI(
    title="Loan Default Prediction API",
    description="Predict probability of loan default using LightGBM",
    version="1.0.0"
)

pipeline = None

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global pipeline
    logging.info("Loading prediction pipeline...")
    pipeline = PredictPipeline()
    logging.info("Prediction pipeline loaded successfully!")


@app.get("/")
def read_root():
    return {"message": "Loan Default Prediction API is running",
            "docs": "/docs",
            "health": "/health"
            }

@app.get("/health")
def health_check():
    """Health check endpoint for Docker"""
    return {
        "status": "healthy",
        "model_loaded": pipeline is not None
    }


@app.post("/predict", response_model=DefaultPredictionOutput)
def predict_default(applicant: ApplicantInput):
    try:
        start_time = time.time()

        # Convert to dict
        input_data = applicant.dict()

        # Get prediction
        result = pipeline.predict(input_data)

        # Processing time
        result["processing_time"] = round(time.time() - start_time, 4)
        logging.info(f"Prediction successful: {result['is_default']} - {result['default_probability']:.2%}")

        return result

    except Exception as e:
        logging.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return {
        "error": exc.detail,
        "status_code": exc.status_code
    }