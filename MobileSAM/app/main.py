import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.config import settings
from app.services.model import model
from app.routes import health, predict

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting MobileSAM API...")
    try:
        model.load()
        logger.info(f"Model loaded with provider: {model.provider_name}")
    except Exception as e:
        logger.warning(f"Could not load model on startup: {e}")

    yield

    # Shutdown
    logger.info("Shutting down MobileSAM API...")


app = FastAPI(
    title="MobileSAM API",
    description="Image segmentation using MobileSAM with ROCm/MIGraphX acceleration",
    version="1.0.0",
    lifespan=lifespan
)

# Include routers
app.include_router(health.router, tags=["health"])
app.include_router(predict.router, tags=["predict"])


@app.get("/")
async def root():
    """API info and usage examples."""
    return {
        "name": "MobileSAM API",
        "version": "1.0.0",
        "usage": {
            "predict_json": {
                "endpoint": "POST /predict",
                "curl": 'curl -X POST http://localhost:8000/predict -F "image=@photo.jpg" -F "x=100,200" -F "y=150,250" -F "labels=1,1"'
            },
            "predict_mask": {
                "endpoint": "POST /predict/mask",
                "curl": 'curl -X POST http://localhost:8000/predict/mask -F "image=@photo.jpg" -F "x=100" -F "y=150" -o mask.png'
            },
            "health": "GET /health",
            "docs": "GET /docs"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.host, port=settings.port)
