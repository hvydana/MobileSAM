from fastapi import APIRouter
from pydantic import BaseModel

from app.services.model import model

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    execution_provider: str


class ReadyResponse(BaseModel):
    ready: bool


@router.get("/health", response_model=HealthResponse)
async def health():
    """Health check - always returns if service is running."""
    return HealthResponse(
        status="healthy",
        model_loaded=model.is_loaded,
        execution_provider=model.provider_name
    )


@router.get("/ready", response_model=ReadyResponse)
async def ready():
    """Readiness check - returns 200 only if model is loaded."""
    return ReadyResponse(ready=model.is_loaded)
