import io
import base64
import logging
import numpy as np
import cv2
from typing import List, Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Response
from pydantic import BaseModel

from app.services.model import model

logger = logging.getLogger(__name__)
router = APIRouter()


class PredictResponse(BaseModel):
    mask_base64: str
    iou_score: float
    mask_shape: List[int]


@router.post("/predict", response_model=PredictResponse)
async def predict(
    image: UploadFile = File(..., description="Image file (JPEG/PNG)"),
    x: str = Form("512", description="Comma-separated x coordinates"),
    y: str = Form("512", description="Comma-separated y coordinates"),
    labels: str = Form("1", description="Comma-separated labels (1=foreground, 0=background)")
):
    """
    Segment image with point prompts.

    Example curl:
    ```
    curl -X POST http://localhost:8000/predict \
      -F "image=@photo.jpg" \
      -F "x=100,200" \
      -F "y=150,250" \
      -F "labels=1,1"
    ```
    """
    if not model.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        contents = await image.read()
        img_array = np.frombuffer(contents, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Parse points
        x_coords = [float(v.strip()) for v in x.split(",")]
        y_coords = [float(v.strip()) for v in y.split(",")]
        point_labels = [int(v.strip()) for v in labels.split(",")]

        if len(x_coords) != len(y_coords) or len(x_coords) != len(point_labels):
            raise HTTPException(status_code=400, detail="x, y, labels must have same length")

        point_coords = np.array([[px, py] for px, py in zip(x_coords, y_coords)], dtype=np.float32)
        point_labels_arr = np.array(point_labels, dtype=np.float32)

        mask, iou = model.predict(img, point_coords, point_labels_arr)

        _, mask_encoded = cv2.imencode('.png', mask)
        mask_b64 = base64.b64encode(mask_encoded.tobytes()).decode('utf-8')

        return PredictResponse(
            mask_base64=mask_b64,
            iou_score=iou,
            mask_shape=list(mask.shape)
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/mask")
async def predict_mask_file(
    image: UploadFile = File(..., description="Image file (JPEG/PNG)"),
    x: str = Form("512", description="Comma-separated x coordinates"),
    y: str = Form("512", description="Comma-separated y coordinates"),
    labels: str = Form("1", description="Comma-separated labels (1=foreground, 0=background)")
):
    """
    Get mask as downloadable PNG file.

    Example curl:
    ```
    curl -X POST http://localhost:8000/predict/mask \
      -F "image=@photo.jpg" \
      -F "x=100" -F "y=150" \
      -o mask.png
    ```
    """
    if not model.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        contents = await image.read()
        img_array = np.frombuffer(contents, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        x_coords = [float(v.strip()) for v in x.split(",")]
        y_coords = [float(v.strip()) for v in y.split(",")]
        point_labels = [int(v.strip()) for v in labels.split(",")]

        point_coords = np.array([[px, py] for px, py in zip(x_coords, y_coords)], dtype=np.float32)
        point_labels_arr = np.array(point_labels, dtype=np.float32)

        mask, _ = model.predict(img, point_coords, point_labels_arr)

        _, mask_encoded = cv2.imencode('.png', mask)

        return Response(
            content=mask_encoded.tobytes(),
            media_type="image/png",
            headers={"Content-Disposition": "attachment; filename=mask.png"}
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))
