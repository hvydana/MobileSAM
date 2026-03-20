"""
MobileSAM FastAPI Endpoint
Serves MobileSAM ONNX model for image segmentation
"""

import io
import os
import base64
import numpy as np
import cv2
from typing import List, Optional, Tuple
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import onnxruntime as ort

# Initialize FastAPI app
app = FastAPI(
    title="MobileSAM API",
    description="Image segmentation using MobileSAM with ROCm/MIGraphX acceleration",
    version="1.0.0"
)

# Global model components
encoder_session = None
decoder_session = None
IMG_SIZE = 1024


class PointPrompt(BaseModel):
    """Point prompt for segmentation"""
    x: float
    y: float
    label: int = 1  # 1 for foreground, 0 for background


class SegmentationRequest(BaseModel):
    """Request body for segmentation"""
    image_base64: str
    points: List[PointPrompt]
    return_mask_base64: bool = True


class SegmentationResponse(BaseModel):
    """Response for segmentation"""
    mask_base64: Optional[str] = None
    iou_prediction: float
    mask_shape: Tuple[int, int]


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    execution_provider: str


def get_execution_provider():
    """Get best available execution provider"""
    available = ort.get_available_providers()

    if "MIGraphXExecutionProvider" in available:
        return [("MIGraphXExecutionProvider", {})]
    elif "ROCMExecutionProvider" in available:
        return ["ROCMExecutionProvider"]
    elif "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider"]
    else:
        return ["CPUExecutionProvider"]


def load_models():
    """Load encoder and decoder ONNX models"""
    global encoder_session, decoder_session

    model_dir = os.environ.get("MODEL_DIR", "/app/models")
    encoder_path = os.path.join(model_dir, "mobile_sam_encoder.onnx")
    decoder_path = os.path.join(model_dir, "mobile_sam_onnx_fp32.onnx")

    providers = get_execution_provider()

    # Load encoder if exists (for full pipeline)
    if os.path.exists(encoder_path):
        encoder_session = ort.InferenceSession(encoder_path, providers=providers)

    # Load decoder (main model)
    if os.path.exists(decoder_path):
        decoder_session = ort.InferenceSession(decoder_path, providers=providers)
    else:
        raise FileNotFoundError(f"Decoder model not found at {decoder_path}")


def preprocess_image(image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Preprocess image for MobileSAM encoder"""
    original_size = image.shape[:2]

    # Resize to IMG_SIZE maintaining aspect ratio
    scale = IMG_SIZE / max(original_size)
    new_h, new_w = int(original_size[0] * scale), int(original_size[1] * scale)

    image_resized = cv2.resize(image, (new_w, new_h))

    # Pad to IMG_SIZE x IMG_SIZE
    padded = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    padded[:new_h, :new_w] = image_resized

    # Normalize and transpose to NCHW
    image_normalized = padded.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_normalized = (image_normalized - mean) / std
    image_normalized = image_normalized.transpose(2, 0, 1)[np.newaxis, ...]

    return image_normalized.astype(np.float32), original_size


def transform_coords(coords: np.ndarray, original_size: Tuple[int, int]) -> np.ndarray:
    """Transform point coordinates to model input space"""
    scale = IMG_SIZE / max(original_size)
    return coords * scale


@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    try:
        load_models()
        print("Models loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load models on startup: {e}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    providers = get_execution_provider()
    provider_name = providers[0] if isinstance(providers[0], str) else providers[0][0]

    return HealthResponse(
        status="healthy" if decoder_session else "unhealthy",
        model_loaded=decoder_session is not None,
        execution_provider=provider_name
    )


@app.post("/segment", response_model=SegmentationResponse)
async def segment_image(request: SegmentationRequest):
    """
    Segment image using point prompts

    - **image_base64**: Base64 encoded image (JPEG/PNG)
    - **points**: List of point prompts with x, y coordinates and label
    - **return_mask_base64**: Whether to return mask as base64 encoded image
    """
    if decoder_session is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Decode image
        image_bytes = base64.b64decode(request.image_base64)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image data")

        original_size = image.shape[:2]

        # Prepare point coordinates
        point_coords = np.array([[p.x, p.y] for p in request.points], dtype=np.float32)
        point_labels = np.array([p.label for p in request.points], dtype=np.float32)

        # Transform coordinates
        point_coords_transformed = transform_coords(point_coords, original_size)

        # Prepare inputs for decoder
        # Note: In production, you'd run the encoder first to get embeddings
        # For this demo, we use pre-computed or dummy embeddings

        # Get image embedding (simplified - in production use encoder)
        embed_dim = 256
        embed_size = (64, 64)

        if encoder_session:
            # Use actual encoder
            image_input, _ = preprocess_image(image)
            image_embedding = encoder_session.run(None, {"image": image_input})[0]
        else:
            # Placeholder - in production, always use encoder
            image_embedding = np.zeros((1, embed_dim, *embed_size), dtype=np.float32)

        # Prepare decoder inputs
        onnx_coord = point_coords_transformed[np.newaxis, :, :]
        onnx_label = point_labels[np.newaxis, :]
        onnx_mask_input = np.zeros((1, 1, 256, 256), dtype=np.float32)
        onnx_has_mask_input = np.zeros(1, dtype=np.float32)

        decoder_inputs = {
            "image_embeddings": image_embedding,
            "point_coords": onnx_coord.astype(np.float32),
            "point_labels": onnx_label.astype(np.float32),
            "mask_input": onnx_mask_input,
            "has_mask_input": onnx_has_mask_input,
            "orig_im_size": np.array(original_size, dtype=np.float32)
        }

        # Run decoder
        masks, iou_predictions, _ = decoder_session.run(None, decoder_inputs)

        # Post-process mask
        mask = masks[0, 0] > 0.0  # threshold
        mask_uint8 = (mask * 255).astype(np.uint8)

        # Encode mask to base64 if requested
        mask_base64 = None
        if request.return_mask_base64:
            _, mask_encoded = cv2.imencode('.png', mask_uint8)
            mask_base64 = base64.b64encode(mask_encoded.tobytes()).decode('utf-8')

        return SegmentationResponse(
            mask_base64=mask_base64,
            iou_prediction=float(iou_predictions[0, 0]),
            mask_shape=mask.shape
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/segment/file")
async def segment_image_file(
    file: UploadFile = File(...),
    points_x: str = "512",
    points_y: str = "512",
    labels: str = "1"
):
    """
    Segment uploaded image file

    - **file**: Image file (JPEG/PNG)
    - **points_x**: Comma-separated x coordinates
    - **points_y**: Comma-separated y coordinates
    - **labels**: Comma-separated labels (1=foreground, 0=background)
    """
    if decoder_session is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Read image
        contents = await file.read()
        image_array = np.frombuffer(contents, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        # Parse points
        x_coords = [float(x) for x in points_x.split(",")]
        y_coords = [float(y) for y in points_y.split(",")]
        point_labels = [int(l) for l in labels.split(",")]

        points = [
            PointPrompt(x=x, y=y, label=l)
            for x, y, l in zip(x_coords, y_coords, point_labels)
        ]

        # Encode image to base64
        _, image_encoded = cv2.imencode('.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        image_base64 = base64.b64encode(image_encoded.tobytes()).decode('utf-8')

        # Create request and call segment
        request = SegmentationRequest(
            image_base64=image_base64,
            points=points,
            return_mask_base64=True
        )

        return await segment_image(request)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    """Root endpoint with API info"""
    return {
        "name": "MobileSAM API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "Health check",
            "/segment": "Segment image with point prompts (POST, JSON)",
            "/segment/file": "Segment uploaded image file (POST, multipart)",
            "/docs": "OpenAPI documentation"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
