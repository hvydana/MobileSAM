"""
MobileSAM Evaluation Service
Provides endpoints for batch evaluation and mIoU calculation
"""

import os
import json
import numpy as np
import cv2
from typing import List, Dict
from fastapi import APIRouter
from pydantic import BaseModel
import onnxruntime as ort
from pycocotools import mask as mask_utils

router = APIRouter(prefix="/evaluate", tags=["evaluation"])

# Global session
ort_session = None
predictor = None


class EvaluationResult(BaseModel):
    """Result for a single image evaluation"""
    image_name: str
    num_masks: int
    mean_iou: float
    per_mask_iou: List[float]


class BatchEvaluationResponse(BaseModel):
    """Response for batch evaluation"""
    overall_miou: float
    image_results: List[EvaluationResult]
    total_images: int
    total_masks: int


def load_evaluation_model():
    """Load model for evaluation"""
    global ort_session

    model_path = os.environ.get("ONNX_MODEL_PATH", "/app/models/mobile_sam_onnx_fp32.onnx")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    providers = ["CPUExecutionProvider"]
    available = ort.get_available_providers()

    if "MIGraphXExecutionProvider" in available:
        providers = [("MIGraphXExecutionProvider", {})]
    elif "ROCMExecutionProvider" in available:
        providers = ["ROCMExecutionProvider"]

    ort_session = ort.InferenceSession(model_path, providers=providers)
    return ort_session


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute IoU between two binary masks"""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


@router.post("/batch", response_model=BatchEvaluationResponse)
async def evaluate_batch(dataset_dir: str = "/app/dataset/sa1b_1-10"):
    """
    Evaluate model on SA-1B dataset subset

    Returns mIoU scores matching the benchmark report (~0.57 for dynamic model)
    """
    global ort_session

    if ort_session is None:
        ort_session = load_evaluation_model()

    # Import here to avoid circular imports
    import sys
    sys.path.insert(0, "/app/MobileSAM")

    from mobile_sam import sam_model_registry, SamPredictor

    # Load MobileSAM for image encoding
    checkpoint = os.environ.get("SAM_CHECKPOINT", "/app/MobileSAM/weights/mobile_sam.pt")
    sam = sam_model_registry["vit_t"](checkpoint=checkpoint)
    sam.eval()
    predictor_local = SamPredictor(sam)

    # Find all JSON files
    json_files = sorted([
        os.path.join(dataset_dir, f)
        for f in os.listdir(dataset_dir)
        if f.endswith(".json")
    ])

    all_results = []
    total_masks = 0

    for json_path in json_files:
        with open(json_path, 'r') as f:
            data = json.load(f)

        image_name = data["image"]["file_name"]
        img_path = os.path.join(dataset_dir, image_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        # Set image for predictor
        predictor_local.set_image(img)
        image_embedding = predictor_local.get_image_embedding().cpu().numpy()

        mask_ious = []

        for annotation in data['annotations']:
            point_coord = np.array(annotation['point_coords'])
            point_label = np.array([1])

            # Transform coordinates
            onnx_coord = np.concatenate([point_coord], axis=0)[None, :, :]
            onnx_label = np.concatenate([point_label], axis=0)[None, :].astype(np.float32)
            onnx_coord = predictor_local.transform.apply_coords(
                onnx_coord, img.shape[:2]
            ).astype(np.float32)

            # Prepare inputs
            onnx_mask_input = np.zeros((1, 1, 256, 256), dtype=np.float32)
            onnx_has_mask_input = np.zeros(1, dtype=np.float32)

            ort_inputs = {
                "image_embeddings": image_embedding,
                "point_coords": onnx_coord,
                "point_labels": onnx_label,
                "mask_input": onnx_mask_input,
                "has_mask_input": onnx_has_mask_input,
                "orig_im_size": np.array(img.shape[:2], dtype=np.float32)
            }

            # Run inference
            masks, _, _ = ort_session.run(None, ort_inputs)
            pred_mask = (masks[0, 0] > 0.0).astype(np.uint8)

            # Decode ground truth mask
            gt_mask = mask_utils.decode(annotation['segmentation'])

            # Resize if needed
            if pred_mask.shape != gt_mask.shape:
                pred_mask = cv2.resize(
                    pred_mask,
                    (gt_mask.shape[1], gt_mask.shape[0]),
                    interpolation=cv2.INTER_NEAREST
                )

            # Compute IoU
            iou = compute_iou(gt_mask, pred_mask)
            mask_ious.append(iou)

        total_masks += len(mask_ious)

        all_results.append(EvaluationResult(
            image_name=image_name,
            num_masks=len(mask_ious),
            mean_iou=float(np.mean(mask_ious)) if mask_ious else 0.0,
            per_mask_iou=mask_ious
        ))

    # Compute overall mIoU
    overall_miou = np.mean([r.mean_iou for r in all_results]) if all_results else 0.0

    return BatchEvaluationResponse(
        overall_miou=float(overall_miou),
        image_results=all_results,
        total_images=len(all_results),
        total_masks=total_masks
    )


@router.get("/expected")
async def get_expected_metrics():
    """Get expected metrics from benchmark report"""
    return {
        "dynamic_model": {
            "expected_miou": 0.57,
            "tolerance": 0.02
        },
        "static_model": {
            "expected_miou": 0.41,
            "tolerance": 0.02
        },
        "note": "Static model has lower mIoU due to hardcoded orig_im_size"
    }
