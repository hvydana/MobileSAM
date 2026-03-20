"""
Standalone mIoU Validation Test
Validates that Docker container reproduces benchmark metrics
"""

import os
import sys
import json
import base64
import argparse
import numpy as np
import cv2
import requests
from pycocotools import mask as mask_utils


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute IoU between two binary masks"""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def validate_miou(
    api_url: str,
    dataset_path: str,
    expected_miou: float = 0.57,
    tolerance: float = 0.05,
    max_masks_per_image: int = 10
):
    """
    Validate mIoU against expected benchmark value

    Args:
        api_url: Base URL of the MobileSAM API
        dataset_path: Path to SA-1B dataset subset
        expected_miou: Expected mIoU from benchmark
        tolerance: Acceptable deviation from expected
        max_masks_per_image: Limit masks per image for speed

    Returns:
        tuple: (passed, computed_miou, details)
    """
    print(f"\nValidating mIoU against API: {api_url}")
    print(f"Dataset: {dataset_path}")
    print(f"Expected mIoU: {expected_miou} (+/- {tolerance})")
    print("-" * 50)

    # Find JSON files
    json_files = sorted([
        os.path.join(dataset_path, f)
        for f in os.listdir(dataset_path)
        if f.endswith(".json")
    ])

    if not json_files:
        return False, 0.0, "No JSON files found"

    results = {}
    total_masks = 0

    for json_path in json_files:
        with open(json_path, 'r') as f:
            data = json.load(f)

        image_name = data["image"]["file_name"]
        img_path = os.path.join(dataset_path, image_name)

        if not os.path.exists(img_path):
            print(f"  [SKIP] Image not found: {image_name}")
            continue

        print(f"  Processing: {image_name}", end="", flush=True)

        # Read and encode image
        img = cv2.imread(img_path)
        _, encoded = cv2.imencode('.png', img)
        img_base64 = base64.b64encode(encoded.tobytes()).decode('utf-8')

        mask_ious = []
        annotations = data['annotations'][:max_masks_per_image]

        for annotation in annotations:
            point_coord = annotation['point_coords'][0]

            payload = {
                "image_base64": img_base64,
                "points": [{"x": point_coord[0], "y": point_coord[1], "label": 1}],
                "return_mask_base64": True
            }

            try:
                response = requests.post(
                    f"{api_url}/segment",
                    json=payload,
                    timeout=60
                )

                if response.status_code != 200:
                    continue

                result = response.json()

                if result.get("mask_base64"):
                    # Decode predicted mask
                    mask_bytes = base64.b64decode(result["mask_base64"])
                    mask_array = np.frombuffer(mask_bytes, dtype=np.uint8)
                    pred_mask = cv2.imdecode(mask_array, cv2.IMREAD_GRAYSCALE)
                    pred_mask = (pred_mask > 127).astype(np.uint8)

                    # Decode ground truth
                    gt_mask = mask_utils.decode(annotation['segmentation'])

                    # Resize if needed
                    if pred_mask.shape != gt_mask.shape:
                        pred_mask = cv2.resize(
                            pred_mask,
                            (gt_mask.shape[1], gt_mask.shape[0]),
                            interpolation=cv2.INTER_NEAREST
                        )

                    iou = compute_iou(gt_mask, pred_mask)
                    mask_ious.append(iou)
                    total_masks += 1

            except Exception as e:
                print(f"\n    Error: {e}")
                continue

        if mask_ious:
            mean_iou = np.mean(mask_ious)
            results[image_name] = mean_iou
            print(f" -> mIoU: {mean_iou:.4f} ({len(mask_ious)} masks)")
        else:
            print(" -> No masks computed")

    # Compute overall mIoU
    if not results:
        return False, 0.0, "No IoU scores computed"

    overall_miou = np.mean(list(results.values()))

    print("-" * 50)
    print(f"\nResults Summary:")
    print(f"  Images processed: {len(results)}")
    print(f"  Total masks: {total_masks}")
    print(f"  Overall mIoU: {overall_miou:.4f}")
    print(f"  Expected mIoU: {expected_miou}")
    print(f"  Difference: {abs(overall_miou - expected_miou):.4f}")

    passed = abs(overall_miou - expected_miou) < tolerance

    if passed:
        print(f"\n[PASS] mIoU within tolerance!")
    else:
        print(f"\n[FAIL] mIoU outside tolerance ({tolerance})")

    return passed, overall_miou, results


def main():
    parser = argparse.ArgumentParser(description="Validate MobileSAM API mIoU")
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="API base URL"
    )
    parser.add_argument(
        "--dataset",
        default="/app/dataset/sa1b_1-10",
        help="Path to SA-1B dataset subset"
    )
    parser.add_argument(
        "--expected-miou",
        type=float,
        default=0.57,
        help="Expected mIoU value"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Acceptable deviation"
    )
    parser.add_argument(
        "--max-masks",
        type=int,
        default=10,
        help="Max masks per image"
    )

    args = parser.parse_args()

    # Check API health first
    try:
        health = requests.get(f"{args.api_url}/health", timeout=10)
        if health.status_code != 200:
            print(f"ERROR: API not healthy: {health.text}")
            sys.exit(1)
        print(f"API Health: {health.json()}")
    except Exception as e:
        print(f"ERROR: Cannot reach API: {e}")
        sys.exit(1)

    # Run validation
    passed, miou, details = validate_miou(
        api_url=args.api_url,
        dataset_path=args.dataset,
        expected_miou=args.expected_miou,
        tolerance=args.tolerance,
        max_masks_per_image=args.max_masks
    )

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
