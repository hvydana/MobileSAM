import os
import logging
import numpy as np
import onnxruntime as ort
from typing import Tuple, Optional

from app.config import settings

logger = logging.getLogger(__name__)


class SAMModel:
    def __init__(self):
        self.encoder_session: Optional[ort.InferenceSession] = None
        self.decoder_session: Optional[ort.InferenceSession] = None
        self.providers = self._get_execution_provider()
        self._loaded = False

    def _get_execution_provider(self):
        available = ort.get_available_providers()
        logger.info(f"Available providers: {available}")

        if "MIGraphXExecutionProvider" in available:
            return [("MIGraphXExecutionProvider", {})]
        elif "ROCMExecutionProvider" in available:
            return ["ROCMExecutionProvider"]
        elif "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider"]
        return ["CPUExecutionProvider"]

    def load(self):
        if self._loaded:
            return

        encoder_path = os.path.join(settings.model_dir, settings.encoder_model)
        decoder_path = os.path.join(settings.model_dir, settings.decoder_model)

        # Try alternate decoder names
        if not os.path.exists(decoder_path):
            alt_decoder = os.path.join(settings.model_dir, "mobile_sam_onnx_fp32.onnx")
            if os.path.exists(alt_decoder):
                decoder_path = alt_decoder

        if os.path.exists(encoder_path):
            logger.info(f"Loading encoder from {encoder_path}")
            self.encoder_session = ort.InferenceSession(encoder_path, providers=self.providers)

        if os.path.exists(decoder_path):
            logger.info(f"Loading decoder from {decoder_path}")
            self.decoder_session = ort.InferenceSession(decoder_path, providers=self.providers)
            self._loaded = True
        else:
            raise FileNotFoundError(f"Decoder model not found at {decoder_path}")

        # Warm-up
        self._warmup()

    def _warmup(self):
        if not self.decoder_session:
            return
        logger.info("Warming up model...")
        dummy_embedding = np.zeros((1, 256, 64, 64), dtype=np.float32)
        dummy_coords = np.array([[[512, 512]]], dtype=np.float32)
        dummy_labels = np.array([[1]], dtype=np.float32)
        dummy_mask = np.zeros((1, 1, 256, 256), dtype=np.float32)
        dummy_has_mask = np.zeros(1, dtype=np.float32)
        dummy_size = np.array([1024, 1024], dtype=np.float32)

        try:
            self.decoder_session.run(None, {
                "image_embeddings": dummy_embedding,
                "point_coords": dummy_coords,
                "point_labels": dummy_labels,
                "mask_input": dummy_mask,
                "has_mask_input": dummy_has_mask,
                "orig_im_size": dummy_size
            })
            logger.info("Warm-up complete")
        except Exception as e:
            logger.warning(f"Warm-up failed (non-critical): {e}")

    def preprocess_image(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        original_size = image.shape[:2]
        scale = settings.img_size / max(original_size)
        new_h, new_w = int(original_size[0] * scale), int(original_size[1] * scale)

        import cv2
        image_resized = cv2.resize(image, (new_w, new_h))

        padded = np.zeros((settings.img_size, settings.img_size, 3), dtype=np.uint8)
        padded[:new_h, :new_w] = image_resized

        image_normalized = padded.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_normalized = (image_normalized - mean) / std
        image_normalized = image_normalized.transpose(2, 0, 1)[np.newaxis, ...]

        return image_normalized.astype(np.float32), original_size

    def predict(
        self,
        image: np.ndarray,
        point_coords: np.ndarray,
        point_labels: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        if not self.decoder_session:
            raise RuntimeError("Model not loaded")

        original_size = image.shape[:2]

        # Transform coordinates
        scale = settings.img_size / max(original_size)
        coords_transformed = point_coords * scale

        # Get embeddings
        if self.encoder_session:
            image_input, _ = self.preprocess_image(image)
            image_embedding = self.encoder_session.run(None, {"image": image_input})[0]
        else:
            image_embedding = np.zeros((1, 256, 64, 64), dtype=np.float32)

        # Prepare decoder inputs
        onnx_coord = coords_transformed[np.newaxis, :, :].astype(np.float32)
        onnx_label = point_labels[np.newaxis, :].astype(np.float32)
        onnx_mask_input = np.zeros((1, 1, 256, 256), dtype=np.float32)
        onnx_has_mask = np.zeros(1, dtype=np.float32)

        decoder_inputs = {
            "image_embeddings": image_embedding,
            "point_coords": onnx_coord,
            "point_labels": onnx_label,
            "mask_input": onnx_mask_input,
            "has_mask_input": onnx_has_mask,
            "orig_im_size": np.array(original_size, dtype=np.float32)
        }

        masks, iou_predictions, _ = self.decoder_session.run(None, decoder_inputs)

        mask = (masks[0, 0] > 0.0).astype(np.uint8) * 255
        iou = float(iou_predictions[0, 0])

        return mask, iou

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def provider_name(self) -> str:
        if not self.providers:
            return "None"
        p = self.providers[0]
        return p if isinstance(p, str) else p[0]


# Global model instance
model = SAMModel()
