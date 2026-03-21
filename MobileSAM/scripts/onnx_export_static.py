import sys
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src" / "MobileSAM"))

from mobile_sam import sam_model_registry, SamPredictor
from mobile_sam.utils.onnx import SamOnnxModel
import torch
import torch.nn as nn


class SamOnnxModelStatic(nn.Module):
    """
    Wrapper around SamOnnxModel that hardcodes orig_im_size as a constant.
    This is required for MIGraphX compatibility which doesn't support dynamic shapes.
    Note: Hardcoding orig_im_size causes ~0.16 mIoU accuracy drop (0.57 -> 0.41).
    """

    def __init__(self, sam_onnx_model: SamOnnxModel, orig_im_size=(1500, 2250)):
        super().__init__()
        self.sam_onnx_model = sam_onnx_model
        # Hardcode the original image size as a constant
        self.register_buffer(
            "orig_im_size",
            torch.tensor(orig_im_size, dtype=torch.float32)
        )

    @torch.no_grad()
    def forward(
        self,
        image_embeddings: torch.Tensor,
        point_coords: torch.Tensor,
        point_labels: torch.Tensor,
        mask_input: torch.Tensor,
        has_mask_input: torch.Tensor,
    ):
        # Use hardcoded orig_im_size instead of taking it as input
        return self.sam_onnx_model(
            image_embeddings,
            point_coords,
            point_labels,
            mask_input,
            has_mask_input,
            self.orig_im_size,
        )


# Paths are anchored to the MobileSAM project dir (parent of scripts/), not cwd
checkpoint = Path(os.environ.get("MOBILESAM_CHECKPOINT", _ROOT / "weights" / "mobile_sam.pt"))
onnx_model_path = Path(
    os.environ.get("MOBILESAM_ONNX_STATIC", _ROOT / "models" / "mobile_sam_onnx_fp32_static.onnx")
)
model_type = "vit_t"

if not checkpoint.is_file():
    sys.exit(
        f"Missing weights file: {checkpoint}\n"
        "Download mobile_sam.pt (see upstream MobileSAM README) and place it at:\n"
        f"  {_ROOT / 'weights' / 'mobile_sam.pt'}\n"
        "Or set MOBILESAM_CHECKPOINT=/path/to/mobile_sam.pt"
    )

onnx_model_path.parent.mkdir(parents=True, exist_ok=True)

# Load MobileSAM model from registry using the pretrained weights
sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
onnx_model_path = str(onnx_model_path)

# Create the base ONNX model and wrap it with static orig_im_size
base_onnx_model = SamOnnxModel(sam, return_single_mask=True)
onnx_model = SamOnnxModelStatic(base_onnx_model, orig_im_size=(1500, 2250))


# Extract embeddings from MobileSAM encoder
embed_dim = sam.prompt_encoder.embed_dim
embed_size = sam.prompt_encoder.image_embedding_size
mask_input_size = [4 * x for x in embed_size]

# Create dummy inputs (without orig_im_size - it's now hardcoded)
dummy_inputs = {
    "image_embeddings": torch.randn(1, embed_dim, *embed_size, dtype=torch.float),
    "point_coords": torch.randint(low=0, high=1024, size=(1, 1, 2), dtype=torch.float),
    "point_labels": torch.randint(low=0, high=4, size=(1, 1), dtype=torch.float),
    "mask_input": torch.randn(1, 1, *mask_input_size, dtype=torch.float),
    "has_mask_input": torch.tensor([1], dtype=torch.float),
}
output_names = ["masks", "iou_predictions", "low_res_masks"]

# Export PyTorch model to ONNX format
torch.onnx.export(
            onnx_model,
            tuple(dummy_inputs.values()),
            onnx_model_path,  # str path under models/
            export_params=True,
            verbose=False,
            opset_version=17,
            do_constant_folding=True,
            input_names=list(dummy_inputs.keys()),
            output_names=output_names,
        )
print(f"STATIC MODEL EXPORTED SUCCESSFULLY -> {onnx_model_path}")