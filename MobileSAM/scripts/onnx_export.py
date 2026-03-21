import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'MobileSAM'))

from mobile_sam import sam_model_registry, SamPredictor
from mobile_sam.utils.onnx import SamOnnxModel
import torch

# Path to pretrained checkpoint
checkpoint = "weights/mobile_sam.pt"
model_type = "vit_t"

# Load MobileSAM model from registry using the pretrained weights
sam = sam_model_registry[model_type](checkpoint=checkpoint)
onnx_model_path = "mobile_sam_onnx_fp32.onnx"
onnx_model = SamOnnxModel(sam, return_single_mask=True)

# Extract embeddings from MobileSAM encoder
embed_dim = sam.prompt_encoder.embed_dim
embed_size = sam.prompt_encoder.image_embedding_size
mask_input_size = [4 * x for x in embed_size]

# Create dummy inputs
dummy_inputs = {
    "image_embeddings": torch.randn(1, embed_dim, *embed_size, dtype=torch.float),
    "point_coords": torch.randint(low=0, high=1024, size=(1, 1, 2), dtype=torch.float),
    "point_labels": torch.randint(low=0, high=4, size=(1, 1), dtype=torch.float),
    "mask_input": torch.randn(1, 1, *mask_input_size, dtype=torch.float),
    "has_mask_input": torch.tensor([1], dtype=torch.float),
    "orig_im_size": torch.tensor([1500, 2250], dtype=torch.float),
}
output_names = ["masks", "iou_predictions", "low_res_masks"]

# Export PyTorch model to ONNX format
torch.onnx.export(
            onnx_model,
            tuple(dummy_inputs.values()),
            onnx_model_path,
            export_params=True,
            verbose=False,
            opset_version=17,
            do_constant_folding=True,
            input_names=list(dummy_inputs.keys()),
            output_names=output_names,
        )
print("MODEL EXPORTED SUCCESSFULLY")