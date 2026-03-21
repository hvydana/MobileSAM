import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'MobileSAM'))

from mobile_sam.utils.onnx import SamOnnxModel
import json
import cv2
import numpy as np
from pycocotools import mask as mask_utils
from mobile_sam import sam_model_registry, SamPredictor
import torch
import onnxruntime
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--onnx_path", type=str, required=True)
parser.add_argument("--input_dir", type=str, required=True)
parser.add_argument("--output_dir", type=str, required=True)

args = parser.parse_args()

onnx_model_path = args.onnx_path

sam_checkpoint = "weights/mobile_sam.pt"
model_type = "vit_t"
ort_session = onnxruntime.InferenceSession(onnx_model_path)
device = "cuda" if torch.cuda.is_available() else "cpu"

sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
sam.eval()

predictor = SamPredictor(sam)

directory_path = args.input_dir
output_path = args.output_dir
os.makedirs(output_path, exist_ok=True)

json_files = []
for filename in os.listdir(directory_path):
    if filename.endswith(".json") and os.path.isfile(os.path.join(directory_path, filename)):
        json_files.append(os.path.join(directory_path,filename))
json_files.sort()
print(json_files)
res_dict={}

for string in json_files:
    with open(string, 'r') as file:
        data = json.load(file)

    point_coords = []
    point_labels = []
    masks_enc = []

    image_name = data["image"]["file_name"]
    res_path = os.path.join(output_path, image_name)
    os.makedirs(res_path, exist_ok=True)

    dec_mask = os.path.join(res_path, "decoded_mask")
    gen_mask = os.path.join(res_path, "gen_mask")
    os.makedirs(dec_mask, exist_ok=True)
    os.makedirs(gen_mask, exist_ok=True)

    res_dict[image_name] = []
    print("PROCESSING IMAGE ", image_name)
    img_path = os.path.join(directory_path, image_name)
    img = cv2.imread(img_path)
    predictor.set_image(img)
    image_embedding = predictor.get_image_embedding().cpu().numpy()

    for i in range (len(data['annotations'])):
        point_coords.append(np.array(data['annotations'][i]['point_coords']))
        point_labels.append(np.array([1]))
        masks_enc.append(data['annotations'][i]['segmentation'])

    for label_id, (point_coord, point_label) in enumerate(zip(point_coords, point_labels)):
        onnx_coord = np.concatenate([point_coord], axis=0)[None, :, :]
        onnx_label = np.concatenate([point_label], axis=0)[None, :].astype(np.float32)
        
        onnx_coord = predictor.transform.apply_coords(onnx_coord, img.shape[:2]).astype(np.float32)
        onnx_mask_input = np.zeros((1, 1, 256, 256), dtype=np.float32)
        onnx_has_mask_input = np.zeros(1, dtype=np.float32)
        ort_inputs = {
            "image_embeddings": image_embedding,
            "point_coords": onnx_coord,
            "point_labels": onnx_label,
            "mask_input": onnx_mask_input,
            "has_mask_input": onnx_has_mask_input,
            # "orig_im_size": np.array(img.shape[:2], dtype=np.float32)
        }

        masks, _, low_res_logits = ort_session.run(None, ort_inputs)
        masks = masks > predictor.model.mask_threshold
        
        og_mask = mask_utils.decode(masks_enc[label_id])
        og_mask_img = (og_mask).astype(np.uint8)

        res_masks = masks
        res_masks=np.squeeze(res_masks)
        res_mask_img = (res_masks).astype(np.uint8)

        if og_mask.shape != res_mask_img.shape:
            res_mask_img = cv2.resize(
                res_mask_img.astype(np.uint8),
                (og_mask_img.shape[1], og_mask_img.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

    
        intersection = np.logical_and(og_mask_img, res_mask_img).sum()

        union = np.logical_or(og_mask_img, res_mask_img).sum()

        iou = intersection / union

        res_dict[image_name].append(iou)

        og_mask_img = og_mask_img*255
        path = os.path.join(dec_mask, str(label_id)+".png")
        cv2.imwrite(path, og_mask_img)

        res_mask_img = res_mask_img*255
        path = os.path.join(gen_mask, str(label_id)+".png")
        cv2.imwrite(path, res_mask_img)

mIoU={}
for key in res_dict.keys():
    array = np.array(res_dict[key])
    mean = np.mean(array)
    mIoU[key] = mean

print("IMAGE WISE RESULTS:",mIoU)

sum = 0
for key in mIoU.keys():
    sum+=mIoU[key]

tot_mIoU = sum/len(mIoU.keys())
print("OVERALL mIoU : ", tot_mIoU)
