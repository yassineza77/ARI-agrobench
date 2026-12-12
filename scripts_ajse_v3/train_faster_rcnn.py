#!/usr/bin/env python3
import os
import argparse
from benchmark_protocol import DATA_YAML as CORRECTED_YAML, TRAIN_ROOT, TRAIN_SEEDS, NMS_IOU, MAX_DETECTIONS, verify_training_yaml
from unified_evaluator import evaluate, build_frcnn
from benchmark_protocol import file_hash
import yaml
import time
import random
import wandb
import torch
import numpy as np
import torchvision
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import torchvision.transforms.functional as F
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# Require torchmetrics explicitly for scientific consistency across environments
try:
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
except ImportError:
    raise ImportError(
        "torchmetrics is required for COCO evaluation to align with YOLO/RT-DETR benchmarks. "
        "Please install it using: pip install torchmetrics pycocotools"
    )

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DATA_YAML = str(CORRECTED_YAML)
PROJECT_DIR = str(TRAIN_ROOT)
RUN_NAME = "faster_rcnn"
EPOCHS = 100
BATCH_SIZE = 8       
IMG_SIZE = 416
NUM_WORKERS = 0      
LEARNING_RATE = 0.005
SEED = 1004
CONF_THRESH = 0.001  # Matches Ultralytics YOLO default validation confidence threshold

# ==============================================================================
# DATASET & DATALOADER
# ==============================================================================
class YoloToFasterRCNNDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, lbl_dir, img_size, augment=False):
        self.img_dir = Path(img_dir)
        self.lbl_dir = Path(lbl_dir)
        self.img_size = img_size
        self.augment = augment
        self._debug_printed = False
        
        valid_exts = {'.jpg', '.jpeg', '.png'}
        self.img_paths = sorted([p for p in self.img_dir.iterdir() if p.suffix.lower() in valid_exts])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
        
        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size
        
        # 1. FAIR COMPARISON: YOLO Letterbox (Pad to square without stretching)
        scale = min(self.img_size / orig_w, self.img_size / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        pad_x = (self.img_size - new_w) / 2.0
        pad_y = (self.img_size - new_h) / 2.0
        
        if not self._debug_printed and idx == 0:
            print("\n========== LETTERBOX ==========")
            print("Original size :", orig_w, orig_h)
            print("Scale :", scale)
            print("Padding :", pad_x, pad_y)
            self._debug_printed = True

        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        new_img = Image.new("RGB", (self.img_size, self.img_size), (114, 114, 114))
        new_img.paste(img, (int(pad_x), int(pad_y)))
        
        boxes, labels, areas = [], [], []
        
        # 2. PARSE AND TRANSFORM BOUNDING BOXES
        if lbl_path.exists():
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5: continue
                    
                    c = int(parts[0])
                    nx, ny, nw, nh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    
                    abs_cx, abs_cy = nx * orig_w, ny * orig_h
                    abs_w, abs_h = nw * orig_w, nh * orig_h
                    
                    new_cx = abs_cx * scale + pad_x
                    new_cy = abs_cy * scale + pad_y
                    new_bw = abs_w * scale
                    new_bh = abs_h * scale
                    
                    xmin = new_cx - new_bw / 2
                    ymin = new_cy - new_bh / 2
                    xmax = new_cx + new_bw / 2
                    ymax = new_cy + new_bh / 2
                    
                    xmin, ymin = max(0, xmin), max(0, ymin)
                    xmax, ymax = min(self.img_size, xmax), min(self.img_size, ymax)
                    
                    if xmax > xmin and ymax > ymin:
                        boxes.append([xmin, ymin, xmax, ymax])
                        labels.append(c + 1) # Shift for background class (0)
                        areas.append((xmax - xmin) * (ymax - ymin))

        # 3. BUILD TARGET DICTIONARY (Torchvision requirements)
        target = {}
        target["image_id"] = torch.tensor([idx])
        
        if len(boxes) > 0:
            target["boxes"] = torch.tensor(boxes, dtype=torch.float32)
            target["labels"] = torch.tensor(labels, dtype=torch.int64)
            target["area"] = torch.tensor(areas, dtype=torch.float32)
            target["iscrowd"] = torch.zeros((len(labels),), dtype=torch.int64)
        else:
            target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            target["labels"] = torch.zeros((0,), dtype=torch.int64)
            target["area"] = torch.zeros((0,), dtype=torch.float32)
            target["iscrowd"] = torch.zeros((0,), dtype=torch.int64)

        img_tensor = F.to_tensor(new_img)
        if self.augment and random.random() < 0.5:
            img_tensor = F.hflip(img_tensor)
            b = target["boxes"].clone()
            target["boxes"][:, 0] = self.img_size - b[:, 2]
            target["boxes"][:, 2] = self.img_size - b[:, 0]
        return img_tensor, target

def collate_fn(batch):
    return tuple(zip(*batch))

# ==============================================================================
# UTILS & SETUP
# ==============================================================================
def parse_yaml(yaml_path):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    
    base_dir = Path(data.get("path") or Path(yaml_path).parent)
    train_path = Path(data['train'])
    if not train_path.is_absolute(): train_path = base_dir / train_path
    
    val_path = Path(data['val'])
    if not val_path.is_absolute(): val_path = base_dir / val_path
    
    train_img_dir = train_path if train_path.name == 'images' else train_path / 'images'
    train_lbl_dir = train_img_dir.parent / 'labels'
    
    val_img_dir = val_path if val_path.name == 'images' else val_path / 'images'
    val_lbl_dir = val_img_dir.parent / 'labels'
    
    return train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir, data['nc']

def get_model(num_classes):
    if num_classes != 1: raise ValueError("Expected one foreground class")
    return build_frcnn()

# ==============================================================================
# MAIN TRAINING LOOP
# ==============================================================================
def main():
    from frozen_training import main as frozen_main
    frozen_main('faster_rcnn')

if __name__=='__main__': main()
