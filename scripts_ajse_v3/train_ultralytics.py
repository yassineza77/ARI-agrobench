#!/usr/bin/env python3
"""Train one Ultralytics detector, then select checkpoint using common validation AP."""
import argparse,csv,shutil
from pathlib import Path
import torch, ultralytics
from ultralytics import YOLO,RTDETR
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.models.rtdetr.train import RTDETRTrainer
from benchmark_protocol import *
from unified_evaluator import evaluate,model_from_checkpoint


def disable_hidden_augmentations(trainer):
    from ultralytics.data.augment import Albumentations
    found=[]
    def visit(node):
        if isinstance(node,Albumentations): node.p=0.; node.transform=None; found.append(node)
        for child in getattr(node,'transforms',[]): visit(child)
    visit(trainer.train_loader.dataset.transforms)
    if not found: raise RuntimeError('Expected Albumentations node missing; inspect transform pipeline')
    if any(n.p!=0 or n.transform is not None for n in found): raise RuntimeError('Albumentations still enabled')
    print(f'Verified {len(found)} disabled Albumentations nodes')
    print('Training transform pipeline:',trainer.train_loader.dataset.transforms)


class ShapeCheckMixin:
    def preprocess_batch(self,batch):
        batch=super().preprocess_batch(batch)
        if tuple(batch['img'].shape[-2:])!=(IMG_SIZE,IMG_SIZE): raise RuntimeError('Training input resolution mismatch')
        return batch

class ControlledYOLOTrainer(ShapeCheckMixin,DetectionTrainer): pass
class ControlledRTDETRTrainer(ShapeCheckMixin,RTDETRTrainer): pass

def main():
    from frozen_training import main as frozen_main
    frozen_main(None)

if __name__=='__main__': main()
