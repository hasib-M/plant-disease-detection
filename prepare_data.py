"""Select 3 crops from PlantVillage (color images) and split them 70/15/15.

Usage (Colab):
    python prepare_data.py "/content/data/plantvillage dataset/color"

Output folders: /content/selected (15 classes) and /content/split (train/val/test).
"""
import os
import shutil
import sys

import splitfolders  # pip install split-folders

SRC = sys.argv[1] if len(sys.argv) > 1 else "/content/data/plantvillage dataset/color"
SELECTED = "/content/selected"
SPLIT = "/content/split"
CROPS = ("Tomato", "Potato", "Pepper")

os.makedirs(SELECTED, exist_ok=True)
for cls in os.listdir(SRC):
    if cls.startswith(CROPS):
        shutil.copytree(os.path.join(SRC, cls), os.path.join(SELECTED, cls), dirs_exist_ok=True)
print(len(os.listdir(SELECTED)), "classes copied")

splitfolders.ratio(SELECTED, output=SPLIT, seed=42, ratio=(0.7, 0.15, 0.15))

for part in ("train", "val", "test"):
    total = sum(len(os.listdir(f"{SPLIT}/{part}/{c}")) for c in os.listdir(f"{SPLIT}/{part}"))
    print(part, total)
