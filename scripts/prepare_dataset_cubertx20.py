"""Prepares a dataset from the CubertX20 camera for super-resolution"""

import argparse
from pathlib import Path
from PIL import Image
import json

import cv2
import numpy as np
from tqdm import tqdm
from scipy.io import loadmat, savemat
from skimage.transform import resize
from skimage.io import imread
from romatch import roma_outdoor

from cubert_pansharp.utils.device import load_device

CUDA_DEVICE_ID = 0

INPUT_HSI_SHAPE = (410, 410, 146)
OUTPUT_PAN_SHAPE = (820, 820)

# Only train and val splits.
VAL_SPLIT = 0.3
TRAIN_SPLIT = 1.0 - VAL_SPLIT

device = load_device(CUDA_DEVICE_ID)
roma_model = roma_outdoor(device=device)


def warp_pan(msi: np.ndarray, hsi: np.ndarray) -> np.ndarray:
    # msi shape should be (820, 820)
    msi_match = msi[:, :, np.newaxis].repeat(3, axis=-1)
    msi_match = resize(msi_match, hsi.shape[:2], order=2)
    msi_match = (msi_match * 255).astype(np.uint8)

    srf = np.ones((1, hsi.shape[-1])) / hsi.shape[-1]
    hsi_gray = (hsi @ srf.T).squeeze()
    hsi_gray = hsi_gray[:, :, np.newaxis].repeat(3, axis=-1)
    hsi_gray = (hsi_gray - hsi_gray.min()) / (hsi_gray.max() - hsi_gray.min())
    hsi_gray = (hsi_gray * 255).astype(np.uint8)

    msi_match_pil = Image.fromarray(msi_match)
    hsi_gray_pil = Image.fromarray(hsi_gray)

    warp, _ = roma_model.match(msi_match_pil, hsi_gray_pil, device=device)

    warp = warp.cpu().numpy()

    x_warping = cv2.resize(warp[:, warp.shape[1] // 2:, 0], msi.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)
    y_warping = cv2.resize(warp[:, warp.shape[1] // 2:, 1], msi.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)

    height, width = msi.shape[:2]
    x_warping = ((x_warping + 1) / 2) * (width - 1)
    y_warping = ((y_warping + 1) / 2) * (height - 1)

    msi_warped = cv2.remap(msi, x_warping, y_warping, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return msi_warped

    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepares a dataset from the CubertX20 camera for super-resolution")
    parser.add_argument("hyperspectral_dir", type=Path, help="Directory containing the raw hyperspectral images")
    parser.add_argument("panchromatic_dir", type=Path, help="Directory containing the panchromatic images")
    parser.add_argument("output_dir", type=Path, help="Directory to save the prepared dataset")

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # hsi_files = sorted(args.hyperspectral_dir.glob("*.mat"))
    # pan_files = sorted(args.panchromatic_dir.glob("*.png"))
    hsi_files = sorted(args.hyperspectral_dir.glob("*.npy"))
    pan_files = sorted(args.panchromatic_dir.glob("*.npy"))

    normalization_stats = {}
    train_indices, val_indices = [], []

    total_images = len(hsi_files)
    num_train = int(total_images * TRAIN_SPLIT)
    max_pan = 0

    for index, (hsi_path, pan_path) in tqdm(enumerate(zip(hsi_files, pan_files)), total=len(hsi_files), desc="Processing images"):
        # hyperspectral_data = loadmat(hsi_path)
        hyperspectral_data = np.load(hsi_path)

        # hsi = hyperspectral_data["data"].astype(np.float32)  # shape (410, 410, 146)
        hsi = hyperspectral_data.astype(np.float32)  # shape (410, 410, 146)

        # pan = imread(pan_path).astype(np.float32)
        pan = np.load(pan_path).astype(np.float32)  # shape (820, 820)
        max_pan = max(max_pan, pan.max())
        
        # Perform normalization
        min_hsi = hsi.min()
        max_hsi = hsi.max()
        hsi_normalized = (hsi - min_hsi) / (max_hsi - min_hsi)
        normalization_stats[f"sample_{index}"] = {"min": min_hsi.item(), "max": max_hsi.item()}

        pan_normalized = pan / pan.max()

        # Perfrom spatial downsampling of the MSI image
        pan_normalized = resize(pan_normalized, OUTPUT_PAN_SHAPE, order=2)

        # Perform spatial alignment
        pan_warped = warp_pan(pan_normalized, hsi_normalized)

        output_file = args.output_dir / f"{index}.mat"
        savemat(
            output_file,
            {
                "hsi": hsi_normalized,
                "msi": pan_warped,
            }
        )

        if index < num_train:
            train_indices.append(index)
        else:
            val_indices.append(index)
    
    print(f"Max pan value across all images: {max_pan}")

    # Save normalization stats and train/val splits
    with open(args.output_dir / "normalization_stats.json", "w") as f:
        json.dump(normalization_stats, f, indent=4)

    with open(args.output_dir / "train_splits.txt", "w") as f:
        f.writelines("\n".join(f"{index}.mat" for index in train_indices))

    with open(args.output_dir / "val_splits.txt", "w") as f:
        f.writelines("\n".join(f"{index}.mat" for index in val_indices))

