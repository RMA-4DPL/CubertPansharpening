"""Prepares a dataset from the CubertX20 camera for super-resolution"""

import argparse
from pathlib import Path
from PIL import Image
import json

import cv2
import torch
import numpy as np
from tqdm import tqdm
from scipy.io import loadmat, savemat
from skimage.transform import resize
from skimage.io import imread
from romatch import roma_outdoor

from cubert_pansharp.utils.device import load_device
from cubert_pansharp.models.degradation import AnisotropicPSFKernel, GaussianSRFModel, SRFModel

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
    parser.add_argument("--wald", action="store_true", help="Whether to apply Wald's protocol to generate the low-resolution HSI from the high-resolution HSI.")
    parser.add_argument("--keep_pan", action="store_true", help="Whether to use the panchromatic image as the input, if not, the hyperspectral image will be used with a SRF model to generate a synthetic PAN.")
    parser.add_argument("--srf_path", default=None,type=Path, help="Path to the pre-trained SRF model weights (necessary for Wald's protocol). If not provided, a default SRF will be used.")
    parser.add_argument("--factor", type=int, default=4, help="Downsampling factor for Wald's protocol. Default is 4.")

    args = parser.parse_args()

    if args.wald and args.srf_path is None:
        raise ValueError("Wald's protocol requires a pre-trained SRF model. Please provide the path to the SRF model weights using --srf_path.")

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

    # Only used for wald's protocol
    psf_model = AnisotropicPSFKernel(kernel_size=7, lambda_1=1.5, lambda_2=1.5, theta=0.0).to(device)

    if args.wald and args.srf_path is not None:
        srf_model = SRFModel.from_weights(args.srf_path, n_bands=164).to(device)
    elif args.wald and args.srf_path is None:
        raise ValueError("Wald's protocol requires a pre-trained SRF model. Please provide the path to the SRF model weights using --srf_path.")
    else:
        srf_model = None

    for index, (hsi_path, pan_path) in tqdm(enumerate(zip(hsi_files, pan_files)), total=len(hsi_files), desc="Processing images"):
        if index < 130 or index > (159 * 10):  # Remove more or less initial and final images (drone on the ground)
            continue
        # if index < 38 or index > 226:
        #     continue

        # hyperspectral_data = loadmat(hsi_path)
        hyperspectral_data = np.load(hsi_path)

        hsi = hyperspectral_data.astype(np.float32)  # shape (410, 410, 146)
        # hsi = hyperspectral_data["data"].astype(np.float32)  # shape (410, 410, 146)

        if args.wald:
            hsi = hsi[2:,2:,:] # Crop to (408, 408, 146) to be divisible by 4 for wald's protocol

        try:
            # pan = imread(pan_path).astype(np.float32)
            pan = np.load(pan_path).astype(np.float32)  # shape (820, 820)
        except Exception as e:
            print(f"Error loading {pan_path}: {e} skipping this file.")
            continue

        max_pan = max(max_pan, pan.max())
        
        # Perform normalization
        min_hsi = hsi.min()
        max_hsi = hsi.max()
        hsi_normalized = (hsi - min_hsi) / (max_hsi - min_hsi)
        normalization_stats[f"sample_{index}"] = {"min": min_hsi.item(), "max": max_hsi.item()}

        pan_normalized = pan / pan.max()

        if args.wald and not args.keep_pan:
            OUTPUT_PAN_SHAPE = (hsi.shape[0], hsi.shape[1])
            with torch.no_grad():
                pan_warped = srf_model(torch.from_numpy(hsi_normalized).permute(2, 0, 1).unsqueeze(0).to(device)).squeeze().cpu().numpy()

        elif (args.wald and args.keep_pan):
            # Perfrom spatial downsampling of the MSI image
            pan_normalized = resize(pan_normalized, (hsi.shape[0], hsi.shape[1]), order=2)

            # Perform spatial alignment
            pan_warped = warp_pan(pan_normalized, hsi_normalized)
        else:
            # Spatial downsampling + alignment on a superior resolution
            pan_normalized = resize(pan_normalized, OUTPUT_PAN_SHAPE, order=2)
            pan_warped = warp_pan(pan_normalized, hsi_normalized)

        output_file = args.output_dir / f"{index}.mat"

        if args.wald:
            # Generate LR-HSI from HR-HSI using Wald's protocol
            hsi_tensor = torch.from_numpy(hsi_normalized.transpose(2, 0, 1)).unsqueeze(0).to(device)  # Shape: (1, C, H, W)
            with torch.no_grad():
                lr_hsi_tensor = psf_model(hsi_tensor, target_size=(hsi.shape[0] // args.factor, hsi.shape[1] // args.factor))
                # lr_hsi_div1 = psf_model(hsi_tensor, target_size=(hsi.shape[0] // 2, hsi.shape[1] // 2))
            savemat(
                output_file,
                {
                    "hsi": lr_hsi_tensor.cpu().numpy().squeeze().transpose(1, 2, 0),  # Shape: (H, W, C),
                    "msi": pan_warped,
                    "gt": hsi_normalized,  # Ground truth HR-HSI for evaluation
                    # "lr_hsi_div1": lr_hsi_div1.cpu().numpy().squeeze().transpose(1, 2, 0),  # Shape: (H, W, C)
                }
            )
        
        else:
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

