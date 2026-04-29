"""Generates a full report of the validation dataset"""

import argparse
from pathlib import Path

from tqdm import tqdm
import torch
import numpy as np
from skimage.transform import resize
from skimage.io import imsave

from cubert_pansharp.models.fusion import RCAMUnsupervisedFusionNetwork
from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.utils.device import load_device
from cubert_pansharp.preprocessing.fcc import color_system_cubert_x20

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generates a full report of the validation dataset")
    parser.add_argument("--model_path", type=Path, required=True, help="Path to the trained model weights (.pth)")
    parser.add_argument("--data_path", type=Path, required=True, help="Path to the validation dataset")
    parser.add_argument("--splits_path", type=Path, required=True, help="Path to the dataset splits file (e.g., val_splits.txt)")
    parser.add_argument("--output_path", type=Path, required=True, help="Path to save the generated report")

    args = parser.parse_args()

    args.output_path.mkdir(parents=True, exist_ok=True)

    device = load_device()

    model = RCAMUnsupervisedFusionNetwork.load(args.model_path).to(device)

    val_dataloader = get_dataloader(
        root_dir=args.data_path,
        batch_size=1,
        device=device,
        transform_cfg=None,
        augmentation_cfg=None,
        selected_files=args.splits_path,
        shuffle=False,
        num_workers=4
    )

    color_system = color_system_cubert_x20()

    for idx, batch in tqdm(enumerate(val_dataloader), desc="Generating Report", total=len(val_dataloader)):
        batch = {key: value.to(device) for key, value in batch.items()}

        input_hsi = batch["lr_hsi"]
        input_msi = batch["hr_msi"]
        
        # Perform inference and collect results for the report
        with torch.no_grad():
            output, _ = model(input_hsi, input_msi)

        input_hsi = input_hsi.squeeze(0).cpu().numpy().transpose(1, 2, 0)  # Convert to HWC format for visualization
        input_msi = input_msi.squeeze(0, 1).cpu().numpy()
        output = output.squeeze(0).cpu().numpy().transpose(1, 2, 0)  # Convert to HWC format for visualization

        # Clamp values to [0, 1] for visualization
        output = np.clip(output, 0, 0.99)

        # Save or process the output as needed for the report generation
        results = np.zeros((800, 800 * 3, 3), dtype=np.uint8)  # Placeholder for results, adjust shape as needed

        input_hsi_fcc = (color_system.spec_to_rgb(input_hsi) * 255.0).astype(np.uint8)  # HSI input in RGB
        input_hsi_fcc_upsampled = resize(input_hsi_fcc, (800, 800), order=0)

        input_msi_gray = (input_msi[:, :, np.newaxis].repeat(3, axis=2) * 255.0).astype(np.uint8)
        output_hsi_fcc = (color_system.spec_to_rgb(output) * 255.0).astype(np.uint8)  # Output in RGB

        results[:, :800, :] = input_msi_gray
        results[:, 800:1600, :] = input_hsi_fcc_upsampled
        results[:, 1600:, :] = output_hsi_fcc

        imsave(args.output_path / f"{idx}.png", results)
