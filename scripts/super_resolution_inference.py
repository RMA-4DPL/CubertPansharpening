import argparse
from pathlib import Path
import json

from scipy.io import savemat
from tqdm import tqdm
import numpy as np
from skimage.transform import resize
from skimage.io import imsave

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.utils.device import load_device
from cubert_pansharp.preprocessing.fcc import color_system_cubert_x20

CUDA_DEVICE_ID = 0
device = load_device(CUDA_DEVICE_ID)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Runs inference with a trained super-resolution model on the CubertX20 dataset",
    )

    parser.add_argument("input_dir", type=Path, help="Directory containing the input data")
    parser.add_argument("model_path", type=Path, help="Path to the trained super-resolution model checkpoint")
    parser.add_argument("output_dir", type=Path, help="Directory to save the super-resolved outputs")

    args = parser.parse_args()

    assert args.input_dir.exists(), f"Input directory {args.input_dir} does not exist."
    assert args.model_path.exists(), f"Model checkpoint {args.model_path} does not exist."

    output_folder_visualization = args.output_dir / "render"
    output_folder_visualization.mkdir(parents=True, exist_ok=True)

    model = SuperResolutionModel.load(args.model_path)

    dataloader = get_dataloader(
        root_dir=args.input_dir,
        batch_size=1,
        device=device,
        transform_cfg=None,
        augmentation_cfg=None,
        selected_files=None,
        shuffle=False,
        num_workers=4
    )

    color_system = color_system_cubert_x20()

    # load the normalization stats
    stats_file = args.input_dir / "normalization_stats.json"
    with open(stats_file, "r") as f:
        normalization_stats = json.load(f)

    for idx, batch in tqdm(enumerate(dataloader), desc="Running Inference", total=len(dataloader)):
        batch = {key: value.to(device) for key, value in batch.items()}

        input_hsi = batch["lr_hsi"]
        input_msi = batch["hr_msi"]

        if "sample_id" in batch:
            sample_id = batch["sample_id"]
            output = model.inference(input_hsi, input_msi, sample_id)
        else:
            output = model.inference(input_hsi, input_msi)

        output = output.squeeze(0).cpu().numpy().transpose(1, 2, 0)

        # TODO: put back values to original range as normalization was applied during training
        normalization_stats_sample = normalization_stats[f"sample_{idx}"]
        output_normalized = output * (normalization_stats_sample["max"] - normalization_stats_sample["min"]) + normalization_stats_sample["min"]

        # Save the super-resolved output
        output_file = args.output_dir / f"{idx:04d}.mat"
        savemat(output_file, {"data": output_normalized})

        # Create a visualization of the super-resolved output
        results = np.zeros((output.shape[0], output.shape[1] * 3, 3), dtype=np.uint8)

        input_hsi = input_hsi.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        input_msi = input_msi.squeeze().cpu().numpy()

        input_hsi_fcc = (color_system.spec_to_rgb(input_hsi) * 255.0).astype(np.uint8)  # HSI input in RGB
        input_hsi_fcc_upsampled = resize(input_hsi_fcc, (output.shape[0], output.shape[1]), order=0)

        input_msi_gray = (input_msi[:, :, np.newaxis].repeat(3, axis=2) * 255.0).astype(np.uint8)
        output_hsi_fcc = (color_system.spec_to_rgb(output) * 255.0).astype(np.uint8)  # Output in RGB

        results[:, :output.shape[1], :] = input_msi_gray
        results[:, output.shape[1]:output.shape[1]*2, :] = input_hsi_fcc_upsampled
        results[:, output.shape[1]*2:, :] = output_hsi_fcc

        imsave(output_folder_visualization / f"{idx}.png", results)
