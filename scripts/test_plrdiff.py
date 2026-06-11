import argparse
import yaml
from pathlib import Path

from skimage.io import imsave

from cubert_pansharp.models.plrdiff import PLRDiff
from cubert_pansharp.utils.device import load_device
from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.preprocessing.fcc import color_system_cubert_x20


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test the PLRDiff model on a single batch from the CubertX20 30m Dataset"
    )

    args = parser.parse_args()

    config_path = Path(__file__).parent.parent / "config/super_resolution_plrdiff.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model = PLRDiff(
        hsi_bands=config["model"]["hsi_bands"],
        hsi_height=config["model"]["hsi_height"],
        hsi_width=config["model"]["hsi_width"],
        msi_bands=config["model"]["msi_bands"],
        diffusion_model_path=config["model"]["diffusion_model_path"],
        rank=config["model"]["rank"],
        diffusion_steps=config["model"]["diffusion_steps"],
        acc_steps=config["model"]["acc_steps"],
        dropout=config["model"]["dropout"],
        seed=config["model"]["seed"],
        scale=config["model"]["scale"],
        psf_kernel_size=config["model"]["psf_kernel_size"],
    )


    device = load_device()

    dataloader = get_dataloader(
        root_dir=Path("/mnt/userdata/darcou/ssd/UniBwM/cubert_scenario_30m/data_aligned_800"),
        batch_size=1,
        device=device,
        selected_files=Path("/mnt/userdata/darcou/ssd/UniBwM/cubert_scenario_30m/data_aligned_800/val_splits.txt")
    )

    model = model.to(device)        

    color_system = color_system_cubert_x20()

    batch = next(iter(dataloader))

    save_path = Path.cwd() / "plrdiff_test_output"

    model.set_save_path(save_path)
    output = model.inference(batch["lr_hsi"], batch["hr_msi"])

    input_hsi = batch["lr_hsi"].cpu().numpy().transpose(0, 2, 3, 1)[0]  # Convert to [N, H, W, C]
    input_msi = batch["hr_msi"].cpu().numpy().transpose(0, 2, 3, 1)[0] # Convert to [N, H, W, C]
    output = output.cpu().detach().numpy().transpose(0, 2, 3, 1)[0]  # Convert to [N, H, W, C] 

    color_system = color_system_cubert_x20()

    input_hsi_rgb = (color_system.spec_to_rgb(input_hsi) * 255).astype("uint8")
    input_msi_rgb = (input_msi.squeeze() * 255).astype("uint8")
    output_rgb = (color_system.spec_to_rgb(output) * 255).astype("uint8")

    imsave(f"input_hsi_plrdiff.png", input_hsi_rgb)
    imsave(f"input_msi_plrdiff.png", input_msi_rgb)
    imsave(f"output_plrdiff.png", output_rgb)
