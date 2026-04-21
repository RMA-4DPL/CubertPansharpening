from pathlib import Path

from spectral import envi
import numpy as np
from scipy.io import savemat
import torch
import torch.nn.functional as F
from skimage.transform import resize
from tqdm import tqdm

def find_hdr_paths(root_dir: Path, flightlines: list[str]) -> list[Path]:
    hdr_paths = []
    for sub_path in root_dir.iterdir():
        if sub_path.is_dir():
            hdr_paths.extend(find_hdr_paths(sub_path, flightlines))
        elif sub_path.suffix == ".hdr" and any(flightline in sub_path.stem.lower() for flightline in flightlines):
            hdr_paths.append(sub_path)
    return hdr_paths


if __name__ == "__main__":

    root_dir = Path.home() / "ssd/HyCamUX/Hyspec_02_dataset_band-selection_afx17_ED-Camo_height-step-05_width-step033_zip/dataset_1"

    train_flightlines = ["fl1", "fl2", "fl3", "fl4", "fl5", "fl9", "fl10", "fl11", "fl12", "fl13"]
    test_flightlines = ["fl6", "fl7", "fl8"]

                
    train_hdr_paths = find_hdr_paths(root_dir, train_flightlines)
    test_hdr_paths = find_hdr_paths(root_dir, test_flightlines)

    max_value = 65535

    img = envi.open(train_hdr_paths[0]).load()

    mean_vec = np.full(img.shape[-1],  1.0 / img.shape[-1], dtype=np.float32)
    mean_vec[0] * 224

    standard_deviation = 2.0

    psf = np.outer(
        np.exp(-0.5 * (np.arange(-2, 3) / standard_deviation) ** 2),
        np.exp(-0.5 * (np.arange(-2, 3) / standard_deviation) ** 2)
    )
    psf = psf / np.sum(psf)  # Normalize the kernel to have a sum of 1

    output_path = Path.home() / "ssd/UniBwM/afx17/data"

    train_hdr_indices = []
    test_hdr_indices = []

    for i, hdr_path in tqdm(enumerate(train_hdr_paths + test_hdr_paths)):
        img = envi.open(hdr_path).load().astype("float32")
        img = img / max_value  # Normalize to [0, 1] using the maximum value found
        img = img[:512, :512, :]  # Crop to 512x512 to be in squares of 2

        mean_vec = np.full(img.shape[-1],  1.0 / img.shape[-1], dtype=np.float32).reshape(-1, 1)

        msi = img @ mean_vec

        n_bands = img.shape[-1]
        psf_weights = torch.from_numpy(psf[np.newaxis, np.newaxis, ...]).float()
        psf_weights = psf_weights.repeat(n_bands, 1, 1, 1)

        input_img = torch.from_numpy(img[np.newaxis, ...].transpose(0, 3, 1, 2)).float()

        # Gaussian blue using the PSF
        hsi = F.conv2d(
            input_img,
            psf_weights,
            padding=psf.shape[0]//2,
            groups=n_bands
        ).squeeze().numpy().transpose(1, 2, 0)

        hsi = resize(hsi, (128, 128), order=2)

        output_file = output_path / f"{i}.mat"
        savemat(
            output_file,
            {
                "gt": img,
                "msi": msi,
                "hsi": hsi,
                "F": mean_vec.reshape(1, -1),
                "psf": psf
            }
        )
        
        if i < len(train_hdr_paths):
            train_hdr_indices.append(i)
        else:
            test_hdr_indices.append(i)

    train_indices_path = root_dir / "train_splits_flightline.txt"
    with open(train_indices_path, "w") as f:
        f.write("\n".join(f"{str(i)}.mat" for i in train_hdr_indices))

    val_indices_path = root_dir / "val_splits_flightline.txt"
    with open(val_indices_path, "w") as f:
        f.write("\n".join(f"{str(i)}.mat" for i in val_hdr_indices))
