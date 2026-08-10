from pathlib import Path
from typing import Optional

import torch
from torchvision.transforms import v2 as transforms
from torch.utils.data import Dataset, DataLoader
from scipy.io import loadmat
from omegaconf import DictConfig
from tqdm import tqdm

from cubert_pansharp.logging import get_logger

logger = get_logger()

class SuperResolutionDataset(Dataset):
    def __init__(
        self,
        root_dir: Path,
        device: torch.device,
        transform: Optional[transforms.Compose] = None,
        selected_files: Optional[list[str] | Path] = None,
        keep_in_memory: bool = False,
    ):
        self.transform = transform
        self.device = device
        self.keep_in_memory = keep_in_memory

        self.selected_files = None
        if selected_files is not None:
            if isinstance(selected_files, str):
                selected_files = Path(selected_files)
            if isinstance(selected_files, Path):
                # Read the names from the file
                with selected_files.open('r') as f:
                    selected_files = [line.strip() for line in f.readlines()]
            self.selected_files = set(selected_files)
        
        self.root_dir = root_dir
        self.data_files = SuperResolutionDataset.find_files(self.root_dir)
        # Filter out unselected files if a selection is provided
        logger.info("Found files: %s", [f.name for f in self.data_files])
        if self.selected_files is not None:
            self.data_files = [f for f in self.data_files if f.name in self.selected_files]
        logger.info("Selected files: %s", self.selected_files)
        logger.info(f"Found {len(self.data_files)} total files in {self.root_dir}")

        self.cached_data = None
        if self.keep_in_memory:
            logger.info("Loading dataset into memory")
            self.cached_data = [self._load_item(file_path) for file_path in tqdm(self.data_files, desc="Loading dataset in-memory")]

    @staticmethod
    def find_files(root_dir: Path) -> list[Path]:
        found_files = []
        for file_path in root_dir.iterdir():
            if file_path.is_file() and file_path.suffix == ".mat":
                found_files.append(file_path)
            elif file_path.is_dir():
                found_files.extend(SuperResolutionDataset.find_files(file_path))
        return found_files
    
    def __len__(self):
        return len(self.data_files)
    
    def __getitem__(self, index):
        if self.cached_data is not None:
            return self.cached_data[index]

        file_path = self.data_files[index]
        return self._load_item(file_path)

    def _load_item(self, file_path: Path) -> dict[str, torch.Tensor]:
        data = loadmat(file_path)

        input_hsi = torch.from_numpy(data["hsi"]).permute(2, 0, 1)  # Convert to [C, H, W]
        input_msi = torch.from_numpy(data["msi"]).squeeze().unsqueeze(-1).permute(2, 0, 1)  # Convert to [C, H, W]

        n_bands = input_hsi.shape[0]

        batch = {
            "sample_id": file_path.absolute().as_posix().replace(".", "_").replace("/", "_"),
            "lr_hsi": input_hsi,
            "hr_msi": input_msi,
        }

        if "psf" in data.keys():
            psf = torch.from_numpy(data["psf"]).unsqueeze(0).repeat(n_bands, 1, 1).float()  # Convert to [C, K, K]
            batch["psf"] = psf

        if "srf" in data.keys():
            srf = torch.from_numpy(data["srf"]).float()  # Convert to [1, num_bands]
            batch["srf"] = srf          

        if "gt" in data.keys():
            gt = torch.from_numpy(data["gt"]).permute(2, 0, 1)  # Convert to [C, H, W]
            batch["hr_hsi"] = gt

        partial_downsampled_keys = [
            key for key in data.keys() if key.startswith("lr_hsi_div")
        ]
        for key in partial_downsampled_keys:
            batch[key] = torch.from_numpy(data[key]).permute(2, 0, 1)  # Convert to [C, H, W]

        return batch

def build_transformer(cfg: DictConfig) -> transforms.Compose:
    transformation_modules = []
    if cfg.normalize:
        transformation_modules.append(transforms.ToDtype(torch.float32, scale=False))
    if "resize" in cfg and cfg.resize is not None:
        transformation_modules.append(transforms.Resize(cfg.resize))
    return transforms.Compose(transformation_modules)


def build_augmentation(cfg: DictConfig) -> transforms.Compose:
    augmentation_modules = []
    if cfg.get("horizontal_flip", 0) > 0:
        augmentation_modules.append(transforms.RandomHorizontalFlip(p=cfg.horizontal_flip))
    if cfg.get("vertical_flip", 0) > 0:
        augmentation_modules.append(transforms.RandomVerticalFlip(p=cfg.vertical_flip))
    if cfg.get("rotation", None) is not None:
        augmentation_modules.append(transforms.RandomRotation(degrees=cfg.rotation))
    if cfg.get("random_crop", None) is not None:
        augmentation_modules.append(transforms.RandomCrop(cfg.random_crop))
    if cfg.get("gaussian_noise", 0) > 0:
        augmentation_modules.append(transforms.GaussianNoise(mean=0.0, sigma=cfg.gaussian_noise))
    return transforms.Compose(augmentation_modules)


def get_dataloader(
    root_dir: Path,
    batch_size: int,
    device: torch.device,
    transform_cfg: Optional[DictConfig] = None,
    augmentation_cfg: Optional[DictConfig] = None,
    selected_files: Optional[list[str] | Path] = None,
    keep_in_memory: bool = False,
    shuffle: bool = True,
    num_workers: int = 4,
) -> DataLoader:
    if transform_cfg is not None:
        transform = build_transformer(transform_cfg)
    else:
        transform = None
    if augmentation_cfg is not None:
        augmentation_transform = build_augmentation(augmentation_cfg)
        if transform is not None:
            transform = transforms.Compose([transform, augmentation_transform])
        else:
            transform = augmentation_transform

    dataset = SuperResolutionDataset(
        root_dir,
        device=device,
        transform=transform,
        selected_files=selected_files,
        keep_in_memory=keep_in_memory,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,  # Drop last incomplete batch if dataset size is not divisible by batch size
        prefetch_factor=4,
        persistent_workers=True,
    )
