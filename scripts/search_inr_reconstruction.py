"""Search for an INR model that can reconstruct the input image with the best quality (PSNR, SSIM, SAM)"""
from pathlib import Path

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

from cubert_pansharp.models.metrics import compute_psnr_torch, compute_ssim_torch, compute_sam_torch
from cubert_pansharp.utils.device import load_device
from cubert_pansharp.utils.notifications import send_pushover_message
from cubert_pansharp.io.dataset import get_dataloader

N_BANDS = 164

class PositionalEncoding(nn.Module):
    # ⚠️ Problem: this method is not working well in practice when using a too large amount of bands because of the frequency calculation.
    def __init__(self, num_bands: int):
        super().__init__()
        self.num_bands = num_bands
        
    def forward(self, coords):
        # coords shape: (N, 2) representing normalized (x, y) positions
        out = [coords]
        for i in range(self.num_bands):
            freq = 2.0 ** i
            out.append(torch.sin(coords * freq * torch.pi))
            out.append(torch.cos(coords * freq * torch.pi))
        # Concatenate original coordinates and all sine/cosine frequency projections
        return torch.cat(out, dim=-1)

class RandomFourierFeatures(nn.Module):
    def __init__(self, in_features: int = 2, mapping_features: int = 128, scale: float = 10.0):
        super().__init__()
        # Initialize a static random projection matrix
        # mapping_features // 2 because we concatenate both sin and cos
        self.register_buffer(
            'B', torch.randn(in_features, mapping_features // 2) * scale
        )
        
    def forward(self, coords):
        # coords shape: (N, 2)
        # Project coordinates into a wider frequency space
        projected = torch.matmul(coords, self.B) # Shape: (N, mapping_features // 2)
        
        # Return both sine and cosine components
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)

class INRNetwork(nn.Module):
    def __init__(self, num_bands: int, hidden_dim: int = 256, out_channels: int = 164):
        super().__init__()
        
        # 2 original coordinates + (2 channels * 2 projections * num_bands)
        in_dim = 2 * num_bands
        
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_channels),
            nn.Sigmoid() # Keeps pixel intensity bound between 0 and 1
        )
        
    def forward(self, x):
        return self.mlp(x)
    

class SirenLayer(nn.Module):
    def __init__(self, in_features, out_features, w0=30.0, is_first=False):
        super().__init__()
        self.w0 = w0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self.init_weights()
        
    def init_weights(self):
        with torch.no_grad():
            # SIREN requires a specific uniform distribution initialization 
            # to prevent the gradients from exploding/vanishing through sine layers
            if self.is_first:
                bounds = 1.0 / self.linear.in_features
            else:
                bounds = np.sqrt(6.0 / self.linear.in_features) / self.w0
            self.linear.weight.uniform_(-bounds, bounds)
            self.linear.bias.uniform_(-bounds, bounds)
            
    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))

class SirenINR(nn.Module):
    def __init__(self, hidden_dim=256, out_channels=164, w0=30.0):
        super().__init__()
        # Input is always just the raw 2D (x, y) coordinates
        self.net = nn.Sequential(
            SirenLayer(2, hidden_dim, w0=w0, is_first=True),
            SirenLayer(hidden_dim, hidden_dim, w0=w0),
            SirenLayer(hidden_dim, hidden_dim, w0=w0),
            nn.Linear(hidden_dim, out_channels) # Last layer is linear
        )
        
    def forward(self, coords):
        return self.net(coords)
    
# Helper to build normalized continuous coordinate grids
def get_coordinate_grid(height: int, width: int, device: torch.device):
    # Generate coordinates scaled between -1 and 1
    y = torch.linspace(-1, 1, height, device=device)
    x = torch.linspace(-1, 1, width, device=device)
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
    
    # Stack into an (H, W, 2) tensor and flatten to (H*W, 2)
    coords = torch.stack([grid_x, grid_y], dim=-1)
    # return coords.reshape(-1, 2)
    return coords

def get_linear_schedule_with_warmup(optimizer: torch.optim.Optimizer, num_warmup_steps: int, num_training_steps: int, last_epoch=-1):
    def lr_lambda(current_step):
        learning_rate = max(0.0, 1. - (float(current_step) / float(num_training_steps)))
        learning_rate *= min(1.0, float(current_step) / float(num_warmup_steps))
        return learning_rate

    return LambdaLR(optimizer, lr_lambda, last_epoch)

def train_inr_model(
    hsi: torch.Tensor,
    msi: torch.Tensor,
    gt: torch.Tensor,
    scale: float = 40.0,
    hidden_dims: int = 256,
    n_epochs: int = 10_000,
    model_type: str = "siren",
    loss_type: str = "mse",
    scheduler_type: str = "cosine",
    base_lr: float = 1e-3,
):
    if model_type == "siren":
        model = SirenINR(hidden_dim=hidden_dims, out_channels=N_BANDS, w0=scale).to(hsi.device)
        encoder = None
    else:
        model = INRNetwork(num_bands=N_BANDS, hidden_dim=hidden_dims, out_channels=N_BANDS).to(hsi.device)
        encoder = RandomFourierFeatures(in_features=2, mapping_features=N_BANDS * 2, scale=scale).to(hsi.device)

    model.to(hsi.device)

    optimizer = Adam(model.parameters(), lr=base_lr)

    if loss_type == "mse":
        criterion = nn.MSELoss()
    elif loss_type == "l1":
        criterion = nn.L1Loss()

    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=base_lr * 1e-2)
    elif scheduler_type == "warmup":
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=n_epochs // 10, num_training_steps=n_epochs)
    elif scheduler_type == "cosine_restarts":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=n_epochs // 32, T_mult=1, eta_min=base_lr * 1e-2)
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    for _ in range(n_epochs):
        model.train()
        optimizer.zero_grad()

        coords = get_coordinate_grid(gt.shape[2], gt.shape[3], device=hsi.device)

        if model_type != "siren":
            coords = encoder(coords)

        predictions = model(coords)

        loss = criterion(predictions, gt.permute(0, 2, 3, 1).squeeze()) + 0.1 * compute_sam_torch(predictions.unsqueeze(0), gt.permute(0, 2, 3, 1))
        loss.backward()
        optimizer.step()
        scheduler.step()

    with torch.no_grad():
        model.eval()
        coords = get_coordinate_grid(gt.shape[2], gt.shape[3], device=hsi.device)
        coords = coords.reshape(-1, 2)

        if model_type != "siren":
            coords = encoder(coords)

        output = model(coords)
    
    return output


def make_objective(hsi: torch.Tensor, msi: torch.Tensor, gt: torch.Tensor):
    
    def objective(trial: optuna.Trial) -> float:
        scale = trial.suggest_float("scale", 1.0, 100.0)
        n_epochs = trial.suggest_int("n_epochs", 1000, 20_000)
        model_type = trial.suggest_categorical("model_type", ["siren", "mlp"])
        loss_type = trial.suggest_categorical("loss_type", ["mse", "l1"])
        scheduler_type = trial.suggest_categorical("scheduler_type", ["cosine", "warmup", "cosine_restarts"])
        base_lr = trial.suggest_float("base_lr", 1e-5, 1e-2, log=True)
        hidden_dims = trial.suggest_int("hidden_dims", 64, 512)

        output = train_inr_model(
            hsi,
            msi,
            gt,
            scale=scale,
            hidden_dims=hidden_dims,
            n_epochs=n_epochs,
            model_type=model_type,
            loss_type=loss_type,
            scheduler_type=scheduler_type,
            base_lr=base_lr,
        )

        # Compute metrics
        print(output.shape, gt.shape)
        print(output.reshape(1, gt.shape[2], gt.shape[3], gt.shape[1]).permute(0, 3, 1, 2).shape, gt.shape)
        psnr = compute_psnr_torch(output.reshape(1, gt.shape[2], gt.shape[3], gt.shape[1]).permute(0, 3, 1, 2), gt, max_value=1.0, min_value=0.0).item()
        return psnr

    return objective

if __name__ == "__main__":

    device = load_device()

    dataset_path = Path("~/ssd/UniBwM/cubert_scenario_30m/data_aligned_400_wald_full").expanduser()
    training_splits_path = Path("~/ssd/UniBwM/cubert_scenario_30m/train_splits.txt").expanduser()
    validation_splits_path = Path("~/ssd/UniBwM/cubert_scenario_30m/val_splits.txt").expanduser()


    np.random.seed(2049)
    torch.manual_seed(2049)

    train_dataloader = get_dataloader(
        root_dir=dataset_path,
        batch_size=1,
        device=device,
        selected_files=training_splits_path,
        shuffle=True,
        num_workers=1
    )

    train_batch = next(iter(train_dataloader))

    hsi, msi, gt = train_batch["lr_hsi"].to(device), train_batch["hr_msi"].to(device), train_batch["hr_hsi"].to(device)

    sampler = optuna.samplers.TPESampler(seed=2049)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        storage="sqlite:///inr_reconstruction_study.db",
        study_name="inr_reconstruction_study",
        load_if_exists=True
    )

    send_pushover_message("Starting optuna optimization for INR.")

    try:
        study.optimize(
            make_objective(hsi, msi, gt),
            n_trials=250,
            n_jobs=1,
            timeout=None
        )
    except Exception as e:
        send_pushover_message(f"Exception occured while optimizing: {e.with_traceback()}")
    
    best_trial = study.best_trial

    print(f"Best trial: {best_trial.number}")
    print(f"Best trial parameters: {best_trial.params}")
    send_pushover_message(f"Optuna optimization finished with best PSNR: {best_trial.number} for parameters: {best_trial.params}")
