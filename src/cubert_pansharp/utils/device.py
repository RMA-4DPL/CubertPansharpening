"""Utilities to manage CUDA devices."""

import torch

from cubert_pansharp.logging import get_logger

logger = get_logger()

def compute_model_size(model: torch.nn.Module, unit: str = "MB") -> float:
    total_bytes = 0
    for param in model.parameters():
        # Each parameter is a tensor, so we compute its size in bytes
        param_bytes = param.numel() * param.element_size()
        total_bytes += param_bytes

    # Convert to MB or GB
    if unit.upper() == "MB":
        return total_bytes / (1024 ** 2)
    elif unit.upper() == "GB":
        return total_bytes / (1024 ** 3)
    else:
        raise ValueError("Unit must be 'MB' or 'GB'.")


def get_gpu_with_most_available_memory() -> int:
    try:
        import pynvml
    except ImportError:
        logger.error(
            "Error in function `get_gpu_with_most_available_memory`: pynvml couldn't be imported. Returning default value 0."
        )
        return 0

    pynvml.nvmlInit()  # Initialize NVML
    device_count = pynvml.nvmlDeviceGetCount()
    max_available_memory = 0
    selected_device = 0

    for i in range(device_count):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        # Free memory in bytes
        available_memory: int = mem_info.free  # type: ignore

        if available_memory > max_available_memory:
            max_available_memory = available_memory
            selected_device = i

    pynvml.nvmlShutdown()  # Cleanup NVML
    return selected_device


def load_device(gpu_id: int | None = None) -> torch.device:
    """Loads a the available CUDA device with the most available free memory. If not CUDA model is available, returns the CPU device."""
    if gpu_id is not None:
        return torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    
    if torch.cuda.is_available():
        device_nb = get_gpu_with_most_available_memory()
        return torch.device(f"cuda:{device_nb}")
    return torch.device("cpu")
