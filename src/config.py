from dataclasses import dataclass
from typing import Literal


@dataclass
class Config:
    data_dir: str = "C:\\Users\\sakra\\Documents\\Repositories\\Data"
    output_dir: str = "C:\\Users\\sakra\\Documents\\Repositories\\outputs\\masks"

    model_name: str = "segresnet"

    batch_size: int = 2
    lr: float = 1e-4
    max_epochs: int = 300

    num_workers: int = 4
    cache_rate: float = 0.0
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2

    num_samples_per_volume: int = 2
    roi_size: tuple[int, int, int] = (96, 96, 96)

    amp_enabled: bool = True
    amp_dtype: Literal["fp16", "bf16"] = "fp16"

    sw_batch_size: int = 4
    infer_batch_size: int = 1
