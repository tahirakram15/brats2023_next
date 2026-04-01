
import torch

from src.config import Config


def effective_train_batch(cfg: Config) -> int:
    return int(cfg.batch_size) * int(getattr(cfg, "num_samples_per_volume", 1) or 1)


def bytes_per_element(dtype: torch.dtype) -> int:
    return torch.tensor([], dtype=dtype).element_size()


def estimate_activation_bytes(
    *,
    effective_batch: int,
    in_channels: int,
    roi_size: tuple[int, int, int],
    dtype: torch.dtype,
    activation_multiplier: float,
) -> int:
    voxels = int(roi_size[0]) * int(roi_size[1]) * int(roi_size[2])
    base = effective_batch * in_channels * voxels * bytes_per_element(dtype)
    return int(base * activation_multiplier)


def format_bytes(n: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    f = float(n)
    for u in units:
        if f < 1024.0 or u == units[-1]:
            return f"{f:.2f} {u}"
        f /= 1024.0
    return f"{f:.2f} B"


def main() -> None:
    cfg = Config()
    eff = effective_train_batch(cfg)
    est = estimate_activation_bytes(
        effective_batch=eff,
        in_channels=4,
        roi_size=cfg.roi_size,
        dtype=torch.float16,
        activation_multiplier=12.0,
    )
    print(f"effective_train_batch_per_step={eff}")
    print(f"estimated_activation_bytes={format_bytes(est)}")


if __name__ == "__main__":
    main()
