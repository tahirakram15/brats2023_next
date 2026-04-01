import torch.nn as nn

from src.config import Config
from src.models.segresnet import build_segresnet
from src.models.unet import build_unet

_REGISTRY = {
    "segresnet": build_segresnet,
    "unet": build_unet,
}


def build_model(name: str | None = None, cfg: Config | None = None) -> nn.Module:
    if name is None:
        name = getattr(cfg, "model_name", None) if cfg is not None else None
    name = name or "segresnet"
    if name not in _REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]()
