
import torch.nn as nn

from src.config import Config
from src.models import build_model as _build_model


def build_model(name: str | None = None, cfg: Config | None = None) -> nn.Module:
    return _build_model(name=name, cfg=cfg)
