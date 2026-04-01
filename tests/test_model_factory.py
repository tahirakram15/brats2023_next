import torch.nn as nn

from src.config import Config
from src.model import build_model


def test_model_factory_returns_module() -> None:
    m = build_model()
    assert isinstance(m, nn.Module)


def test_model_factory_respects_config_default() -> None:
    cfg = Config()
    cfg.model_name = "unet"
    m = build_model(cfg=cfg)
    assert isinstance(m, nn.Module)
