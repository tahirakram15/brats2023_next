from __future__ import annotations

import argparse
import importlib
import inspect
from collections.abc import Callable

import torch
from monai.inferers import sliding_window_inference

from src.config import Config
from src.data.dataset import get_test_loader


def _tuple3(s: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("roi_size must be like: 96,96,96")
    return int(parts[0]), int(parts[1]), int(parts[2])


def _parse_factory(spec: str) -> Callable[..., torch.nn.Module]:
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


@torch.no_grad()
def _try_sw(model, image, roi_size, sw_batch_size: int) -> bool:
    device = next(model.parameters()).device
    image = image.to(device)
    try:
        _ = sliding_window_inference(
            inputs=image,
            roi_size=roi_size,
            sw_batch_size=sw_batch_size,
            predictor=model,
        )
        return True
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            return False
        raise


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--factory", required=True)
    p.add_argument("--model-name", default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--roi-size", type=_tuple3, default=None)
    p.add_argument("--infer-batch-size", type=int, default=1)
    p.add_argument("--candidates", default="1,2,4,8,16,32")
    args = p.parse_args()

    cfg = Config()
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.roi_size:
        cfg.roi_size = args.roi_size
    cfg.infer_batch_size = args.infer_batch_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factory = _parse_factory(args.factory)
    sig = inspect.signature(factory)
    kwargs = {}
    if "cfg" in sig.parameters:
        kwargs["cfg"] = cfg
    if args.model_name is not None and "name" in sig.parameters:
        kwargs["name"] = args.model_name
    model = factory(**kwargs).to(device).eval()

    loader = get_test_loader(cfg=cfg)
    batch = next(iter(loader))
    image = batch["image"]
    candidates = [int(x.strip()) for x in args.candidates.split(",") if x.strip()]

    best: int | None = None
    for sw in candidates:
        ok = _try_sw(model, image, cfg.roi_size, sw)
        if ok:
            best = sw
            print(f"[ok] sw_batch_size={sw}")
        else:
            print(f"[oom] sw_batch_size={sw}")
            break

    if best is None:
        raise RuntimeError("All candidates OOMed; try smaller roi_size.")
    print(f"BEST sw_batch_size={best} roi_size={cfg.roi_size} device={device.type}")


if __name__ == "__main__":
    main()
