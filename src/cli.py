import argparse
from typing import Tuple

import torch

from src.config import Config
from src.inferencer import Inferencer
from src.model import build_model


def _tuple3(s: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("roi_size must be like: 96,96,96")
    return int(parts[0]), int(parts[1]), int(parts[2])


def cmd_inspect(args: argparse.Namespace) -> None:
    from scripts.inspect_batching import (
        effective_train_batch,
        estimate_activation_bytes,
        format_bytes,
    )

    cfg = Config()
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.num_samples_per_volume is not None:
        cfg.num_samples_per_volume = args.num_samples_per_volume
    if args.roi_size is not None:
        cfg.roi_size = args.roi_size

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    est = estimate_activation_bytes(
        effective_batch=effective_train_batch(cfg),
        in_channels=args.in_channels,
        roi_size=cfg.roi_size,
        dtype=dtype_map[args.dtype],
        activation_multiplier=args.activation_multiplier,
    )
    print(f"effective_train_batch_per_step={effective_train_batch(cfg)}")
    print(f"estimated_activation_bytes={format_bytes(est)}")


def cmd_infer(args: argparse.Namespace) -> None:
    cfg = Config()
    if args.data_dir:
        cfg.data_dir = args.data_dir
    cfg.output_dir = args.output_dir
    cfg.model_name = args.model_name
    if args.roi_size:
        cfg.roi_size = args.roi_size
    if args.sw_batch_size is not None:
        cfg.sw_batch_size = args.sw_batch_size

    model = build_model(name=args.model_name, cfg=cfg)
    Inferencer(model=model, cfg=cfg).run(data_dir=args.data_dir)


def cmd_train(args: argparse.Namespace) -> None:
    from src.trainer import Trainer

    cfg = Config()
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.model_name:
        cfg.model_name = args.model_name
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size

    model = build_model(cfg=cfg)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    trainer = Trainer(model=model, loss_fn=loss_fn, optimizer=optimizer, cfg=cfg)
    trainer.fit()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="brats2023-cli")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspect")
    pi.add_argument("--batch-size", type=int, default=None)
    pi.add_argument("--num-samples-per-volume", type=int, default=None)
    pi.add_argument("--roi-size", type=_tuple3, default=None)
    pi.add_argument("--in-channels", type=int, default=4)
    pi.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    pi.add_argument("--activation-multiplier", type=float, default=12.0)
    pi.set_defaults(fn=cmd_inspect)

    pf = sub.add_parser("infer")
    pf.add_argument("--data-dir", default=None)
    pf.add_argument("--output-dir", default="./outputs")
    pf.add_argument("--model-name", default="segresnet")
    pf.add_argument("--roi-size", type=_tuple3, default=None)
    pf.add_argument("--sw-batch-size", type=int, default=None)
    pf.set_defaults(fn=cmd_infer)

    pt = sub.add_parser("train")
    pt.add_argument("--data-dir", default=None)
    pt.add_argument("--output-dir", default="./outputs")
    pt.add_argument("--model-name", default="segresnet")
    pt.add_argument("--batch-size", type=int, default=None)
    pt.set_defaults(fn=cmd_train)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()