import os
from glob import glob

import torch
from monai.data import CacheDataset, Dataset, list_data_collate
from torch.utils.data import DataLoader

from src.config import Config
from src.data import get_test_transforms, get_train_transforms, get_val_transforms


def build_file_list(data_dir: str, require_label: bool = True) -> list[dict[str, str | list[str]]]:
    data_dir = os.path.abspath(data_dir)

    case_dirs = sorted([path for path in glob(os.path.join(data_dir, "*")) if os.path.isdir(path)])

    brats_files: list[dict[str, str | list[str]]] = []
    for case_dir in case_dirs:
        case_id = os.path.basename(case_dir)

        image_paths = [
            os.path.join(case_dir, f"{case_id}-t1c.nii.gz"),
            os.path.join(case_dir, f"{case_id}-t1n.nii.gz"),
            os.path.join(case_dir, f"{case_id}-t2f.nii.gz"),
            os.path.join(case_dir, f"{case_id}-t2w.nii.gz"),
        ]

        if not all(os.path.exists(path) for path in image_paths):
            continue

        item: dict[str, str | list[str]] = {"image": image_paths}

        label_path = os.path.join(case_dir, f"{case_id}-seg.nii.gz")
        if require_label:
            if not os.path.exists(label_path):
                continue
            item["label"] = label_path

        brats_files.append(item)

    if brats_files:
        return brats_files

    if require_label:
        images = sorted(glob(os.path.join(data_dir, "imagesTr", "*.nii*")))
        labels = sorted(glob(os.path.join(data_dir, "labelsTr", "*.nii*")))
        if not images:
            raise FileNotFoundError(
                f"No training images found under: {os.path.join(data_dir, 'imagesTr')}"
            )
        if not labels:
            raise FileNotFoundError(
                f"No training labels found under: {os.path.join(data_dir, 'labelsTr')}"
            )
        if len(images) != len(labels):
            raise ValueError(
                f"Image/label count mismatch: {len(images)} images vs {len(labels)} labels"
            )
        return [
            {"image": image_path, "label": label_path}
            for image_path, label_path in zip(images, labels, strict=False)
        ]

    images_ts = sorted(glob(os.path.join(data_dir, "imagesTs", "*.nii*")))
    images_tr = sorted(glob(os.path.join(data_dir, "imagesTr", "*.nii*")))
    images = images_ts or images_tr
    if not images:
        raise FileNotFoundError(f"No inference images found under: {data_dir}")
    return [{"image": image_path} for image_path in images]


def build_train_val_lists(
    data_dir: str, val_ratio: float = 0.2, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    files = build_file_list(data_dir, require_label=True)
    if not files:
        raise ValueError("No files found for train/val split")
    if len(files) == 1:
        return files, files
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be in (0, 1)")

    generator = torch.Generator()
    generator.manual_seed(seed)
    idx = torch.randperm(len(files), generator=generator).tolist()

    n_val = int(len(files) * val_ratio)
    n_val = max(1, n_val)
    n_val = min(n_val, len(files) - 1)

    val_idx = set(idx[:n_val])
    train_files = [file_item for i, file_item in enumerate(files) if i not in val_idx]
    val_files = [file_item for i, file_item in enumerate(files) if i in val_idx]
    return train_files, val_files


def _get_batch_size(cfg: Config) -> int:
    batch_size = int(getattr(cfg, "batch_size", 1) or 1)
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    return batch_size


def _dataloader_kwargs(cfg: Config) -> dict:
    num_workers = int(getattr(cfg, "num_workers", 0) or 0)
    kwargs: dict = {
        "num_workers": num_workers,
        "pin_memory": bool(getattr(cfg, "pin_memory", True)) and torch.cuda.is_available(),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(getattr(cfg, "persistent_workers", True))
        kwargs["prefetch_factor"] = int(getattr(cfg, "prefetch_factor", 2) or 2)
    return kwargs


def _make_dataset(files: list[dict], transform, cfg: Config):
    cache_rate = float(getattr(cfg, "cache_rate", 0.0) or 0.0)
    if cache_rate > 0.0:
        return CacheDataset(
            data=files,
            transform=transform,
            cache_rate=cache_rate,
            num_workers=int(getattr(cfg, "num_workers", 0) or 0),
        )
    return Dataset(data=files, transform=transform)


def get_train_loader(cfg: Config) -> DataLoader:
    train_files, _ = build_train_val_lists(cfg.data_dir)
    dataset = _make_dataset(train_files, transform=get_train_transforms(cfg), cfg=cfg)
    return DataLoader(
        dataset,
        batch_size=_get_batch_size(cfg),
        shuffle=True,
        drop_last=False,
        collate_fn=list_data_collate,
        **_dataloader_kwargs(cfg),
    )


def get_val_loader(cfg: Config) -> DataLoader:
    _, val_files = build_train_val_lists(cfg.data_dir)
    dataset = _make_dataset(val_files, transform=get_val_transforms(cfg), cfg=cfg)
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        **_dataloader_kwargs(cfg),
    )


def get_test_loader(cfg: Config | None = None, data_dir: str | None = None) -> DataLoader:
    cfg = cfg or Config()
    if data_dir is not None:
        cfg.data_dir = data_dir
    test_files = build_file_list(cfg.data_dir, require_label=False)
    dataset = _make_dataset(test_files, transform=get_test_transforms(cfg), cfg=cfg)
    return DataLoader(
        dataset,
        batch_size=int(getattr(cfg, "infer_batch_size", 1) or 1),
        shuffle=False,
        drop_last=False,
        **_dataloader_kwargs(cfg),
    )