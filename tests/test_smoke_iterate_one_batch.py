from pathlib import Path

import pytest


def _write_nifti(path: Path, data):
    try:
        import nibabel as nib
        import numpy as np
    except Exception as e:
        pytest.skip(f"nibabel/numpy not available: {e}")
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(data), affine=np.eye(4, dtype=float))
    nib.save(img, str(path))


def test_smoke_iterate_one_train_batch(tmp_path: Path) -> None:
    try:
        import numpy as np
    except Exception as e:
        pytest.skip(f"numpy not available: {e}")

    from src.config import Config
    from src.data.dataset import get_train_loader

    data_dir = tmp_path / "data"
    (data_dir / "imagesTr").mkdir(parents=True, exist_ok=True)
    (data_dir / "labelsTr").mkdir(parents=True, exist_ok=True)

    vol = np.random.randn(64, 64, 64).astype("float32")
    lab = np.zeros((64, 64, 64), dtype="uint8")
    lab[24:40, 24:40, 24:40] = 1

    _write_nifti(data_dir / "imagesTr" / "case_000.nii.gz", vol)
    _write_nifti(data_dir / "labelsTr" / "case_000.nii.gz", lab)

    cfg = Config(data_dir=str(data_dir), batch_size=1, num_workers=0, cache_rate=0.0)
    cfg.roi_size = (32, 32, 32)
    cfg.num_samples_per_volume = 2

    loader = get_train_loader(cfg)
    batch = next(iter(loader))
    assert "image" in batch and "label" in batch
