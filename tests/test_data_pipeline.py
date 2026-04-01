from pathlib import Path

import pytest

from src.data.dataset import build_file_list


def _touch(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")


def test_build_file_list_train_pairs(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _touch(data_dir / "imagesTr" / "case_000.nii.gz")
    _touch(data_dir / "labelsTr" / "case_000.nii.gz")
    files = build_file_list(str(data_dir), require_label=True)
    assert len(files) == 1
    assert "image" in files[0] and "label" in files[0]


def test_build_file_list_requires_labels(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _touch(data_dir / "imagesTr" / "case_000.nii.gz")
    with pytest.raises(FileNotFoundError):
        build_file_list(str(data_dir), require_label=True)
