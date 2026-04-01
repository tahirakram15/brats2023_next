# brats2023

Scaffolded BraTS 2023 training/inference repository.

## Dataset location
Place your dataset here:

```bash
/workspace/brats2023/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData
```

Then set `data_dir` in `src/config.py` or pass it via CLI.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
pre-commit install
pytest
```

## CLI
```bash
python -m src.cli inspect
python -m src.cli infer --data-dir /workspace/brats2023/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData --output-dir ./outputs --model-name segresnet --save-nifti --argmax
python -m src.cli validate --data-dir /workspace/brats2023/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData --model-name segresnet --num-classes 4
```
