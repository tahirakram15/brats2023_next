import os

import torch
from monai.inferers import sliding_window_inference

from src.config import Config
from src.data.dataset import get_test_loader


class Inferencer:
    def __init__(
        self,
        model: torch.nn.Module,
        cfg: Config | None = None,
        device: torch.device | None = None,
    ):
        self.cfg = cfg or Config()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self._amp_enabled = (
            bool(getattr(self.cfg, "amp_enabled", False)) and self.device.type == "cuda"
        )
        amp_dtype = getattr(self.cfg, "amp_dtype", "fp16")
        self._amp_dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16

    def _autocast(self):
        if self.device.type != "cuda":
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type="cuda", dtype=self._amp_dtype, enabled=self._amp_enabled)

    def _extract_image_path(self, batch: dict) -> str | None:
        meta = batch.get("image_meta_dict")
        if isinstance(meta, dict):
            fn = meta.get("filename_or_obj")
            if isinstance(fn, str):
                return fn
        if isinstance(meta, list | tuple) and meta:
            item = meta[0]
            if isinstance(item, dict):
                fn = item.get("filename_or_obj")
                if isinstance(fn, str):
                    return fn
        return None
    
    @torch.no_grad()
    def _predict_tensor(self, image: torch.Tensor) -> torch.Tensor:
        image = image.to(self.device)
        with self._autocast():
            pred = sliding_window_inference(
                inputs=image,
                roi_size=getattr(self.cfg, "roi_size", (96, 96, 96)),
                sw_batch_size=int(getattr(self.cfg, "sw_batch_size", 4) or 4),
                predictor=self.model,
            )

        if isinstance(pred, torch.Tensor):
            return pred.detach().cpu()

        if isinstance(pred, tuple):
            if not pred or not isinstance(pred[0], torch.Tensor):
                raise TypeError("Expected sliding_window_inference to return a tensor or tuple of tensors.")
            return pred[0].detach().cpu()

        if isinstance(pred, dict):
            first_value = next(iter(pred.values()), None)
            if not isinstance(first_value, torch.Tensor):
                raise TypeError("Expected sliding_window_inference dict values to be tensors.")
            return first_value.detach().cpu()

        raise TypeError(f"Unsupported prediction type: {type(pred)!r}")

    def run(self, data_dir: str | None = None) -> None:
        if data_dir is not None:
            self.cfg.data_dir = data_dir
        loader = get_test_loader(cfg=self.cfg)
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        for i, batch in enumerate(loader):
            pred = self._predict_tensor(batch["image"])
            torch.save(pred, os.path.join(self.cfg.output_dir, f"subject_{i:04d}_pred.pt"))
