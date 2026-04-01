import os
from pathlib import Path

import torch
from monai.inferers import sliding_window_inference

from src.config import Config
from src.data.dataset import get_train_loader, get_val_loader


class Trainer:
    def __init__(self, model, loss_fn, optimizer, cfg: Config):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.loss_fn = loss_fn
        self.optimizer = optimizer

        self._amp_enabled = bool(getattr(cfg, "amp_enabled", False)) and self.device.type == "cuda"
        amp_dtype = getattr(cfg, "amp_dtype", "fp16")
        self._amp_dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16
        self._scaler = (
            torch.cuda.amp.GradScaler(enabled=self._amp_enabled and self._amp_dtype == torch.float16)
            if self.device.type == "cuda"
            else None
        )

        self.train_loader = get_train_loader(cfg)
        self.val_loader = get_val_loader(cfg)

        self.output_dir = Path(getattr(cfg, "output_dir", "./outputs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _autocast(self):
        if not self._amp_enabled:
            return torch.autocast(device_type="cuda", dtype=self._amp_dtype, enabled=False)
        return torch.autocast(device_type="cuda", dtype=self._amp_dtype, enabled=True)

    def _prepare_labels(self, labels: torch.Tensor) -> torch.Tensor:
        if labels.ndim >= 5 and labels.shape[1] == 1:
            labels = labels[:, 0]
        return labels.long()

    def _train_step(self, batch) -> float:
        self.model.train()
        images = batch["image"].to(self.device)
        labels = self._prepare_labels(batch["label"].to(self.device))

        self.optimizer.zero_grad(set_to_none=True)

        with self._autocast():
            logits = self.model(images)
            loss = self.loss_fn(logits, labels)

        if self._scaler is not None and self._scaler.is_enabled():
            self._scaler.scale(loss).backward()
            self._scaler.step(self.optimizer)
            self._scaler.update()
        else:
            loss.backward()
            self.optimizer.step()

        return float(loss.detach().cpu().item())

    @torch.no_grad()
    def _val_step(self, batch) -> float:
        self.model.eval()
        images = batch["image"].to(self.device)
        labels = self._prepare_labels(batch["label"].to(self.device))

        with self._autocast():
            preds = sliding_window_inference(
                inputs=images,
                roi_size=getattr(self.cfg, "roi_size", (96, 96, 96)),
                sw_batch_size=int(getattr(self.cfg, "sw_batch_size", 4) or 4),
                predictor=self.model,
            )
            loss = self.loss_fn(preds, labels)

        return float(loss.detach().cpu().item())

    def _save_checkpoint(self, epoch: int, best_val_loss: float, name: str) -> None:
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "config": vars(self.cfg),
        }
        torch.save(ckpt, self.output_dir / name)

    def fit(self) -> None:
        max_epochs = int(getattr(self.cfg, "max_epochs", 1))
        best_val_loss = float("inf")

        print(f"[train] device={self.device}")
        print(f"[train] epochs={max_epochs}")
        print(f"[train] train_batches={len(self.train_loader)} val_batches={len(self.val_loader)}")

        for epoch in range(1, max_epochs + 1):
            train_losses: list[float] = []
            for batch in self.train_loader:
                train_loss = self._train_step(batch)
                train_losses.append(train_loss)

            mean_train_loss = sum(train_losses) / max(1, len(train_losses))

            val_losses: list[float] = []
            for batch in self.val_loader:
                val_loss = self._val_step(batch)
                val_losses.append(val_loss)

            mean_val_loss = sum(val_losses) / max(1, len(val_losses))

            print(
                f"[epoch {epoch:03d}/{max_epochs:03d}] "
                f"train_loss={mean_train_loss:.6f} "
                f"val_loss={mean_val_loss:.6f}"
            )

            self._save_checkpoint(epoch, best_val_loss, "last.pt")

            if mean_val_loss < best_val_loss:
                best_val_loss = mean_val_loss
                self._save_checkpoint(epoch, best_val_loss, "best.pt")
                print(f"[checkpoint] saved best.pt at epoch={epoch} val_loss={best_val_loss:.6f}")

        print(f"[done] best_val_loss={best_val_loss:.6f}")