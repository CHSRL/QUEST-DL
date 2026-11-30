"""
BaseModel: abstract base class for QuestDL model implementations (PyTorch).
Provides standard lifecycle utilities (device handling, save/load, train loop,
evaluation loop, checkpointing) and abstract methods to implement in child classes.

Usage: subclass BaseModel and implement `build_model`, `forward` (if exposing nn.Module),
and optionally `prepare_optimizer` / `prepare_scheduler` / `loss_fn`.

This file intentionally keeps training loop generic so different model types
(LSTM, GRU, stat/dyn variants) can reuse the same boilerplate.
"""

from __future__ import annotations
from tqdm import tqdm

import os
import time
import json
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import numpy as np

import torch
from torch import nn
from torch.utils.data import DataLoader


class _ProgressLoader:
    """Wraps a DataLoader so every pass shows a tqdm batch bar."""

    def __init__(self, loader, desc):
        self.loader = loader
        self.desc = desc

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        return iter(tqdm(self.loader, desc=self.desc, leave=False, ncols=100, unit="batch"))


def init_lstm_forget_bias(lstm: nn.LSTM, value: float = 3.0) -> None:
    """Set the forget-gate bias of every layer of an nn.LSTM (gate order i, f, g, o)."""
    h = lstm.hidden_size
    for name, p in lstm.named_parameters():
        if name.startswith("bias_hh"):
            p.data[h:2 * h].fill_(value)


class BaseModel(ABC):
    """Abstract base class for all models in QuestDL.model_container.

    Subclasses must implement:
      - build_model(self) -> nn.Module: construct and return the torch model
      - forward(self, *args, **kwargs): if you want to expose a convenience forward
        otherwise you can delegate directly to `self.model`.

    Optional overrides:
      - loss_fn(self, preds, targets) -> torch.Tensor
      - prepare_optimizer(self) -> torch.optim.Optimizer
      - prepare_scheduler(self, optimizer) -> Optional[torch.optim.lr_scheduler._LRScheduler]

    The base class exposes a generic `fit` and `predict` method that works for
    most supervised problems where dataloaders yield tuples like (X, y) or
    ((x_dyn, x_stat), y).
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.device = torch.device(self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler = None
        self._built = False

    # abstract/extension points
    @abstractmethod
    def build_model(self) -> nn.Module:
        """Construct and return a torch.nn.Module for the architecture.
        Called lazily by `ensure_built()` so child classes can delay heavy ops.
        """

    def loss_fn(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Default loss: MSE. Child classes may override (NSE, KGE wrappers etc.)"""
        return nn.functional.mse_loss(preds, targets)

    def prepare_optimizer(self) -> torch.optim.Optimizer:
        lr = float(self.config.get("learning_rate", 1e-3))
        params = self.model.parameters() if self.model is not None else []
        wd = float(self.config.get("weight_decay", 0.0))
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)

    def prepare_scheduler(self, optimizer: torch.optim.Optimizer):
        # Default: no scheduler. Override to return a torch scheduler.
        if self.config.get("lr_scheduler") == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                factor=0.5,
                patience=int(self.config.get("lr_patience", 3)),
            )
        return None

    # build / device helpers
    def ensure_built(self):
        if not self._built:
            self.model = self.build_model()
            if not isinstance(self.model, nn.Module):
                raise ValueError("build_model must return a torch.nn.Module")
            self.model.to(self.device)
            self.optimizer = self.prepare_optimizer()
            self.scheduler = self.prepare_scheduler(self.optimizer)
            self._built = True

        
    def to_device(self, *tensors):
        """Move tensors (or lists/tuples of tensors) to the model's device."""
    
        def move(x):
            if isinstance(x, torch.Tensor):
                return x.to(self.device)
            elif isinstance(x, (list, tuple)):
                return type(x)(move(t) for t in x)   # keep list/tuple type
            else:
                return x
    
        moved = tuple(move(t) for t in tensors)
        return moved[0] if len(moved) == 1 else moved


    def count_parameters(self) -> int:
        self.ensure_built()
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    # training / evaluation loop
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        n_epochs: int = 100,
        checkpoint_path: Optional[str] = None,
        print_every: int = 1,
        clip_grad_norm: Optional[float] = 1.0,
    ) -> Dict[str, Any]:
        """Generic training loop. Returns training history dict.

        The dataloaders are expected to yield either:
          (X, y)
        or
          ((x_dyn, x_stat), y)

        The BaseModel automatically moves tensors to device and calls `loss_fn`.
        """
        self.ensure_built()
        history = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_epoch = -1

        show_bar = bool(self.config.get("progress_bar", True))
        pbar = tqdm(range(1, n_epochs + 1), desc="Epochs", unit="ep", ncols=110, disable=not show_bar)

        for epoch in pbar:
            t0 = time.time()
            train_loss = self._train_epoch(train_loader, clip_grad_norm)
            val_loss = None
            if val_loader is not None:
                val_loss = self._eval_epoch(val_loader)

            # scheduler step (if any) using val loss if available
            if self.scheduler is not None:
                if val_loss is not None and hasattr(self.scheduler, "step"):
                    try:
                        # many schedulers expect a metric
                        self.scheduler.step(val_loss)
                    except Exception:
                        self.scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            # checkpoint
            if val_loss is not None and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                if checkpoint_path:
                    self.save(checkpoint_path)

            patience = self.config.get("early_stopping_patience")
            stop_now = bool(
                patience and val_loss is not None and (epoch - best_epoch) >= patience
            )

            # MSE is shown as it is; NSE / KGE / R2 losses are 1 - metric, so the metric itself is shown (higher is better)
            metric = self.config.get("loss") if self.config.get("loss") in ("NSE", "KGE", "R2") else None
            shown = (lambda v: v if v is None or metric is None else 1.0 - v)
            tag = f"_{metric}" if metric else ""
            if show_bar:
                pbar.set_postfix({
                    f"train{tag}": f"{shown(train_loss):.4f}",
                    f"val{tag}": f"{shown(val_loss):.4f}" if val_loss is not None else "-",
                    f"best{tag}": f"{shown(best_val_loss):.4f}@{best_epoch}",
                    "lr": f"{self.optimizer.param_groups[0]['lr']:.1e}"})
            elif epoch % print_every == 0 or stop_now:
                from QuestDL.post_processing.run_report import print_epoch
                print(print_epoch(epoch, n_epochs, shown(train_loss), shown(val_loss), shown(best_val_loss), best_epoch,
                                  self.optimizer.param_groups[0]["lr"], time.time() - t0, metric))

            if stop_now:
                tqdm.write(f"  early stop at epoch {epoch} (best epoch {best_epoch})")
                break
                
        return {"history": history, "best_epoch": best_epoch, "best_val_loss": best_val_loss}


    def _train_epoch(self, loader: DataLoader, clip_grad_norm: Optional[float]) -> float:
        self.model.train()
        total_loss = 0.0
        n = 0
        for batch in loader:
            X, y = self._unpack_batch(batch)
            X, y = self.to_device(X, y)
            self.optimizer.zero_grad()
            preds = self.model(X) if hasattr(self.model, "forward") else self.forward(X)
            loss = self.loss_fn(preds, y)
            loss.backward()
            if clip_grad_norm is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad_norm)
            self.optimizer.step()
            total_loss += loss.item() * self._num_samples_in_batch(y)
            n += self._num_samples_in_batch(y)
        return total_loss / max(n, 1)
    
    
    
    

    def _eval_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for batch in loader:
                X, y = self._unpack_batch(batch)
                X, y = self.to_device(X, y)
                preds = self.model(X) if hasattr(self.model, "forward") else self.forward(X)
                loss = self.loss_fn(preds, y)
                total_loss += loss.item() * self._num_samples_in_batch(y)
                n += self._num_samples_in_batch(y)
        return total_loss / max(n, 1)

    def predict(self, loader_or_tensor) -> torch.Tensor:
        self.ensure_built()
        self.model.eval()
    
        def move_to_device(x):
            if isinstance(x, torch.Tensor):
                return x.to(self.device)
            elif isinstance(x, (list, tuple)):
                return type(x)(move_to_device(t) for t in x)
            return x
    
        if isinstance(loader_or_tensor, DataLoader):
            preds_list = []
            with torch.no_grad():
                for batch in loader_or_tensor:
                    X, _ = self._unpack_batch(batch)
    
                    # Move X to GPU/CPU
                    X = move_to_device(X)
    
                    # LSTMOnlyDyn expects single tensor (dynamic part)
                    if isinstance(X, (list, tuple)):
                        X = X[0]
    
                    out = self.model(X)
                    preds_list.append(out.detach().cpu())
            return torch.cat(preds_list, dim=0)
    
        else:
            # Single tensor inference
            x = loader_or_tensor
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, dtype=torch.float32)
    
            x = move_to_device(x)
    
            # If input is list, take first
            if isinstance(x, (list, tuple)):
                x = x[0]
    
            with torch.no_grad():
                out = self.model(x)
            return out.detach().cpu()
        
    def predict_batch(self, batch):
        """
        Run inference on a single DataLoader batch.
        """
        
        self.model.eval()

        with torch.no_grad():
            X, _ = self._unpack_batch(batch)
            X = self.to_device(X)
            preds = self.model(X)

        return preds.detach().cpu().numpy()
    
    
    # MC DROPOUT
    def _enable_dropout(self):
        """Enable dropout layers during inference (for MC Dropout)."""
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.train()
    
    def predict_mc_samples(self, dataloader, n_samples=100):
        """
        Perform multiple stochastic forward passes with dropout enabled.
        Returns all individual predictions.
        
        Output shape:
        (n_samples, N, 1)
        """
    
        self.model.eval()
        self._enable_dropout()   # keep dropout active
    
        all_preds = []
    
        with torch.no_grad():
    
            for _ in range(n_samples):
    
                preds_list = []
    
                for batch in dataloader:

                    X, _ = self._unpack_batch(batch)
                
                    # MULTI-INPUT MODELS
                    if isinstance(X, (tuple, list)):
                
                        X = [self.to_device(x) for x in X]
                
                        out = self.model(*X)
                
                    # SINGLE-INPUT MODELS
                    else:
                
                        X = self.to_device(X)
                
                        out = self.model(X)
                
                    # Handle tuple outputs
                    if isinstance(out, tuple):
                        out = out[0]
                
                    preds_list.append(out.cpu())
    
                # concatenate all batches
                preds = torch.cat(preds_list, dim=0)
    
                # store this MC sample
                all_preds.append(preds)
    
        # shape -> (n_samples, N, 1)
        all_preds = torch.stack(all_preds)

        return all_preds
                
    def predict_mc(self, loader, n_samples=50):
        self.ensure_built()
        
        self.model.eval()
        self._enable_dropout()   # 🔥 THIS is where it's used
    
        all_preds = []
    
        with torch.no_grad():
            for _ in range(n_samples):
                preds_list = []
    
                for batch in loader:
                    X, _ = self._unpack_batch(batch)
                    X = self.to_device(X)
    
                    if isinstance(X, (list, tuple)):
                        X = X[0]
    
                    out = self.model(X)
                    preds_list.append(out.detach().cpu())
    
                preds = torch.cat(preds_list, dim=0)
                all_preds.append(preds)
    
        all_preds = torch.stack(all_preds)
    
        mean = all_preds.mean(dim=0)
        std  = all_preds.std(dim=0)
    
        return mean, std
    

    def _unpack_batch(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """Support different batch shapes: (X,y) or ((x_dyn,x_stat), y).
        Always return (X_combined, y) where X_combined is suitable input to `self.model`.
        Child classes can override to handle special cases (e.g. multiple inputs).
        """
        
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            X, y = batch
            return X, y
        else:
            raise ValueError("Unsupported batch format. Expected (X, y) or ((x_dyn,x_stat), y)")

    def _num_samples_in_batch(self, y: torch.Tensor) -> int:
        try:
            return int(y.size(0))
        except Exception:
            return 1

    # IO (save/load)
    def save(self, path: str) -> None:
        """Save model state + optimizer + config to the given path (file).
        If path ends with '/', a default filename is appended.
        """
        self.ensure_built()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict() if self.optimizer is not None else None,
            "config": self.config,
        }
        torch.save(data, path)

    def load(self, path: str, map_location: Optional[str] = None) -> None:
        """Load model state and optimizer (if present) from disk."""
        self.ensure_built()
        map_loc = map_location or self.device
        try:
            checkpoint = torch.load(path, map_location=map_loc, weights_only=False)
        except TypeError:                       # older torch without weights_only
            checkpoint = torch.load(path, map_location=map_loc)
        self.model.load_state_dict(checkpoint["model_state"])
        # the weights in memory must be the ones on disk
        for name, saved in checkpoint["model_state"].items():
            if not torch.equal(self.model.state_dict()[name].detach().cpu(), saved.detach().cpu()):
                raise RuntimeError(f"Loaded weights differ from the checkpoint ({name}): {path}")
        if checkpoint.get("optimizer_state") is not None and self.optimizer is not None:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer_state"])
            except Exception:
                # optimizer state may be incompatible across different code versions
                print("Warning: failed to load optimizer state. Continuing without it.")
        # restore config if present
        if "config" in checkpoint and checkpoint["config"]:
            self.config.update(checkpoint["config"])

    # convenience wrappers
    def save_json_config(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self.config, fh, indent=2)


# If this file is executed directly it will only print a short usage example.
if __name__ == "__main__":
    print("BaseModel: define a subclass and implement build_model(). Example: LSTMStatDyn.")
