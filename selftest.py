"""Smoke test: train and predict with every registered model on random data."""
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from QuestDL.config import CONFIG
from QuestDL.processing.initiate_model import MODEL_REGISTRY, initiate_model
from QuestDL.processing.windows import predict_loader


class _Fake(Dataset):
    """Same item format as the real window dataset: ((x_dyn, x_stat), y)."""

    def __init__(self, n, window, n_dyn, n_stat):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, window, n_dyn, generator=g)
        self.s = torch.randn(n, n_stat, generator=g)
        self.y = torch.randn(n, 1, generator=g)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (self.x[i], self.s[i]), self.y[i]


def check_models(models=None, n_dyn=16, n_stat=12, window=60, n=96, batch=32, hidden=16):
    names = list(models or MODEL_REGISTRY)
    train = DataLoader(_Fake(n, window, n_dyn, n_stat), batch_size=batch, shuffle=True)
    val = DataLoader(_Fake(n // 2, window, n_dyn, n_stat), batch_size=batch)
    keys = ["d_model", "nhead", "num_layers", "dim_feedforward", "dropout", "learning_rate",
            "weight_decay", "lr_scheduler", "lr_patience", "initial_forget_bias", "tcn_kernel", "tcn_levels"]
    print(f"\n{'model':<16}{'params':>10}{'train+val':>11}   result")
    print("─" * 60)
    ok = True
    for name in names:
        try:
            hp = {k: CONFIG[k] for k in keys}
            hp.update(hidden_size=hidden, hidden_dim=hidden, loss="MSE", progress_bar=False,
                      early_stopping_patience=None)
            torch.manual_seed(0)
            m = initiate_model(name, hp, {"n_dyn": n_dyn, "n_stat": n_stat})
            t0 = time.time()
            hist = m.fit(train, val, n_epochs=1, checkpoint_path=None, print_every=10 ** 9)
            dt = time.time() - t0
            pred = predict_loader(m, val)
            assert pred.shape == (n // 2,), f"prediction shape {pred.shape}"
            assert np.isfinite(pred).all(), "non-finite predictions"
            assert np.isfinite(hist["history"]["train_loss"][0]), "non-finite loss"
            print(f"{name:<16}{m.count_parameters():>10,}{dt:>10.1f}s   OK")
        except Exception as exc:
            ok = False
            print(f"{name:<16}{'-':>10}{'-':>11}   FAILED: {type(exc).__name__}: {str(exc)[:70]}")
    print("─" * 60)
    print("all models OK" if ok else "some models failed - see above")
    return ok
