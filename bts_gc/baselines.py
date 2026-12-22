"""
Long-Tailed Evaluation Metrics and Literature Baselines:
  - 3-Layer (2-Hidden-Layer) Nonlinear MLP & Targeted Euclidean Oversamplers (SMOTE, ADASYN, SVM-SMOTE; Awais et al., 2026)
  - FeCAM (Tukey Calibration + Ledoit-Wolf Shrinkage Mahalanobis; Goswami et al., NeurIPS 2023)
"""

from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
from imblearn.over_sampling import SMOTE, ADASYN, SVMSMOTE


def evaluate_longtail(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_counts: Dict[int, int],
    many_thresh: int = 100,
    few_thresh: int = 25,
) -> Dict[str, float]:
    """Computes Macro-F1, Overall Accuracy (OA), Average Accuracy (AA), and Head/Medium/Tail F1 (%)."""
    classes = sorted(train_counts.keys())
    per_cls_f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)

    many_idx = [i for i, c in enumerate(classes) if train_counts[c] >= many_thresh]
    med_idx = [i for i, c in enumerate(classes) if few_thresh <= train_counts[c] < many_thresh]
    few_idx = [i for i, c in enumerate(classes) if train_counts[c] < few_thresh]

    return {
        "macro_f1": float(np.mean(per_cls_f1) * 100.0),
        "oa": float(accuracy_score(y_true, y_pred) * 100.0),
        "aa": float(balanced_accuracy_score(y_true, y_pred) * 100.0),
        "head_f1": float(np.mean(per_cls_f1[many_idx]) * 100.0) if many_idx else float("nan"),
        "med_f1": float(np.mean(per_cls_f1[med_idx]) * 100.0) if med_idx else float("nan"),
        "tail_f1": float(np.mean(per_cls_f1[few_idx]) * 100.0) if few_idx else float("nan"),
    }


class AwaisSmallMLP(nn.Module):
    """3-layer (2-hidden-layer: 256 -> 128 -> C) nonlinear MLP head following Awais et al. (ICPR Workshops 2026)."""

    def __init__(self, input_dim: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_awais_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    sampler_name: str = "none",
    seed: int = 42,
    device: str = "cuda",
) -> np.ndarray:
    """Training-set-only z-score standardization + Euclidean oversampling + 2-layer MLP."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std < 1e-7] = 1.0
    X_tr = (X_train - mean) / std
    X_va = (X_val - mean) / std
    X_te = (X_test - mean) / std

    if sampler_name != "none":
        _, counts = np.unique(y_train, return_counts=True)
        min_cnt = int(counts.min())
        k_nbr = max(1, min(5, min_cnt - 1))
        try:
            if sampler_name == "smote":
                sampler = SMOTE(k_neighbors=k_nbr, random_state=seed)
            elif sampler_name == "adasyn":
                sampler = ADASYN(n_neighbors=k_nbr, random_state=seed)
            elif sampler_name == "svmsmote":
                sampler = SVMSMOTE(k_neighbors=k_nbr, m_neighbors=max(2, min(10, min_cnt)), random_state=seed)
            else:
                raise ValueError(sampler_name)
            X_tr, y_tr = sampler.fit_resample(X_tr, y_train)
        except Exception:
            sampler = SMOTE(k_neighbors=k_nbr, random_state=seed)
            X_tr, y_tr = sampler.fit_resample(X_tr, y_train)
    else:
        y_tr = y_train.copy()

    model = AwaisSmallMLP(X_tr.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    X_tr_t = torch.from_numpy(X_tr).float().to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    X_va_t = torch.from_numpy(X_va).float().to(device)

    best_f1 = -1.0
    best_state = None
    for _ in range(45):
        model.train()
        perm = torch.randperm(len(X_tr_t), device=device)
        for i in range(0, len(X_tr_t), 256):
            idx = perm[i : i + 256]
            opt.zero_grad()
            loss = crit(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_va_t).argmax(dim=1).cpu().numpy()
            vf1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
            if vf1 >= best_f1:
                best_f1 = vf1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X_te).float().to(device)).argmax(dim=1).cpu().numpy()


def run_fecam_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """FeCAM (Goswami et al., NeurIPS 2023): Tukey power transform + Ledoit-Wolf Mahalanobis."""
    shift = X_train.min()
    X_tr = np.power(np.maximum(X_train - shift + 1e-4, 1e-6), 0.5)
    X_te = np.power(np.maximum(X_test - shift + 1e-4, 1e-6), 0.5)
    X_tr /= np.linalg.norm(X_tr, axis=1, keepdims=True) + 1e-12
    X_te /= np.linalg.norm(X_te, axis=1, keepdims=True) + 1e-12

    d = X_tr.shape[1]
    lw_pool = LedoitWolf().fit(X_tr).covariance_
    dists = np.zeros((len(X_te), n_classes), dtype=np.float64)
    for k in range(n_classes):
        Xk = X_tr[y_train == k]
        mu_k = Xk.mean(axis=0)
        if len(Xk) >= 10:
            cov_k = 0.5 * LedoitWolf().fit(Xk).covariance_ + 0.5 * lw_pool + 1e-3 * np.eye(d)
        else:
            cov_k = lw_pool + 1e-3 * np.eye(d)
        std_d = np.sqrt(np.diag(cov_k)) + 1e-8
        cov_norm = cov_k / np.outer(std_d, std_d) + 1e-2 * np.eye(d)
        prec_k = np.linalg.inv(cov_norm)
        diff = X_te - mu_k[None, :]
        dists[:, k] = np.sum((diff @ prec_k) * diff, axis=1)
    return np.argmin(dists, axis=1)
