"""
Section II-A: Barycenter-Tempered Intra-Class Wiener Subspace Whitening (Eq. 1)
and Singular-Value Spectrum Anisotropy Diagnostics.
"""

from typing import Dict, Optional
import numpy as np


def anisotropy_diagnostics(X: np.ndarray) -> Dict[str, float]:
    """Quantifies singular-value spectrum collapse and participation effective rank."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    eig = s ** 2
    eig_ratio = eig / (eig.sum() + 1e-12)
    k10 = max(1, int(0.10 * len(eig)))
    eff_rank = float((eig.sum() ** 2) / (np.sum(eig ** 2) + 1e-12))
    return {
        "top1_var_pct": float(eig_ratio[0] * 100.0),
        "top10pct_var_pct": float(eig_ratio[:k10].sum() * 100.0),
        "effective_dim": eff_rank,
        "ambient_dim": int(X.shape[1]),
        "cond_top50": float(eig[0] / (eig[min(49, len(eig) - 1)] + 1e-12)),
    }


class TemperedSubspaceWhitener:
    """
    Barycenter-Tempered Thin-SVD Intra-Class Wiener Subspace Whitener (Section II-A, Eq. 1).

    Maps R^D -> S^{r-1} in O(N^2 D) time:
      - Anchors spherical origin at unbiased class-balanced prototype barycenter
        \\bar{x}_{bal} = (1/C) \\sum_{c=1}^C \\bar{x}_c when barycenter_origin=True,
        resolving head-biased pole collapse under Pareto imbalance and sensor shifts.
      - Incorporates intra-class nuisance covariance \\beta_{nuis} \\Sigma_{nuis} estimated
        from training-only physical observables Z_phys without erasing inter-class scale.
      - Retains top r = min(rank(M), r_max) positive-variance signal axes via thin SVD
        with tempered power scaling (\\lambda_{1:r} + s \\bar{\\lambda})^{-\\gamma/2}.
    """

    def __init__(
        self,
        r_max: Optional[int] = 384,
        gamma: float = 0.70,
        shrink: float = 0.06,
        beta_nuis: float = 0.20,
        barycenter_origin: bool = True,
        use_deconf: bool = True,
    ):
        self.r_max = r_max
        self.gamma = gamma
        self.shrink = shrink
        self.beta_nuis = beta_nuis
        self.barycenter_origin = barycenter_origin
        self.use_deconf = use_deconf
        self.origin_: Optional[np.ndarray] = None
        self.W_sub_: Optional[np.ndarray] = None
        self.rank_: int = 0

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        Z_phys: Optional[np.ndarray] = None,
    ) -> "TemperedSubspaceWhitener":
        X64 = X.astype(np.float64)
        n, d = X64.shape
        if self.barycenter_origin and y is not None:
            cls_means = [X64[y == c].mean(axis=0) for c in np.unique(y) if (y == c).sum() > 0]
            self.origin_ = np.mean(cls_means, axis=0, keepdims=True)
        else:
            self.origin_ = X64.mean(axis=0, keepdims=True)

        Xc = X64 - X64.mean(axis=0, keepdims=True)
        blocks = [np.sqrt((1.0 - self.shrink) / max(n - 1, 1)) * Xc]

        if self.use_deconf and y is not None and Z_phys is not None and self.beta_nuis > 0:
            R = np.zeros_like(Xc)
            Z = Z_phys.astype(np.float64)
            dZ = np.zeros_like(Z)
            for c in np.unique(y):
                idx = y == c
                if idx.sum() > 1:
                    R[idx] = X64[idx] - X64[idx].mean(axis=0, keepdims=True)
                    dZ[idx] = Z[idx] - Z[idx].mean(axis=0, keepdims=True)
            dZ_n = dZ / (dZ.std(axis=0, keepdims=True) + 1e-8)
            B_in = np.linalg.solve(dZ_n.T @ dZ_n + 1.0 * np.eye(dZ_n.shape[1]), dZ_n.T @ R)
            R_nuis = dZ_n @ B_in
            blocks.append(np.sqrt(self.beta_nuis / max(n - 1, 1)) * R_nuis)

        M = np.vstack(blocks)
        _, s_vals, Vt = np.linalg.svd(M, full_matrices=False)
        eigvals = s_vals ** 2

        if self.r_max is None:
            cov_full = (Vt.T * eigvals) @ Vt
            tr_m = float(np.sum(eigvals) / d)
            cov_reg = cov_full + self.shrink * tr_m * np.eye(d)
            ev, evec = np.linalg.eigh(cov_reg)
            ev = np.maximum(ev, 1e-7)
            self.W_sub_ = (evec * (ev ** (-0.5 * self.gamma))) @ evec.T
            self.rank_ = d
        else:
            r = min(len(eigvals), self.r_max)
            V_r = Vt[:r, :].T
            lam_r = eigvals[:r]
            tr_m = float(np.mean(lam_r))
            scale_r = (
                (lam_r + self.shrink * tr_m) ** (-0.5 * self.gamma)
                if self.gamma > 0
                else np.ones_like(lam_r)
            )
            self.W_sub_ = V_r * scale_r[None, :]
            self.rank_ = r
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X.astype(np.float64) - self.origin_) @ self.W_sub_
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
        return Z.astype(np.float32)
