"""
Section II-C: Validation-Consistent Closed-Form Geodesic MGF (BTS-GC-MGF, Eq. 4)
and Midpoint-Transported Geodesic Resampling (BTS-GC-Sample).
"""

from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .whitener import TemperedSubspaceWhitener
from .geodesic import (
    sphere_log_map,
    sphere_exp_map,
    givens_transport_batch,
    build_geodesic_covariances,
)


class CosineResidualHead(nn.Module):
    """
    Single linear cosine classifier (q = 0 default for strict architectural parity;
    optional rank-q residual adapter isolated for Stage S8 ablation).
    """

    def __init__(
        self,
        dim: int,
        n_classes: int,
        prototypes: Optional[np.ndarray] = None,
        rank: int = 0,
        scale: float = 16.0,
    ):
        super().__init__()
        self.rank = rank
        if rank > 0:
            self.down = nn.Linear(dim, rank, bias=False)
            self.up = nn.Linear(rank, dim, bias=False)
            nn.init.zeros_(self.up.weight)
        self.weight = nn.Parameter(torch.empty(n_classes, dim))
        if prototypes is not None:
            self.weight.data.copy_(torch.from_numpy(prototypes).float())
        else:
            nn.init.xavier_uniform_(self.weight)
        self.scale = scale

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.rank > 0:
            return F.normalize(x + 0.2 * self.up(F.gelu(self.down(x))), dim=-1)
        return F.normalize(x, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        w = F.normalize(self.weight, dim=-1)
        return self.scale * (z @ w.T)


def fit_single_bts_mgf(
    S_tr: np.ndarray,
    y_tr: np.ndarray,
    S_va: np.ndarray,
    y_va: np.ndarray,
    prototypes: np.ndarray,
    covs: Optional[np.ndarray],
    n_classes: int,
    rho: float,
    lam_m: float = 0.12,
    residual_rank: int = 0,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[CosineResidualHead, float]:
    """Fits closed-form Geodesic MGF classifier under batch tempering exponent rho in {0, 1} (Eq. 4)."""
    torch.manual_seed(seed)
    counts = np.array([max(1, int((y_tr == c).sum())) for c in range(n_classes)], dtype=np.float32)
    log_prior = torch.from_numpy(np.log(counts / counts.sum() + 1e-12)).float().to(device)
    eff_rank = min(residual_rank, max(0, S_tr.shape[1] // 4))
    head = CosineResidualHead(S_tr.shape[1], n_classes, prototypes=prototypes, rank=eff_rank, scale=16.0).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)

    Xt = torch.from_numpy(S_tr).float().to(device)
    yt = torch.from_numpy(y_tr).long().to(device)
    Xv = torch.from_numpy(S_va).float().to(device)
    covs_t = torch.from_numpy(covs).float().to(device) if covs is not None else None

    if rho >= 0.99:
        best_vf1, best_st = -1.0, None
        for ep in range(42):
            head.train()
            ramp = min(1.0, (ep + 1) / 10.0)
            perm = torch.randperm(len(Xt), device=device)
            for i in range(0, len(Xt), 256):
                idx = perm[i : i + 256]
                opt.zero_grad()
                logits = head(Xt[idx]) + log_prior[None, :]
                if covs_t is not None and lam_m > 0:
                    wn = F.normalize(head.weight, dim=-1)
                    diff = wn[None, :, :] - wn[yt[idx]][:, None, :]
                    quad = torch.einsum("bcd,bde,bce->bc", diff, covs_t[yt[idx]], diff)
                    logits = logits + (0.5 * ramp * lam_m * (head.scale ** 2)) * quad
                loss = F.cross_entropy(logits, yt[idx])
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                vf1 = f1_score(y_va, head(Xv).argmax(1).cpu().numpy(), average="macro", zero_division=0)
                if vf1 >= best_vf1:
                    best_vf1 = vf1
                    best_st = {k: v.detach().clone() for k, v in head.state_dict().items()}
    else:
        cls_p = counts ** rho
        cls_p /= cls_p.sum()
        sw = torch.from_numpy(cls_p[y_tr] / counts[y_tr]).double()
        eff_off = rho * log_prior
        gen = torch.Generator().manual_seed(seed)
        steps_ep = max(6, min(14, int(np.ceil(len(Xt) / 128.0))))
        best_vf1, best_st = -1.0, None
        for ep in range(40):
            head.train()
            ramp = min(1.0, (ep + 1) / 10.0)
            for _ in range(steps_ep):
                idx = torch.multinomial(sw, min(256, len(Xt)), replacement=True, generator=gen).to(device)
                opt.zero_grad()
                logits = head(Xt[idx]) + eff_off[None, :]
                if covs_t is not None and lam_m > 0:
                    wn = F.normalize(head.weight, dim=-1)
                    diff = wn[None, :, :] - wn[yt[idx]][:, None, :]
                    quad = torch.einsum("bcd,bde,bce->bc", diff, covs_t[yt[idx]], diff)
                    logits = logits + (0.5 * ramp * lam_m * (head.scale ** 2)) * quad
                loss = F.cross_entropy(logits, yt[idx])
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                vf1 = f1_score(y_va, head(Xv).argmax(1).cpu().numpy(), average="macro", zero_division=0)
                if vf1 >= best_vf1:
                    best_vf1 = vf1
                    best_st = {k: v.detach().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_st)
    head.eval()
    return head, float(best_vf1)


def run_bts_gc_valselect(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    mode: str = "mgf",  # 'mgf' | 'sample'
    residual_rank: int = 0,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[np.ndarray, float]:
    """
    Main BTS-GC entry point (BTS-GC-MGF and BTS-GC-Sample).
    Selects discrete regime (gamma, rho) in {0.70, 1.00} x {0, 1} strictly via held-out
    validation Macro-F1 without test-set access.
    """
    counts = np.array([max(1, int((y_tr == c).sum())) for c in range(n_classes)], dtype=np.float32)
    head_cut = max(15, int(np.percentile(counts, 55)))

    best_vf1 = -1.0
    best_preds = None
    chosen_g = 0.70

    for g in [0.70, 1.00]:
        w = TemperedSubspaceWhitener(
            r_max=384, gamma=g, shrink=0.06, beta_nuis=0.20, barycenter_origin=True, use_deconf=True
        ).fit(X_tr, y_tr, Z_tr)
        S_tr, S_va, S_te = w.transform(X_tr), w.transform(X_va), w.transform(X_te)
        protos, covs, _ = build_geodesic_covariances(
            S_tr, y_tr, n_classes=n_classes, head_min_count=head_cut, orthogonal_proj=True
        )

        if mode == "mgf":
            for rho in [0.0, 1.0]:
                head, vf1 = fit_single_bts_mgf(
                    S_tr, y_tr, S_va, y_va, protos, covs, n_classes,
                    rho=rho, lam_m=0.12, residual_rank=residual_rank, seed=seed, device=device,
                )
                if vf1 > best_vf1:
                    best_vf1 = vf1
                    chosen_g = g
                    with torch.no_grad():
                        best_preds = head(torch.from_numpy(S_te).float().to(device)).argmax(1).cpu().numpy()
        elif mode == "sample":
            for mult in [0.35, 1.0]:
                target_cnt = max(int(counts.max() * mult), int(np.median(counts)))
                sX, sy = [S_tr], [y_tr]
                rng = np.random.default_rng(seed)
                for k in range(n_classes):
                    n_need = target_cnt - int(counts[k])
                    if n_need <= 0:
                        continue
                    ev, evec = np.linalg.eigh(covs[k].astype(np.float64))
                    ev = np.maximum(ev, 0.0)
                    V_p = (rng.standard_normal((n_need, S_tr.shape[1])) * np.sqrt(ev)[None, :]) @ evec.T
                    Xk = S_tr[y_tr == k].astype(np.float64)
                    anc = Xk[rng.integers(0, len(Xk), size=n_need)]
                    mid = sphere_exp_map(protos[k], 0.5 * sphere_log_map(protos[k], anc))
                    U_m = 0.55 * givens_transport_batch(protos[k], mid, V_p)
                    un = np.linalg.norm(U_m, axis=1, keepdims=True)
                    Xs = np.cos(un) * mid + np.where(un > 1e-8, np.sin(un) / np.maximum(un, 1e-12) * U_m, U_m)
                    sX.append(Xs.astype(np.float32))
                    sy.append(np.full(n_need, k, dtype=y_tr.dtype))
                X_aug = np.vstack(sX)
                y_aug = np.concatenate(sy)
                aug_cnts = np.array([max(1, int((y_aug == c).sum())) for c in range(n_classes)], dtype=np.float32)
                res_off = torch.from_numpy(np.log(aug_cnts / aug_cnts.sum() + 1e-12)).float().to(device)

                torch.manual_seed(seed)
                eff_rank = min(residual_rank, max(0, S_tr.shape[1] // 4))
                head = CosineResidualHead(S_tr.shape[1], n_classes, prototypes=protos, rank=eff_rank, scale=16.0).to(device)
                opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)
                Xt = torch.from_numpy(X_aug).float().to(device)
                yt = torch.from_numpy(y_aug).long().to(device)
                Xv = torch.from_numpy(S_va).float().to(device)
                b_vf, b_st = -1.0, None
                for ep in range(38):
                    head.train()
                    perm = torch.randperm(len(Xt), device=device)
                    for i in range(0, len(Xt), 256):
                        idx = perm[i : i + 256]
                        opt.zero_grad()
                        loss = F.cross_entropy(head(Xt[idx]) + res_off[None, :], yt[idx])
                        loss.backward()
                        opt.step()
                    head.eval()
                    with torch.no_grad():
                        vf = f1_score(y_va, head(Xv).argmax(1).cpu().numpy(), average="macro", zero_division=0)
                        if vf >= b_vf:
                            b_vf = vf
                            b_st = {k: v.detach().clone() for k, v in head.state_dict().items()}
                if b_vf > best_vf1:
                    best_vf1 = b_vf
                    chosen_g = g
                    head.load_state_dict(b_st)
                    head.eval()
                    with torch.no_grad():
                        best_preds = head(torch.from_numpy(S_te).float().to(device)).argmax(1).cpu().numpy()
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    return best_preds, chosen_g


def run_ts_bogc(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_tr: Optional[np.ndarray],
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    r_max: Optional[int] = 384,
    gamma: float = 0.70,
    barycenter_origin: bool = True,
    use_deconf: bool = True,
    orth_proj: bool = True,
    mode: str = "la_only",
    residual_rank: int = 0,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Configurable fixed-regime spherical runner used for controlled ablations & spherical baselines."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    whitener = TemperedSubspaceWhitener(
        r_max=r_max,
        gamma=gamma,
        shrink=0.06,
        beta_nuis=0.20,
        barycenter_origin=barycenter_origin,
        use_deconf=use_deconf,
    ).fit(X_tr, y_tr, Z_tr)
    S_tr, S_va, S_te = whitener.transform(X_tr), whitener.transform(X_va), whitener.transform(X_te)

    counts = np.array([max(1, int((y_tr == c).sum())) for c in range(n_classes)], dtype=np.float32)
    log_prior = np.log(counts / counts.sum() + 1e-12)
    head_cut = max(15, int(np.percentile(counts, 55)))

    prototypes, covs, diag = build_geodesic_covariances(
        S_tr, y_tr, n_classes=n_classes, head_min_count=head_cut, orthogonal_proj=orth_proj
    )
    diag["subspace_rank"] = whitener.rank_

    eff_rank = min(residual_rank, max(0, S_tr.shape[1] // 4))
    head = CosineResidualHead(S_tr.shape[1], n_classes, prototypes=prototypes, rank=eff_rank, scale=16.0).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)
    Xv = torch.from_numpy(S_va).float().to(device)

    if mode == "la_only":
        Xt = torch.from_numpy(S_tr).float().to(device)
        yt = torch.from_numpy(y_tr).long().to(device)
        offset = torch.from_numpy(log_prior).float().to(device)
        best_f1, best_st = -1.0, None
        for ep in range(45):
            head.train()
            perm = torch.randperm(len(Xt), device=device)
            for i in range(0, len(Xt), 256):
                idx = perm[i : i + 256]
                opt.zero_grad()
                loss = F.cross_entropy(head(Xt[idx]) + offset[None, :], yt[idx])
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                vf1 = f1_score(y_va, head(Xv).argmax(1).cpu().numpy(), average="macro", zero_division=0)
                if vf1 >= best_f1:
                    best_f1 = vf1
                    best_st = {k: v.detach().clone() for k, v in head.state_dict().items()}
    elif mode == "exact_sample":
        target_cnt = int(counts.max())
        sX, sy = [S_tr], [y_tr]
        rng = np.random.default_rng(seed)
        for k in range(n_classes):
            n_need = target_cnt - int(counts[k])
            if n_need <= 0:
                continue
            ev, evec = np.linalg.eigh(covs[k].astype(np.float64))
            ev = np.maximum(ev, 0.0)
            V_proto = (rng.standard_normal((n_need, S_tr.shape[1])) * np.sqrt(ev)[None, :]) @ evec.T
            Xk = S_tr[y_tr == k].astype(np.float64)
            anc = Xk[rng.integers(0, len(Xk), size=n_need)]
            mid_pts = sphere_exp_map(prototypes[k], 0.5 * sphere_log_map(prototypes[k], anc))
            U_mid = 0.48 * givens_transport_batch(prototypes[k], mid_pts, V_proto)
            unorm = np.linalg.norm(U_mid, axis=1, keepdims=True)
            X_syn = np.cos(unorm) * mid_pts + np.where(
                unorm > 1e-8, np.sin(unorm) / np.maximum(unorm, 1e-12) * U_mid, U_mid
            )
            sX.append(X_syn.astype(np.float32))
            sy.append(np.full(n_need, k, dtype=y_tr.dtype))
        Xt = torch.from_numpy(np.vstack(sX)).float().to(device)
        yt = torch.from_numpy(np.concatenate(sy)).long().to(device)
        best_f1, best_st = -1.0, None
        for ep in range(42):
            head.train()
            perm = torch.randperm(len(Xt), device=device)
            for i in range(0, len(Xt), 256):
                idx = perm[i : i + 256]
                opt.zero_grad()
                loss = F.cross_entropy(head(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                vf1 = f1_score(y_va, head(Xv).argmax(1).cpu().numpy(), average="macro", zero_division=0)
                if vf1 >= best_f1:
                    best_f1 = vf1
                    best_st = {k: v.detach().clone() for k, v in head.state_dict().items()}
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    head.load_state_dict(best_st)
    head.eval()
    with torch.no_grad():
        preds = head(torch.from_numpy(S_te).float().to(device)).argmax(1).cpu().numpy()
    return preds, diag
