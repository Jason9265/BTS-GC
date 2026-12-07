"""
VRAM-Safe (< 3.5 GB) Frozen RSFM Feature & Zero-Cost Physical Observable Extractors:
  - Backbones: DOFA-Base (768D), DOFA-Large (1024D), SSL4EO-S1-MoCo (2048D),
    DeCUR-SAR (2048D), HyperFree-Base (768D).
  - Datasets: OpenSARShip (Dual-Pol VV+VH), MSTAR (SOC & EOC-1 30 deg),
    Indian Pines, PaviaU.

All paths are portable and configured via arguments or environment variables:
  BTS_GC_DATA_DIR, BTS_GC_MODELS_DIR, BTS_GC_REFS_DIR.
"""

import gc
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.io as sio
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

REPO_ROOT = Path(__file__).resolve().parents[1]

MSTAR_SN_MAP = {
    "b01": 0, "9563": 1, "9566": 1, "c21": 1, "E-71": 2,
    "k10yt7532": 3, "c71": 4, "92v13015": 5, "A51": 6,
    "132": 7, "812": 7, "s7": 7, "A04": 7, "A05": 7, "A07": 7, "A10": 7,
    "A32": 7, "A62": 7, "A63": 7, "A64": 7, "E12": 8, "d08": 9,
}

OPENSARSHIP_CLASSES = [
    ("Cargo", 1000),
    ("Tanker", 600),
    ("Fishing", 202),
    ("Dredging or underwater ops", 182),
    ("Tug", 150),
    ("Passenger", 85),
    ("Law Enforcement", 37),
    ("Pilot Vessel", 27),
]


def default_data_dir() -> Path:
    return Path(os.environ.get("BTS_GC_DATA_DIR", str(REPO_ROOT / "data")))


def default_models_dir() -> Path:
    return Path(os.environ.get("BTS_GC_MODELS_DIR", str(REPO_ROOT / "checkpoints")))


def default_refs_dir() -> Path:
    return Path(os.environ.get("BTS_GC_REFS_DIR", str(REPO_ROOT / "third_party")))


def load_hsi_cube(dataset_name: str, data_dir: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads calibrated HSI reflectance cube, ground-truth map, and sensor wavelengths (um)."""
    hsi_dir = (data_dir or default_data_dir()) / "hsi"
    if dataset_name == "indian_pines":
        d_mat = sio.loadmat(hsi_dir / "Indian_pines_corrected.mat")
        g_mat = sio.loadmat(hsi_dir / "Indian_pines_gt.mat")
        cube = next(v for k, v in d_mat.items() if not k.startswith("__")).astype(np.float32)
        gt = next(v for k, v in g_mat.items() if not k.startswith("__")).astype(np.int64)
        waves = np.linspace(0.40, 2.45, cube.shape[2], dtype=np.float32)
    elif dataset_name == "paviau":
        d_mat = sio.loadmat(hsi_dir / "PaviaU.mat")
        g_mat = sio.loadmat(hsi_dir / "PaviaU_gt.mat")
        cube = next(v for k, v in d_mat.items() if not k.startswith("__")).astype(np.float32)
        gt = next(v for k, v in g_mat.items() if not k.startswith("__")).astype(np.int64)
        waves = np.linspace(0.43, 0.86, cube.shape[2], dtype=np.float32)
    else:
        raise ValueError(f"Unknown HSI dataset: {dataset_name}")
    return cube, gt, waves


def get_hsi_coords(dataset_name: str, data_dir: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray]:
    _, gt, _ = load_hsi_cube(dataset_name, data_dir=data_dir)
    rows, cols = np.where(gt > 0)
    labels = gt[rows, cols] - 1
    if dataset_name == "paviau":
        rng = np.random.default_rng(42)
        keep = []
        for c in np.unique(labels):
            ci = np.where(labels == c)[0]
            if len(ci) > 800:
                ci = rng.choice(ci, size=800, replace=False)
            keep.append(np.sort(ci))
        keep = np.concatenate(keep)
        rows, cols = rows[keep], cols[keep]
    return rows, cols


def read_mstar_chip(path: str, crop_size: int = 128) -> Tuple[np.ndarray, int, float, np.ndarray]:
    """Reads Phoenix-header MSTAR SAR complex chip and extracts 4 physical clutter/scale observables."""
    with open(path, "rb") as f:
        header = {}
        for raw_line in f:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or "PhoenixHeaderVer" in line:
                continue
            if "EndofPhoenixHeader" in line:
                break
            if "=" in line:
                k, v = line.split("=", 1)
                header[k.strip()] = v.strip()
        raw = np.fromfile(f, dtype=">f4")

    h = int(header["NumberOfRows"])
    w = int(header["NumberOfColumns"])
    arr = raw.reshape(-1, h, w).astype(np.float32)
    mag = arr[0]

    if h >= crop_size and w >= crop_size:
        y0, x0 = (h - crop_size) // 2, (w - crop_size) // 2
        mag_c = mag[y0 : y0 + crop_size, x0 : x0 + crop_size]
    else:
        mag_c = np.zeros((crop_size, crop_size), dtype=np.float32)
        ph, pw = min(h, crop_size), min(w, crop_size)
        mag_c[:ph, :pw] = mag[:ph, :pw]

    border_mask = np.ones_like(mag_c, dtype=bool)
    border_mask[24:-24, 24:-24] = False
    clutter_vals = mag_c[border_mask]
    clutter_mean = float(clutter_vals.mean() + 1e-6)
    clutter_cv = float(clutter_vals.std() / clutter_mean)
    thresh = clutter_mean + 3.0 * float(clutter_vals.std())
    scale_ratio = float((mag_c > thresh).mean())
    scr_db = float(20.0 * np.log10((np.percentile(mag_c, 99.5) + 1e-6) / clutter_mean))
    az_str = header.get("TargetAz", "0").split()[0].replace(";", "")
    try:
        az_deg = float(az_str)
    except ValueError:
        az_deg = 0.0
    z_phys = np.array([clutter_mean, clutter_cv, scr_db, scale_ratio], dtype=np.float32)

    sn = header["TargetSerNum"].strip()
    cls_id = MSTAR_SN_MAP.get(sn, -1)

    log_mag = np.log1p(np.maximum(mag_c, 0.0) * 10.0)
    p99 = np.percentile(log_mag, 99.5) + 1e-6
    img_norm = np.clip(log_mag / p99, 0.0, 1.0)
    return img_norm, cls_id, az_deg, z_phys


def load_opensarship_dualpol_pool(
    data_dir: Optional[Path] = None, canvas_size: int = 128
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads dual-pol (VV+VH) Sentinel-1 OpenSARShip chips on constant-GSD 128x128 canvases."""
    root = (data_dir or default_data_dir()) / "opensarship" / "OpenSARShip"
    rng = np.random.default_rng(42)
    chips, labels, z_phys = [], [], []

    for cid, (cname, max_keep) in enumerate(OPENSARSHIP_CLASSES):
        cdir = root / cname
        vv_files = sorted(cdir.glob("*_vv.jpg"))
        if len(vv_files) > max_keep:
            idx = np.sort(rng.choice(len(vv_files), size=max_keep, replace=False))
            vv_files = [vv_files[i] for i in idx]

        for vvp in vv_files:
            vhp = Path(str(vvp).replace("_vv.jpg", "_vh.jpg"))
            if not vhp.exists():
                continue
            vv = np.array(Image.open(vvp), dtype=np.float32) / 255.0
            vh = np.array(Image.open(vhp), dtype=np.float32) / 255.0
            if vv.ndim == 3:
                vv = vv[:, :, 0]
            if vh.ndim == 3:
                vh = vh[:, :, 0]

            h0, w0 = vv.shape
            b_sz = max(2, min(8, min(h0, w0) // 5))
            bmask = np.ones((h0, w0), dtype=bool)
            bmask[b_sz : h0 - b_sz, b_sz : w0 - b_sz] = False
            c_vals = vv[bmask] if bmask.sum() >= 4 else vv.ravel()
            c_mean = float(c_vals.mean() + 1e-5)
            c_cv = float(c_vals.std() / c_mean)
            pcr = float(np.percentile(vv, 99.0) / c_mean)
            xpol = float((vh.mean() + 1e-5) / (vv.mean() + 1e-5))
            z_phys.append([c_mean, c_cv, pcr, xpol])

            def _fit_canvas(arr: np.ndarray) -> np.ndarray:
                h, w = arr.shape
                if h > canvas_size:
                    s0 = (h - canvas_size) // 2
                    arr = arr[s0 : s0 + canvas_size, :]
                    h = canvas_size
                if w > canvas_size:
                    s1 = (w - canvas_size) // 2
                    arr = arr[:, s1 : s1 + canvas_size]
                    w = canvas_size
                ph0 = (canvas_size - h) // 2
                ph1 = canvas_size - h - ph0
                pw0 = (canvas_size - w) // 2
                pw1 = canvas_size - w - pw0
                return np.pad(arr, ((ph0, ph1), (pw0, pw1)), mode="reflect")

            chips.append(np.stack([_fit_canvas(vv), _fit_canvas(vh)], axis=0))
            labels.append(cid)

    return (
        np.stack(chips, axis=0).astype(np.float32),
        np.array(labels, dtype=np.int64),
        np.array(z_phys, dtype=np.float32),
    )


def load_sar_resnet_backbone(
    kind: str, models_dir: Optional[Path] = None, device: str = "cuda"
) -> nn.Module:
    mdir = models_dir or default_models_dir()
    fname = (
        "resnet50_sentinel1_all_moco-906e4356.pth"
        if kind == "ssl4eo_s1"
        else "rn50_ssl4eo-s12_sar_decur_ep100-f0e69ba2.pth"
    )
    ckpt = mdir / fname
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        for k in ("state_dict", "model", " encoder"):
            if k in raw and isinstance(raw[k], dict):
                raw = raw[k]
                break
    clean_sd = {}
    for k, v in raw.items():
        nk = k
        for pref in ("module.", "encoder_q.", "backbone.", "encoder."):
            if nk.startswith(pref):
                nk = nk[len(pref) :]
        if nk.startswith(("fc.", "head.", "projector.")):
            continue
        clean_sd[nk] = v

    in_ch = clean_sd["conv1.weight"].shape[1] if "conv1.weight" in clean_sd else 2
    model = timm.create_model("resnet50", pretrained=False, in_chans=in_ch, num_classes=0)
    model.load_state_dict(clean_sd, strict=False)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False
    return model


def load_dofa_variant(
    size: str = "base",
    models_dir: Optional[Path] = None,
    refs_dir: Optional[Path] = None,
    device: str = "cuda",
) -> nn.Module:
    rdir = refs_dir or default_refs_dir()
    dofa_repo = rdir / "DOFA"
    if dofa_repo.exists() and str(dofa_repo) not in sys.path:
        sys.path.insert(0, str(dofa_repo))
    from dofa_v1 import vit_base_patch16, vit_large_patch16

    mdir = models_dir or default_models_dir()
    if size == "base":
        ckpt = mdir / "DOFA_ViT_base_e100.pth"
        model = vit_base_patch16(global_pool=True)
    elif size == "large":
        ckpt = mdir / "DOFA_ViT_large_e100.pth"
        model = vit_large_patch16(global_pool=True)
    else:
        raise ValueError(size)

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd, strict=False)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False
    return model


def load_hyperfree_base(
    models_dir: Optional[Path] = None,
    refs_dir: Optional[Path] = None,
    device: str = "cuda",
) -> nn.Module:
    rdir = refs_dir or default_refs_dir()
    hf_repo = rdir / "HyperFree"
    if hf_repo.exists() and str(hf_repo) not in sys.path:
        sys.path.insert(0, str(hf_repo))
    from HyperFree.build_HyperFree import build_HyperFree_vit_b

    ckpt = (models_dir or default_models_dir()) / "HyperFree-b.pth"
    model = build_HyperFree_vit_b(
        checkpoint=str(ckpt),
        image_size=256,
        encoder_global_attn_indexes=-1,
        merge_indexs=None,
    )
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False
    return model
