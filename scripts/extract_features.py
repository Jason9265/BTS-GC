"""
Extracts Frozen RSFM Embeddings (X) and Zero-Cost Training Physical Observables (Z)
across all 5 backbones and 5 benchmarks into ./cache/*.npz (< 3.5 GB peak VRAM).
"""

import argparse
import gc
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bts_gc.extractors import (
    load_hsi_cube,
    read_mstar_chip,
    load_opensarship_dualpol_pool,
    load_sar_resnet_backbone,
    load_dofa_variant,
    load_hyperfree_base,
)


def parse_mstar_split(data_dir: Path, setting: str) -> Tuple[np.ndarray, ...]:
    if setting == "soc":
        root = data_dir / "mstar" / "dataset" / "soc" / "raw"
        cls_remap = None
    elif setting == "eoc1":
        root = data_dir / "mstar" / "dataset" / "eoc-1-t72-a64" / "raw"
        cls_remap = {0: 0, 2: 1, 7: 2, 9: 3}
    else:
        raise ValueError(setting)

    all_files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() not in (".py", ".ok", ".md")]
    tr_i, tr_y, tr_z, te_i, te_y, te_z = [], [], [], [], [], []
    for p in sorted(all_files):
        plow = str(p).lower()
        try:
            img, cid, _, zp = read_mstar_chip(str(p))
        except Exception:
            continue
        if cls_remap is not None:
            if cid not in cls_remap:
                continue
            cid = cls_remap[cid]
        elif cid < 0:
            continue
        if "\\test\\" in plow or "/test/" in plow:
            te_i.append(img); te_y.append(cid); te_z.append(zp)
        elif "\\train\\" in plow or "/train/" in plow:
            tr_i.append(img); tr_y.append(cid); tr_z.append(zp)

    return (
        np.stack(tr_i, axis=0), np.array(tr_y, dtype=np.int64), np.stack(tr_z, axis=0),
        np.stack(te_i, axis=0), np.array(te_y, dtype=np.int64), np.stack(te_z, axis=0),
    )


def extract_opensarship(backbone: str, data_dir: Path, models_dir: Path, refs_dir: Path, cache_dir: Path, device: str):
    out_file = cache_dir / f"sar_opensarship_{backbone}.npz"
    if out_file.exists():
        print(f"[SKIP] {out_file.name} already exists.")
        return
    chips, labels, z_phys = load_opensarship_dualpol_pool(data_dir=data_dir, canvas_size=128)
    if backbone in ("dofa_base", "dofa_large"):
        model = load_dofa_variant(backbone.split("_")[1], models_dir=models_dir, refs_dir=refs_dir, device=device)
        fwd = lambda b224: model.forward_features(b224, [3.75, 3.75])
    else:
        model = load_sar_resnet_backbone(backbone, models_dir=models_dir, device=device)
        fwd = lambda b224: model(b224)

    outs = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        for i in range(0, len(chips), 48):
            b = torch.from_numpy(chips[i : i + 48]).to(device)
            b224 = F.interpolate(b, size=(224, 224), mode="bilinear", align_corners=False)
            outs.append(fwd(b224).float().cpu().numpy())
    del model
    torch.cuda.empty_cache()
    gc.collect()
    np.savez_compressed(out_file, X=np.vstack(outs).astype(np.float32), y=labels, Z=z_phys)
    print(f"[SAVED] {out_file.name}")


def extract_mstar(setting: str, backbone: str, data_dir: Path, models_dir: Path, refs_dir: Path, cache_dir: Path, device: str):
    out_file = cache_dir / f"sar_{setting}_{backbone}.npz"
    if out_file.exists():
        print(f"[SKIP] {out_file.name} already exists.")
        return
    tr_img, tr_y, tr_z, te_img, te_y, te_z = parse_mstar_split(data_dir, setting)
    if backbone in ("dofa_base", "dofa_large"):
        model = load_dofa_variant(backbone.split("_")[1], models_dir=models_dir, refs_dir=refs_dir, device=device)
        in_ch = 2
        fwd = lambda b224: model.forward_features(b224, [3.75, 3.75])
    else:
        model = load_sar_resnet_backbone(backbone, models_dir=models_dir, device=device)
        in_ch = model.conv1.weight.shape[1]
        fwd = lambda b224: model(b224)

    def _enc(imgs: np.ndarray) -> np.ndarray:
        outs = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            for i in range(0, len(imgs), 48):
                b = torch.from_numpy(imgs[i : i + 48, None, :, :]).to(device).repeat(1, in_ch, 1, 1)
                b224 = F.interpolate(b, size=(224, 224), mode="bilinear", align_corners=False)
                outs.append(fwd(b224).float().cpu().numpy())
        return np.vstack(outs).astype(np.float32)

    X_tr, X_te = _enc(tr_img), _enc(te_img)
    del model
    torch.cuda.empty_cache()
    gc.collect()
    np.savez_compressed(out_file, X_train=X_tr, y_train=tr_y, Z_train=tr_z, X_test=X_te, y_test=te_y, Z_test=te_z)
    print(f"[SAVED] {out_file.name}")


def extract_hsi(dataset: str, backbone: str, data_dir: Path, models_dir: Path, refs_dir: Path, cache_dir: Path, device: str):
    out_file = cache_dir / f"hsi_{dataset}_{backbone}.npz"
    if out_file.exists():
        print(f"[SKIP] {out_file.name} already exists.")
        return
    cube, gt, waves_um = load_hsi_cube(dataset, data_dir=data_dir)
    C = cube.shape[2]
    band_idx = np.linspace(0, C - 1, 48).round().astype(int) if C > 48 else np.arange(C)
    cube_sub = cube[:, :, band_idx]
    waves_um_sub = waves_um[band_idx]
    waves_nm_sub = (waves_um_sub * 1000.0).tolist()

    ref_pix = cube_sub.reshape(-1, cube_sub.shape[2])
    p_lo = np.percentile(ref_pix, 0.5, axis=0, keepdims=True)
    p_hi = np.percentile(ref_pix, 99.5, axis=0, keepdims=True)
    cube_01 = np.clip((cube_sub - p_lo) / (p_hi - p_lo + 1e-6), 0.0, 1.0).astype(np.float32)

    rows, cols = np.where(gt > 0)
    labels = (gt[rows, cols] - 1).astype(np.int64)
    if dataset == "paviau":
        rng = np.random.default_rng(42)
        keep = []
        for c in np.unique(labels):
            ci = np.where(labels == c)[0]
            if len(ci) > 800:
                ci = rng.choice(ci, size=800, replace=False)
            keep.append(np.sort(ci))
        keep = np.concatenate(keep)
        rows, cols, labels = rows[keep], cols[keep], labels[keep]

    patch_size = 15
    pad = patch_size // 2
    cpad = np.pad(cube_01, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

    if backbone in ("dofa_base", "dofa_large"):
        model = load_dofa_variant(backbone.split("_")[1], models_dir=models_dir, refs_dir=refs_dir, device=device)
    else:
        model = load_hyperfree_base(models_dir=models_dir, refs_dir=refs_dir, device=device)

    gsd_val = 20.0 if dataset == "indian_pines" else 1.3
    gsd_tensor = torch.tensor([gsd_val / (256.0 / patch_size)], device=device)
    bs = 32 if backbone in ("dofa_large", "hyperfree_base") else 48
    feats, z_list = [], []

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        for i in range(0, len(rows), bs):
            rb, cb = rows[i : i + bs], cols[i : i + bs]
            patches = np.stack([cpad[r : r + patch_size, c : c + patch_size, :] for r, c in zip(rb, cb)], axis=0)
            cspec = patches[:, pad, pad, :]
            cnorm = np.linalg.norm(cspec, axis=1, keepdims=True) + 1e-8
            fp = patches.reshape(len(rb), -1, patches.shape[-1])
            fnorm = np.linalg.norm(fp, axis=2) + 1e-8
            csim = np.sum(fp * cspec[:, None, :], axis=2) / (fnorm * cnorm)
            zb = np.stack([csim.mean(1), csim.std(1), fnorm.std(1), cnorm[:, 0]], axis=1).astype(np.float32)
            z_list.append(zb)

            pt = torch.from_numpy(patches.transpose(0, 3, 1, 2)).to(device)
            if backbone.startswith("dofa_"):
                p224 = F.interpolate(pt, size=(224, 224), mode="bilinear", align_corners=False)
                emb = model.forward_features(p224, waves_um_sub.tolist())
            else:
                p256 = F.interpolate(pt * 255.0, size=(256, 256), mode="bilinear", align_corners=False)
                _ = model.image_encoder(p256, True, waves_nm_sub, gsd_tensor.expand(len(rb)))
                fmap = model.image_encoder.multi_stage_features[3]
                emb = 0.6 * fmap[:, :, 5:11, 5:11].mean(dim=(2, 3)) + 0.4 * fmap.mean(dim=(2, 3))
            feats.append(emb.float().cpu().numpy())

    del model
    torch.cuda.empty_cache()
    gc.collect()
    np.savez_compressed(
        out_file,
        X=np.vstack(feats).astype(np.float32),
        y=labels,
        Z=np.vstack(z_list).astype(np.float32),
        rows=rows.astype(np.int32),
        cols=cols.astype(np.int32),
    )
    print(f"[SAVED] {out_file.name}")


def main():
    parser = argparse.ArgumentParser(description="Extract frozen RSFM embeddings and physical observables.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--refs-dir", type=Path, default=REPO_ROOT / "third_party")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "cache")
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for bb in ["dofa_base", "dofa_large", "ssl4eo_s1", "decur_sar"]:
        extract_opensarship(bb, args.data_dir, args.models_dir, args.refs_dir, args.cache_dir, device)
        extract_mstar("soc", bb, args.data_dir, args.models_dir, args.refs_dir, args.cache_dir, device)
        extract_mstar("eoc1", bb, args.data_dir, args.models_dir, args.refs_dir, args.cache_dir, device)

    for bb in ["dofa_base", "dofa_large", "hyperfree_base"]:
        extract_hsi("indian_pines", bb, args.data_dir, args.models_dir, args.refs_dir, args.cache_dir, device)
        extract_hsi("paviau", bb, args.data_dir, args.models_dir, args.refs_dir, args.cache_dir, device)


if __name__ == "__main__":
    main()
