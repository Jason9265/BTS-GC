"""
Portable Dataset & Pretrained RSFM Checkpoint Downloader for BTS-GC.
Downloads public benchmarks (Indian Pines, PaviaU, MSTAR, OpenSARShip) and frozen RSFM weights
(DOFA-Base, DOFA-Large, SSL4EO-S1-MoCo, DeCUR-SAR, HyperFree-Base) into configurable local folders.
"""

import argparse
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def download_url(urls, dest: Path, desc: str, min_bytes: int = 10_000) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[OK] {desc} already present ({dest.stat().st_size / 1e6:.1f} MB): {dest}")
        return True
    for url in urls:
        try:
            print(f"[DL] Downloading {desc} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
            if dest.exists() and dest.stat().st_size >= min_bytes:
                print(f"[OK] Saved {desc} ({dest.stat().st_size / 1e6:.1f} MB)")
                return True
        except Exception as exc:
            print(f"[WARN] Mirror failed ({url}): {exc}")
            if dest.exists():
                dest.unlink(missing_ok=True)
    return False


def main():
    parser = argparse.ArgumentParser(description="Download datasets and frozen RSFM weights for BTS-GC.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--skip-models", action="store_true", help="Only download datasets.")
    args = parser.parse_args()

    # 1. Public Datasets
    hsi_files = [
        (
            args.data_dir / "hsi" / "Indian_pines_corrected.mat",
            [
                "https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_corrected.mat",
                "https://hf-mirror.com/datasets/danaroth/indian_pines/resolve/main/Indian_pines_corrected.mat",
            ],
            5_000_000,
        ),
        (
            args.data_dir / "hsi" / "Indian_pines_gt.mat",
            [
                "https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_gt.mat",
                "https://hf-mirror.com/datasets/danaroth/indian_pines/resolve/main/Indian_pines_gt.mat",
            ],
            1_000,
        ),
        (
            args.data_dir / "hsi" / "PaviaU.mat",
            [
                "https://huggingface.co/datasets/danaroth/pavia/resolve/main/PaviaU.mat",
                "https://hf-mirror.com/datasets/danaroth/pavia/resolve/main/PaviaU.mat",
            ],
            30_000_000,
        ),
        (
            args.data_dir / "hsi" / "PaviaU_gt.mat",
            [
                "https://huggingface.co/datasets/danaroth/pavia/resolve/main/PaviaU_gt.mat",
                "https://hf-mirror.com/datasets/danaroth/pavia/resolve/main/PaviaU_gt.mat",
            ],
            2_000,
        ),
    ]
    for dest, urls, min_b in hsi_files:
        download_url(urls, dest, dest.name, min_b)

    ship_zip = args.data_dir / "opensarship" / "OpenSARShip_uint8.zip"
    if download_url(
        ["https://opensar.sjtu.edu.cn/openSAR/OpenSARShip_uint8.zip"],
        ship_zip,
        "OpenSARShip Dual-Pol Sentinel-1 Archive",
        30_000_000,
    ):
        marker = ship_zip.parent / "extracted.ok"
        if not marker.exists():
            with zipfile.ZipFile(ship_zip, "r") as zf:
                zf.extractall(ship_zip.parent)
            marker.write_text("ok", encoding="utf-8")

    mstar_zip = args.data_dir / "mstar" / "mstar_dataset.zip"
    if download_url(
        ["https://github.com/jangsoopark/AConvNet-pytorch/releases/download/v2.2.0/dataset.zip"],
        mstar_zip,
        "MSTAR SOC & EOC-1 Raw SAR Archive",
        50_000_000,
    ):
        marker = mstar_zip.parent / "extracted.ok"
        if not marker.exists():
            with zipfile.ZipFile(mstar_zip, "r") as zf:
                zf.extractall(mstar_zip.parent)
            marker.write_text("ok", encoding="utf-8")

    if args.skip_models:
        return

    # 2. Frozen RSFM Checkpoints
    checkpoints = [
        (
            "DOFA_ViT_base_e100.pth",
            [
                "https://huggingface.co/earthflow/DOFA/resolve/main/DOFA_ViT_base_e100.pth",
                "https://hf-mirror.com/XShadow/DOFA/resolve/main/DOFA_ViT_base_e100.pth",
            ],
            300_000_000,
        ),
        (
            "DOFA_ViT_large_e100.pth",
            [
                "https://huggingface.co/earthflow/DOFA/resolve/main/DOFA_ViT_large_e100.pth",
                "https://hf-mirror.com/XShadow/DOFA/resolve/main/DOFA_ViT_large_e100.pth",
            ],
            1_200_000_000,
        ),
        (
            "resnet50_sentinel1_all_moco-906e4356.pth",
            [
                "https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco/resolve/main/resnet50_sentinel1_all_moco-906e4356.pth",
                "https://hf-mirror.com/torchgeo/resnet50_sentinel1_all_moco/resolve/main/resnet50_sentinel1_all_moco-906e4356.pth",
            ],
            85_000_000,
        ),
        (
            "rn50_ssl4eo-s12_sar_decur_ep100-f0e69ba2.pth",
            [
                "https://huggingface.co/torchgeo/decur/resolve/main/rn50_ssl4eo-s12_sar_decur_ep100-f0e69ba2.pth",
                "https://hf-mirror.com/torchgeo/decur/resolve/main/rn50_ssl4eo-s12_sar_decur_ep100-f0e69ba2.pth",
            ],
            85_000_000,
        ),
        (
            "HyperFree-b.pth",
            [
                "https://huggingface.co/JingtaoLi/HyperFree/resolve/main/Ckpt/HyperFree-b.pth",
                "https://hf-mirror.com/JingtaoLi/HyperFree/resolve/main/Ckpt/HyperFree-b.pth",
            ],
            580_000_000,
        ),
    ]
    for fname, urls, min_b in checkpoints:
        download_url(urls, args.models_dir / fname, fname, min_b)


if __name__ == "__main__":
    main()
