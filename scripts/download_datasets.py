"""Automated downloader for public Zenodo rehabilitation benchmarks (IRDS & UI-PRMD).

Usage:
    python3 scripts/download_datasets.py --datasets irds ui_prmd
"""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile
import requests

ZENODO_RECORDS = {
    "irds": {
        "record_id": "4610859",
        "title": "IntelliRehabDS (IRDS) - 29 subjects, 9 upper-limb gestures",
        "subdir": "irds",
    },
    "ui_prmd": {
        "record_id": "1134005",
        "title": "UI-PRMD - 10 subjects, 10 rehabilitation movements (correct vs incorrect)",
        "subdir": "ui_prmd",
    },
}


def download_zenodo_record(record_id: str, out_dir: Path, extract_zips: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://zenodo.org/api/records/{record_id}"
    print(f"[Zenodo] Fetching metadata: {api_url}")
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    files = data.get("files", [])
    if not files:
        raise RuntimeError(f"No downloadable files found in Zenodo record {record_id}.")

    for fobj in files:
        fname = fobj["key"]
        dl_url = fobj["links"]["self"]
        fsize_mb = fobj.get("size", 0) / (1024 * 1024)
        dest = out_dir / fname

        if dest.exists() and dest.stat().st_size == fobj.get("size", -1):
            print(f"  [Skip] {fname} already downloaded ({fsize_mb:.1f} MB)")
        else:
            print(f"  [Download] {fname} ({fsize_mb:.1f} MB) -> {dest}")
            with requests.get(dl_url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

        if extract_zips and dest.suffix.lower() == ".zip":
            extract_dir = out_dir / dest.stem
            if not extract_dir.exists():
                print(f"  [Extract] {dest.name} -> {extract_dir}")
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(extract_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download open rehabilitation skeleton datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["irds", "ui_prmd"],
        choices=["irds", "ui_prmd", "kimore"],
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()

    for ds in args.datasets:
        if ds == "kimore":
            print(
                "\n[KIMORE Notice] KIMORE is distributed via Kaggle mirrors "
                "(e.g., `ex_kimore_dataset_full` / `Kimore_final`) or the official Marche Polytechnic portal.\n"
                f"Download and extract KIMORE into: {(args.raw_dir / 'kimore').resolve()}\n"
                "Helper wrapper repo: https://github.com/petteriTeikari/KiMoRe_wrapper\n"
            )
            continue

        cfg = ZENODO_RECORDS[ds]
        print(f"\n=== {cfg['title']} ===")
        download_zenodo_record(
            record_id=cfg["record_id"],
            out_dir=args.raw_dir / cfg["subdir"],
            extract_zips=not args.no_extract,
        )


if __name__ == "__main__":
    main()
