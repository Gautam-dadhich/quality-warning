"""Step 1 - download an Amazon Reviews'23 category file (reviews, optionally metadata).

Usage:
    python src/01_download.py                                  # Appliances (config.yaml)
    python src/01_download.py --config config_musical.yaml     # transfer category
    python src/01_download.py --meta                           # also product metadata

The file is fetched from the official McAuley Lab hosts, trying each mirror in
turn. Existing files are kept. The SHA-256 of the review file is printed and, if
`data.reviews_sha256` is set in the config, checked. If every mirror fails,
download the "review" file for the category manually from
https://amazon-reviews-2023.github.io/ and save it at `data.raw_reviews`.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request

from utils import load_config, resolve

MIRRORS = [
    "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/",
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/",
]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(urls: list[str], dest) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")

    def hook(blocks, block_size, total):
        done = blocks * block_size
        msg = f"{done / 1e6:8.1f} / {total / 1e6:.1f} MB" if total > 0 else f"{done / 1e6:8.1f} MB"
        sys.stdout.write("\r       " + msg)
        sys.stdout.flush()

    for url in urls:
        print(f"[get ] {url}")
        try:
            urllib.request.urlretrieve(url, tmp, reporthook=hook)
            tmp.rename(dest)
            print(f"\n[done] saved to {dest}")
            return
        except Exception as e:  # try the next mirror
            print(f"\n[fail] {e}")
            if tmp.exists():
                tmp.unlink()
    raise SystemExit("All mirrors failed - download manually (see the docstring at the top of this file).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--meta", action="store_true", help="also download product metadata")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    cat = d["category"]
    rev = resolve(d["raw_reviews"])
    fetch([m + f"review_categories/{cat}.jsonl.gz" for m in MIRRORS], rev)
    digest = sha256(rev)
    print(f"SHA-256 {rev.name}: {digest}")
    want = d.get("reviews_sha256")
    if want and digest != want:
        raise SystemExit(f"Checksum mismatch: expected {want}. Delete the file and download again.")
    if want:
        print("Checksum matches the archive used for the paper.")
    if args.meta:
        fetch([m + f"meta_categories/meta_{cat}.jsonl.gz" for m in MIRRORS], resolve(d["raw_meta"]))


if __name__ == "__main__":
    main()
