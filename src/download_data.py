"""Reproducible downloader for the Global Flourishing Study (Waves 1 & 2, Non-Sensitive).

Source:
    Harvard University Human Flourishing Program, Baylor University,
    Gallup, and Center for Open Science (COS).
    OSF Parent DOI: https://doi.org/10.17605/OSF.IO/3JTZ8
    Waves 1 & 2 Documentation DOI: https://doi.org/10.17605/OSF.IO/C8HBK
    License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/legalcode)

Usage:
    python src/download_data.py
    python src/download_data.py --include-codebook
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DOCS_DIR = ROOT / "docs"

GFS_WAVE2_URL = "https://osf.io/download/vrejf/"
GFS_WAVE2_FILENAME = "gfs_all_countries_wave2.csv"
GFS_WAVE2_EXPECTED_BYTES = 123_447_801
GFS_WAVE2_EXPECTED_SHA256 = (
    "3d2533f99e55fe3f73e3bfed6648304196a003494ed4f5fed36cee2ef0abee47"
)

CODEBOOK_URL = "https://osf.io/download/285w7/"
CODEBOOK_FILENAME = "GFS_codebook_wave2.pdf"
CODEBOOK_EXPECTED_BYTES = 2_120_830


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, timeout: int = 180) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ANAMNESIS-Research-Pipeline/1.0 (CC-BY-4.0)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response, tmp_path.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    tmp_path.replace(destination)


def ensure_file(
    url: str,
    destination: Path,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
    force: bool = False,
) -> Path:
    if destination.exists() and not force:
        if expected_sha256 and sha256_file(destination) == expected_sha256:
            print(f"[ok] Verified existing file: {destination} ({destination.stat().st_size:,} bytes)")
            return destination
        if expected_bytes and destination.stat().st_size == expected_bytes and not expected_sha256:
            print(f"[ok] Verified existing file: {destination} ({destination.stat().st_size:,} bytes)")
            return destination

    print(f"[dl] Downloading {url} -> {destination} ...")
    download_file(url, destination)
    size = destination.stat().st_size
    digest = sha256_file(destination)

    if expected_bytes is not None and size != expected_bytes:
        raise RuntimeError(
            f"Size mismatch for {destination.name}: expected {expected_bytes:,} bytes, got {size:,}."
        )
    if expected_sha256 is not None and digest != expected_sha256:
        raise RuntimeError(
            f"SHA-256 mismatch for {destination.name}: expected {expected_sha256}, got {digest}."
        )

    print(f"[ok] Downloaded & verified: {destination.name} ({size:,} bytes, sha256={digest[:16]}...)")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Global Flourishing Study Wave 2 data.")
    parser.add_argument("--output-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--include-codebook", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_file(
        url=GFS_WAVE2_URL,
        destination=args.output_dir / GFS_WAVE2_FILENAME,
        expected_bytes=GFS_WAVE2_EXPECTED_BYTES,
        expected_sha256=GFS_WAVE2_EXPECTED_SHA256,
        force=args.force,
    )
    if args.include_codebook:
        ensure_file(
            url=CODEBOOK_URL,
            destination=DOCS_DIR / CODEBOOK_FILENAME,
            expected_bytes=CODEBOOK_EXPECTED_BYTES,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
