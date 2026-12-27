"""Pinned, checksummed model artifacts with atomic bounded downloads."""
from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

ARTIFACTS = {
    "classifier": (
        "v1.0/resnet18_plantvillage_full.pth",
        "271493736f31916023e6f599b79899c6d4866deef5900e96fd5a6ec6bce5cb58"),
    "unet-v2": (
        "v1.2/unet_plantseg_v2.pth",
        "03564d261c089e685b21d20170af9af76838d22f5aa282a4978b891e5ef9f28a"),
    "unet-v1": (
        "v1.1/unet_plantseg.pth",
        "de5b4a01c18333521d725e811dfbed9af667ca68f8237fd6ecd404b1e505d4d3"),
}
BASE_URL = "https://github.com/graenvao/plantdoc-ai/releases/download/"
MAX_CHECKPOINT_BYTES = 90 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_verified(url: str, destination: Path, expected: str) -> bool:
    """Never replace a destination with partial data or an unverified checkpoint."""
    temp_path = None
    try:
        if destination.is_file() and sha256_file(destination) == expected:
            return True
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=destination.name, suffix=".part", delete=False
        ) as temp:
            temp_path = Path(temp.name)
            size = 0
            # Distinct temporary paths tolerate concurrent app sessions.
            with urllib.request.urlopen(url, timeout=35) as source:
                while chunk := source.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_CHECKPOINT_BYTES:
                        return False
                    temp.write(chunk)
            temp.flush()
            os.fsync(temp.fileno())
        if sha256_file(temp_path) != expected:
            return False
        temp_path.replace(destination)
        return True
    except (OSError, ValueError):
        return False
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def get_checkpoint(kind: str, models_dir: Path) -> Path | None:
    release, expected = ARTIFACTS[kind]
    destination = models_dir / release.split("/")[-1]
    return destination if fetch_verified(BASE_URL + release, destination, expected) else None
