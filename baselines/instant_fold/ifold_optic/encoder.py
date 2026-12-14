"""Download Instant-Fold's released image encoder (feature projection and merged-LoRA DINOv3 backbone) and check it.

The encoder is checkpoints/pretrained_lora.pth of the Hugging Face dataset kelthuzadyl/instant-fold-assets at the
revision below; training loads it into the model (ifold_optic.model.load_pretrained_encoder).

Usage: python -m ifold_optic.encoder --output DIR      (writes DIR/checkpoints/pretrained_lora.pth)
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

REPOSITORY = "kelthuzadyl/instant-fold-assets"
FILENAME = "checkpoints/pretrained_lora.pth"
REVISION = "f7cdfcc8900cae6ba32ceb1f9ce3bc55317450ed"
SHA256 = "ab7b5b4fc59e1f14be214743f2d9dc11e8eed38174abe9f04a25649e2c5a3e13"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(output: Path) -> Path:
    path = Path(output) / FILENAME
    if not path.is_file():
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(REPOSITORY, FILENAME, repo_type="dataset", revision=REVISION,
                                    local_dir=str(output)))
    if sha256_file(path) != SHA256:
        raise ValueError(f"{path}: sha256 is not {SHA256}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    print(fetch(parser.parse_args().output))


if __name__ == "__main__":
    main()
