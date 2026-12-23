"""Convert a trusted raw CARE3R state dict to safetensors without changing weights."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def convert(source, target):
    if target.exists() or target.suffix != ".safetensors":
        raise ValueError("Specify a new .safetensors file")
    target.parent.mkdir(parents=True, exist_ok=True)
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or not state or any(not torch.is_tensor(x) for x in state.values()):
        raise ValueError("Expected a flat CARE3R state dict")
    if not {"scale_head.mlp.0.weight", "seg_head.seg_query"}.issubset(state):
        raise ValueError("This export expects a CARE3R checkpoint with a scale head")
    stage = target.with_suffix(".partial.safetensors")
    try:
        save_file({k: v.contiguous() for k, v in state.items()}, str(stage), metadata={"format": "pt"})
        with safe_open(stage, framework="pt", device="cpu") as saved:
            assert set(saved.keys()) == set(state), "Exported keys differ"
            for key, val in state.items():
                stored = saved.get_tensor(key)
                assert val.dtype == stored.dtype and val.shape == stored.shape, key
                # Compare bytes so intentionally bit-patterned buffers are included.
                assert torch.equal(stored.reshape(-1).view(torch.uint8), val.contiguous().reshape(-1).view(torch.uint8)), key
        stage.rename(target)
    finally:
        stage.unlink(missing_ok=True)
    with target.open("rb") as handle:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: handle.read(8 * 2**20), b""):
            checksum.update(chunk)
        digest = checksum.hexdigest()
    print(f"{digest}  {target.name}  ({target.stat().st_size} bytes, {len(state)} tensors)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    convert(args.source, args.target)


if __name__ == "__main__":
    main()
