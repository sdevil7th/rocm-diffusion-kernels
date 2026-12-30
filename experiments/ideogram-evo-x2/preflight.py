"""Fail before model loading if the machine cannot run the measured kernels."""
from importlib import metadata
import hashlib
import inspect
import json
from pathlib import Path
import sys

import torch
from diffusers import Ideogram46Pipeline, Ideogram46Transformer2DModel


def main():
    if not __debug__ or sys.version_info[:2] != (3, 12):
        sys.exit("Use Python 3.12 with assertions enabled.")
    record = json.loads(Path("results/stack.json").read_text())
    if not torch.version.hip or torch.cuda.device_count() != 1:
        sys.exit("Expose one AMD GPU to ROCm PyTorch.")
    device = torch.cuda.get_device_properties(0)
    if device.gcnArchName.split(":")[0] != "gfx1151":
        sys.exit(f"Expected gfx1151, found {device.gcnArchName}")
    for package, version in record["software"].items():
        actual = metadata.version(package)
        if version != actual:
            sys.exit(f"{package} requires {version}, found {actual}")
    for cls in (Ideogram46Pipeline, Ideogram46Transformer2DModel):
        path = Path(inspect.getfile(cls))
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["source"][cls.__name__]:
            sys.exit(f"Different Diffusers source for {cls.__name__}")


if __name__ == "__main__":
    main()
