"""Measure decoded RGB differences between two Ideogram benchmark PNGs offline."""

import argparse
import json
import math

import numpy as np
from PIL import Image


def _ssim(x, y):
    """Single-channel SSIM with Gaussian weights, valid windows and population moments."""
    radius = min(5, (min(x.shape) - 1) // 2)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / 1.5) ** 2)
    kernel /= kernel.sum()

    def smooth(values):
        for axis in (1, 0):
            values = np.lib.stride_tricks.sliding_window_view(values, len(kernel), axis=axis) @ kernel
        return values

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = smooth(x), smooth(y)
    luminance = (2 * mx * my + c1) / (mx**2 + my**2 + c1)
    variance = smooth(x**2 + y**2) - mx**2 - my**2
    covariance = smooth(x * y) - mx * my
    return float(np.mean(luminance * (2 * covariance + c2) / (variance + c2)))


def compare(reference: Image.Image, candidate: Image.Image) -> dict:
    """Measure RGB error on the 0–255 scale. Exact matches have infinite PSNR (JSON null)."""
    rgb = reference.mode == candidate.mode == "RGB"
    if not rgb or reference.size != candidate.size or min(reference.size) == 0:
        raise ValueError("Expected two nonempty RGB images of equal size.")
    before, after = np.asarray(reference), np.asarray(candidate)
    delta = np.abs(np.subtract(before, after, dtype=np.int16))
    maximum = int(delta.max())
    mse = float(np.square(delta, dtype=np.int32).mean())
    return {
        "exact": maximum == 0,
        "changed_pixel_fraction": float(np.any(delta, axis=2).mean()),
        "max_error": maximum,
        "mae": float(delta.mean()),
        "psnr_db": None if maximum == 0 else 10 * math.log10(255**2 / mse),
        "ssim": 1.0 if maximum == 0 else sum(
            _ssim(before[..., i].astype(np.float64), after[..., i].astype(np.float64)) for i in range(3)
        ) / 3,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args(argv)
    try:
        with Image.open(args.reference, formats=["PNG"]) as ref, Image.open(args.candidate, formats=["PNG"]) as out:
            if ref.is_animated or out.is_animated:
                raise ValueError("Expected single-frame PNGs.")
            print(json.dumps(compare(ref, out), allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
