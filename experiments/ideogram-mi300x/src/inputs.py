"""Load the same checkpoint, precision, cases and fresh generators as the control."""

import json
import os
from pathlib import Path

import bench
import torch


def validate_manifest(m):
    constants = dict(
        num_inference_steps=12,
        blocks_per_step=34,
        dtype="bfloat16",
        warmups=5,
        runs=10,
        width=1024,
        height=1024,
        guidance_scale=1.0,
        negative_prompt="",
    )
    if any(m[k] != v for k, v in constants.items()):
        raise ValueError("Unexpected workload")
    cases = m["cases"]
    if set(cases) != {
        "main",
        "pair",
        "glass",
        "market",
        "neon",
        "portrait",
        "lake",
        "poster",
        "cats",
        "fox",
    }:
        raise ValueError("Missing or additional test requests")
    for tag, c in cases.items():
        count = 2 if tag == "pair" else 1
        if len(c["original"]) != count or c["num_images_per_prompt"] != count:
            raise ValueError("Invalid reference count")


M = json.loads(Path("manifest.json").read_text())
validate_manifest(M)
if (bench.MODEL, bench.REVISION) != (M["model"], M["revision"]):
    raise ValueError("Checkpoint mismatch")


def load():
    from diffusers import Ideogram46Pipeline

    if (
        not torch.version.hip
        or torch.cuda.device_count() != 1
        or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942")
    ):
        raise RuntimeError("Expected one MI300X")
    p = Ideogram46Pipeline.from_pretrained(
        os.environ["SNAP"], local_files_only=True, use_safetensors=True, dtype=torch.bfloat16
    ).to("cuda")
    p.set_progress_bar_config(disable=True)
    if len(p.transformer.layers) != 34 or any(
        {w.dtype for w in obj.parameters()} != {torch.bfloat16}
        for obj in (p.transformer, p.text_encoder, p.vae)
    ):
        raise RuntimeError("Unexpected model or precision")
    return p


def kwargs(tag):
    case = M["cases"][tag]
    kw = bench.workload("pair" if tag == "pair" else "poster", None)
    kw["prompt"] = [case["prompt"]]
    for key in ("width", "height", "guidance_scale", "negative_prompt", "num_inference_steps"):
        if kw[key] != M[key]:
            raise ValueError(key)
    if (
        kw["num_images_per_prompt"] != case["num_images_per_prompt"]
        or kw["reference_images"] is not None
    ):
        raise ValueError(tag)
    return kw, lambda: torch.Generator("cuda").manual_seed(case["seed"])
