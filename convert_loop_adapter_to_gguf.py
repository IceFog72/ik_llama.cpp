#!/usr/bin/env python3
"""Convert a Looped-Qwen4 `ckpt_best*.safetensors` (and its .json) for --loop-adapter.

Only the workspace entry gate and the cross-pass mixers are supported. The script
stops if any layer LoRA has non-zero weights, because the runtime would ignore it.
"""
import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "gguf-py"))
import gguf  # noqa: E402


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for name, info in header.items():
        if info["dtype"] != "F32":
            sys.exit(f"{name}: expected F32, got {info['dtype']}")
        a, b = info["data_offsets"]
        out[name] = np.frombuffer(data[a:b].tobytes(), dtype="<f4").reshape(info["shape"])
    return out


def check_geometry(cfg, tensors, names):
    """Every kept tensor must exist with its exact shape and finite values."""
    if not cfg["core_end"] > cfg["core_start"] >= 1 or cfg["max_trained_passes"] < 2:
        sys.exit("unsupported checkpoint: bad core range or max_trained_passes")
    wide = cfg["hc_count"] * cfg["hidden_size"]

    def need(name, shape):
        t = tensors.get(name)
        if t is None or t.shape != shape:
            sys.exit(f"{name}: expected shape {shape}, got {None if t is None else t.shape}")
        if not np.isfinite(t).all():
            sys.exit(f"{name}: non-finite values")

    def gates(prefix, base, by_pass, by_rem):
        table = tensors.get(prefix + by_pass)
        slots = table.shape[0] if table is not None and table.ndim == 2 else 0
        need(prefix + base, (wide,))
        need(prefix + by_pass, (slots, wide))
        need(prefix + by_rem, (slots, wide))

    entry_b = tensors.get("workspace_entry.entry_b")
    rank = entry_b.shape[1] if entry_b is not None and entry_b.ndim == 2 else 0
    need("workspace_entry.entry_a", (rank, 2 * wide))
    need("workspace_entry.entry_b", (wide, rank))
    need("workspace_entry.norm_s.weight", (wide,))
    need("workspace_entry.norm_a.weight", (wide,))
    gates("workspace_entry.", "g_state_base", "g_state_pass", "g_state_rem")
    gates("workspace_entry.", "g_mix_base", "g_mix_pass", "g_mix_rem")
    steps = sorted({int(k.split(".")[1]) for k in names if k.startswith("core_steps.")})
    for step in steps:
        if step >= cfg["core_end"] - cfg["core_start"]:
            sys.exit(f"core_steps.{step}: outside the looped range")
        p = f"core_steps.{step}.mixer."
        need(p + "mix_a", (rank, wide))
        need(p + "mix_b", (wide, rank))
        need(p + "norm.weight", (wide,))
        gates(p, "gamma", "gamma_pass", "gamma_rem")
        gates(p, "delta_kappa", "dkappa_pass", "dkappa_rem")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("-o", "--outfile", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads(args.checkpoint.with_suffix(".json").read_text())["loop_config"]
    # the runtime implements exactly this variant of the author's modules
    expected = {"s_hat_mode": "rms_match", "delta_rms_match": True, "per_pass_conditioning": True,
                "mixer_source": "core_exit"}
    for key, value in expected.items():
        if cfg.get(key) != value:
            sys.exit(f"unsupported checkpoint: {key} = {cfg.get(key)!r}, expected {value!r}")
    if cfg.get("mode", "gated_workspace") != "gated_workspace":
        sys.exit(f"unsupported checkpoint: mode = {cfg['mode']!r}")

    tensors = read_safetensors(args.checkpoint)
    nonzero = [k for k, v in tensors.items() if k.endswith("lora_b") and np.any(v)]
    if nonzero:
        sys.exit(f"unsupported checkpoint: {len(nonzero)} LoRA matrices are non-zero, first {nonzero[0]}")

    keep = re.compile(r"^(workspace_entry\.|core_steps\.\d+\.mixer\.)")
    check_geometry(cfg, tensors, [k for k in tensors if keep.match(k)])
    writer = gguf.GGUFWriter(args.outfile, "qwen4exp-loop-adapter")
    writer.add_uint32("loop_adapter.core_start", cfg["core_start"])
    writer.add_uint32("loop_adapter.core_end", cfg["core_end"])
    writer.add_uint32("loop_adapter.hidden_size", cfg["hidden_size"])
    writer.add_uint32("loop_adapter.hc_count", cfg["hc_count"])
    writer.add_uint32("loop_adapter.max_trained_passes", cfg["max_trained_passes"])
    names = sorted(k for k in tensors if keep.match(k))
    for name in names:
        writer.add_tensor(name, np.ascontiguousarray(tensors[name], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.outfile}: {len(names)} tensors for --loop-layers {cfg['core_start']}-{cfg['core_end']}:N")


if __name__ == "__main__":
    main()
