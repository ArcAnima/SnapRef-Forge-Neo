"""Checks that fail at the panel, with a message that says what to do, instead of deep inside the sampler.

The read lives inside Forge Neo's MOSS-Image blocks and calls their helpers, so it depends on that code's shape
(backend/nn/moss_image.py, Forge's port of the MOSS-Image model code with reference support)."""
from __future__ import annotations

import inspect

TESTED_FORGE = "Forge Neo 2.34 (neo branch, a8d7cd2, 2026-12-12)"
_checked: set = set()


def _accepts(fn, names) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True     # cannot tell: let it run
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return True
    return all(n in params for n in names)


def check_model(dm, token: str | None = None) -> None:
    """dm: the diffusion model of the loaded checkpoint. Raises RuntimeError unless it is a MOSS-Image model of the
    shape this extension patches."""
    if token is not None and token in _checked:
        return
    kind = type(dm).__name__
    if getattr(dm, "layers", None) is None or not hasattr(dm, "preprocess_refs") or not hasattr(dm, "time_embedding"):
        if kind == "MOSSImage":
            raise RuntimeError("SnapRef Moss needs a newer Forge Neo: this one's MOSS-Image has no reference support "
                               "(no MOSSImage.preprocess_refs). Update Forge Neo and restart it.")
        raise RuntimeError(f"SnapRef Moss works with MOSS-Image checkpoints only; the loaded model is {kind}. "
                           "(For Anima use the SnapRef panel.)")
    missing = []
    block = dm.layers[0]
    for name in ("norm1", "norm2", "q_norm", "k_norm", "proj", "num_heads", "fused_qkv"):
        if not hasattr(block, name):
            missing.append(f"Block.{name}")
    proj = getattr(block, "proj", {})
    for name in (("qkv",) if getattr(block, "fused_qkv", False) else ("q", "k", "v")) + ("o", "ffn_up_gate", "ffn_down"):
        if name not in proj:
            missing.append(f"Block.proj[{name!r}]")
    if not _accepts(type(block).forward, ("x", "mod", "pe", "transformer_options", "ref", "ref_kv", "kv_out")):
        missing.append("Block.forward(x, mod, pe, transformer_options, ref, ref_kv, kv_out)")
    if not _accepts(dm.preprocess_refs, ("refs", "transformer_options")):
        missing.append("MOSSImage.preprocess_refs(refs, transformer_options)")
    missing += _missing_helpers()
    if missing:
        raise RuntimeError(f"SnapRef Moss does not fit this Forge Neo's MOSS-Image code (tested with {TESTED_FORGE}). "
                           f"Missing: {', '.join(missing)}. Update Forge Neo, or update this extension if your Forge "
                           "Neo is newer.")
    if token is not None:
        _checked.add(token)


HELPERS = (("backend.nn.moss_image", ("modulate", "residual", "attention", "situ")),
           ("backend.operations", ("weights_manual_cast", "main_stream_worker")),
           ("backend.operations_mixed_precision", ("linear_input_act",)))


def _missing_helpers() -> list:
    """the functions of Forge's backend that runtime.ForgeOps calls"""
    missing = []
    for module, names in HELPERS:
        try:
            found = __import__(module, fromlist=["_"])
        except ImportError as e:
            missing.append(f"{module} ({e})")
            continue
        missing += [f"{module}.{name}" for name in names if not hasattr(found, name)]
    return missing


def check_adapter_fits(adapter, dm) -> None:
    """the adapter's size against the model's: layers, heads, width"""
    layers, heads = len(dm.layers), getattr(dm.layers[0], "num_heads", None)
    width = getattr(getattr(dm, "video_embedder", None), "out_features", None)
    problems = []
    if layers != adapter.layers:
        problems.append(f"{adapter.layers} layers (the model has {layers})")
    if heads is not None and heads != adapter.heads:
        problems.append(f"{adapter.heads} heads (the model has {heads})")
    if width is not None and width != adapter.dim:
        problems.append(f"width {adapter.dim} (the model has {width})")
    if problems:
        raise RuntimeError(f"SnapRef Moss: {adapter.name} was trained for a model with {', '.join(problems)}. "
                           "Use it with the MOSS-Image checkpoint it was made for.")
