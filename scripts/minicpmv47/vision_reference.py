#!/usr/bin/env python3
"""Regenerate MiniCPM-V processor goldens and compute the FP32 ViT reference.

Requires NumPy, Pillow, PyTorch, tokenizers and safetensors. The golden command
uses selected processor and Canvas position methods from a pinned Transformers
revision. The stages command reads a safetensors file containing the original
BF16 vision weights and Rust probe crop inputs.
"""
import argparse
import ast
import hashlib
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
from PIL import Image
from safetensors import safe_open
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
import torch
from torch.nn import functional as F

TRANSFORMERS = "a3196ecf6ce04e8304f7a4c7f0605ae109d24571"
SOURCE = f"https://raw.githubusercontent.com/huggingface/transformers/{TRANSFORMERS}/src/transformers/"


def reference_methods(path, names, owner=None):
    with urlopen(SOURCE + path, timeout=30) as source:
        module = ast.parse(source.read().decode())
    block = module.body if owner is None else next(
        node.body for node in module.body if isinstance(node, ast.ClassDef) and node.name == owner
    )
    selected = [node for node in block if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == set(names)
    for node in selected:
        node.decorator_list = []
    program = ast.parse("from __future__ import annotations")
    program.body.extend(selected)
    scope = dict(torch=torch, itertools=itertools, math=math, np=np)
    exec(compile(program, path, "exec"), scope)
    return {name: scope[name] for name in names}


def fixture_image(w, h):
    y, x = np.indices((h, w), dtype=np.uint32)
    return Image.fromarray(np.stack([3*x + y, x + 5*y, (x ^ y) * 7], axis=-1).astype(np.uint8))


def golden(out):
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((out.parent / "config.json").read_text())
    geom = reference_methods(
        "models/minicpmv4_6/image_processing_pil_minicpmv4_6.py", ["ensure_divide"]
    )
    methods = reference_methods(
        "models/minicpmv4_6/image_processing_pil_minicpmv4_6.py",
        ["find_best_resize", "get_refine_size", "get_sliced_grid", "reshape_by_patch"],
        "MiniCPMV4_6ImageProcessorPil",
    )
    for method in methods.values():
        method.__globals__.update(geom)
    Img = type("ImageGeometry", (), methods)
    geometry = Img()
    rope = reference_methods(
        "models/minicpmv4_7/modeling_minicpmv4_7.py",
        ["_frame_end_idx", "_group_visual_frames", "get_vision_position_ids", "get_rope_index"],
        "MiniCPMV4_7Model",
    )
    rope["_frame_end_idx"] = staticmethod(rope["_frame_end_idx"])
    rope = type("Canvas", (), rope)()
    proc = reference_methods(
        "models/minicpmv4_7/processing_minicpmv4_7.py", ["replace_image_token", "_prepend_local_ids"],
        "MiniCPMV4_7Processor",
    )
    proc = type("Processor", (), proc)()
    proc.slice_mode = True
    proc.video_token = "<|video_pad|>"
    vocab = {"[UNK]": 0, "\n": config["newline_id"]}
    for attr, key, token in [
        ("image_token", "image_token_id", "<|image_pad|>"),
        ("image_start_token", "image_start_id", "<image>"),
        ("image_end_token", "image_end_id", "</image>"),
        ("slice_start_token", "slice_start_id", "<slice>"),
        ("slice_end_token", "slice_end_id", "</slice>"),
        ("image_id_start_token", None, "<image_id>"),
        ("image_id_end_token", None, "</image_id>"),
    ]:
        setattr(proc, attr, token)
        vocab[token] = config[key] if key else 100 + len(vocab)
    vocab.update({str(i): 15 + i for i in range(8)})
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.add_special_tokens([AddedToken(k, special=True) for k in vocab if k.startswith("<") or k == "\n"])
    tok.save(str(out / "tokenizer.json"), pretty=True)
    cases = []
    for dims, use_id, mode in [
        ([(224, 224)], True, "16x"),
        ([(1200, 800)], True, "16x"),
        ([(1920, 1080), (224, 320)], True, "16x"),
        ([(224, 320), (224, 224)], False, "16x"),
        ([(224, 224)], True, "4x"),
    ]:
        rope.config = SimpleNamespace(**(dict(config) | {"downsample_mode": mode}))
        grids, target_sizes, counts, patch_hashes = [], [], [], []
        for w, h in dims:
            image = fixture_image(w, h)
            grid = geometry.get_sliced_grid((h, w), 9, 448)
            th, tw = geometry.find_best_resize((h, w), 448, 14, mode, allow_upscale=grid is None)
            crops = [image.resize((tw, th), Image.Resampling.BICUBIC)]
            if grid:
                rows, cols = grid
                rh, rw = geometry.get_refine_size((h, w), grid, 448, 14, mode, allow_upscale=True)
                refined = image.resize((rw, rh), Image.Resampling.BICUBIC)
                ch, cw = rh // rows, rw // cols
                crops += [refined.crop((x*cw, y*ch, (x+1)*cw, (y+1)*ch)) for y in range(rows) for x in range(cols)]
            grids.append(grid or [0, 0])
            counts.append(len(crops))
            for crop in crops:
                ch, cw = crop.height // 14, crop.width // 14
                target_sizes.append([ch, cw])
                pixels = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
                norm = (pixels - np.float32(.5)) / np.float32(.5)
                patches = geometry.reshape_by_patch(norm, 14).reshape(3, 14, ch*cw, 14).transpose(2, 0, 1, 3)
                patch_hashes.append(hashlib.sha256(patches.astype("<f4").tobytes()).hexdigest())
        feed = dict(grids=grids, num_patches_per_image=counts, target_sizes=np.array(target_sizes))
        replacements = [proc.replace_image_token(feed, i, image_token_divisor=4 if mode == "4x" else 16)
                        for i in range(len(dims))]
        if use_id:
            replacements = proc._prepend_local_ids([proc.image_token * len(dims)], replacements, proc.image_token)
        tokens = [42]
        for replacement in replacements:
            tokens.extend(tok.encode(replacement).ids)
        user_start = len(tokens)
        tokens += [43, 44]
        input_ids = torch.tensor([tokens])
        positions, delta = rope.get_rope_index(
            input_ids, (input_ids == config["image_token_id"]).to(torch.int32), torch.tensor(target_sizes)
        )
        cases.append(dict(dims=dims, use_image_id=use_id, mode=mode, grid_hw=target_sizes,
                          patch_hashes=patch_hashes, tokens=tokens, positions=positions[:, 0].T.tolist(),
                          user_start=user_start, next_position=len(tokens)+delta.item()))
    (out / "golden.json").write_text(json.dumps({"transformers": TRANSFORMERS, "cases": cases},
                                                  separators=(",", ":")) + "\n")


def stages(model, probe, out):
    config = json.loads((model / "config.json").read_text())
    shape = json.loads((probe / "image.json").read_text())["grid_hw"]
    resolution = config["vision_config"]["image_size"] // 14
    heads = config["vision_config"]["num_attention_heads"]
    width = config["vision_config"]["hidden_size"]
    source_weights = model / "unquantized-and-head.safetensors"
    out.mkdir(parents=True, exist_ok=True)

    def save(layer, stage, data):
        data.detach().contiguous().numpy().astype("<f4").tofile(out / f"p0-l{layer}-{stage}.f32")

    def window_order(x, grids):
        return torch.cat([
            chunk.reshape(h//2, 2, w//2, 2, width).permute(0, 2, 1, 3, 4).reshape(-1, 4, width)
            for chunk, (h, w) in zip(x.split([h*w for h, w in grids]), grids)
        ])

    with safe_open(source_weights, framework="pt") as weights:
        def weight(name):
            return weights.get_tensor(name).float()

        def linear(x, name):
            w = weight(name + ".weight")
            return F.linear(x, w.flatten(1), weight(name + ".bias"))

        def norm(x, name):
            return F.layer_norm(x, (x.shape[-1],), weight(name + ".weight"), weight(name + ".bias"), 1e-6)

        def attend(x, name, sizes):
            tensors = [linear(x, f"{name}.{k}_proj").reshape(-1, heads, width//heads).transpose(0, 1)
                       for k in ("q", "k", "v")]
            attn = [
                F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(-1, width)
                for q, k, v in zip(*(t.split(sizes, dim=1) for t in tensors))
            ]
            return linear(torch.cat(attn), name + ".out_proj")

        prefix = "model.vision_tower"
        pos_ids = reference_methods("vision_utils.py", ["get_vision_nearest_position_ids"])
        positions = pos_ids["get_vision_nearest_position_ids"](torch.tensor(shape), resolution)
        patches = torch.cat([torch.from_numpy(np.fromfile(probe/f"crop-{i}.f32", dtype="<f4").reshape(-1, 588))
                             for i in range(len(shape))])
        hidden = linear(patches, prefix + ".embeddings.patch_embedding")
        hidden += weight(prefix + ".embeddings.position_embedding.weight")[positions]
        save(-1, "vision_patch_position", hidden)
        for idx in range(config["vision_config"]["num_hidden_layers"]):
            p = f"{prefix}.encoder.layers.{idx}"
            hidden = hidden + attend(norm(hidden, p+".layer_norm1"), p+".self_attn", [h*w for h,w in shape])
            hidden = hidden + linear(F.gelu(linear(norm(hidden, p+".layer_norm2"), p+".mlp.fc1"), approximate="tanh"), p+".mlp.fc2")
            if idx in (6, 26):
                save(idx, "vision_hidden", hidden)
            if config["downsample_mode"] == "16x" and idx == config["insert_layer_id"]:
                p = prefix + ".vit_merger"
                residual = window_order(hidden, shape)
                win = norm(residual, p+".layer_norm1").flatten(0, 1)
                win = attend(win, p+".self_attn", [4] * len(residual)).view_as(residual) + residual
                hid = linear(norm(win.flatten(1), p+".pre_norm"), p+".linear_1")
                hidden = linear(F.gelu(hid, approximate="tanh"), p+".linear_2") + win.mean(dim=1)
                shape = [(h//2, w//2) for h, w in shape]
                save(idx, "vision_vit_merger", hidden)
        hidden = norm(hidden, prefix + ".post_layernorm")
        save(-1, "vision_post_layernorm", hidden)
        for i in range(config.get("merger_times", 1)):
            p = f"model.merger.mlp.{i}"
            flattened = window_order(hidden, shape).flatten(1)
            hidden = linear(F.gelu(linear(norm(flattened, p+".pre_norm"), p+".linear_1")), p+".linear_2")
            shape = [(h//2, w//2) for h, w in shape]
        save(-1, "vision_features", hidden)


def compare(reference, actual, output):
    summary = {}
    for path in sorted(reference.glob("*.f32")):
        expect = np.fromfile(path, dtype="<f4").astype(np.float64)
        observed = np.fromfile(actual / path.name, dtype="<f4").astype(np.float64)
        assert expect.size and observed.shape == expect.shape and np.isfinite(observed).all(), path
        diff = observed - expect
        baseline_norm = np.linalg.norm(expect)
        summary[path.stem] = {
            "cosine": float(np.dot(expect, observed) / (baseline_norm * np.linalg.norm(observed))),
            "max_abs": float(np.abs(diff).max()),
            "relative_l2": float(np.linalg.norm(diff) / baseline_norm),
        }
    assert len(summary) == 6, summary
    output.write_text(json.dumps(summary, indent=2) + "\n")
    assert all(s["cosine"] > .99 for s in summary.values()), summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gold = commands.add_parser("golden")
    gold.add_argument("output", type=Path)
    ref = commands.add_parser("stages")
    for name in ("model", "probe", "output"):
        ref.add_argument(name, type=Path)
    cmp = commands.add_parser("compare")
    for name in ("reference", "actual", "output"):
        cmp.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    if args.command == "golden":
        golden(args.output)
    elif args.command == "stages":
        stages(args.model, args.probe, args.output)
    else:
        compare(args.reference, args.actual, args.output)


if __name__ == "__main__":
    main()
