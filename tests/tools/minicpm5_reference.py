"""Create a small BF16 checkpoint and FP32 reference logits from local HF model code."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="directory with config.json and HF Python files"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = json.loads((args.source / "config.json").read_text())
    raw.update(
        num_hidden_layers=3,
        hidden_size=128,
        intermediate_size=256,
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=2,
        vocab_size=4224,
        eos_token_id=[1, 123],
        n_routed_experts=20,
        moe_intermediate_size=64,
        max_position_embeddings=512,
    )
    config = AutoConfig.from_pretrained(
        args.source, trust_remote_code=True, local_files_only=True
    )
    config.update(raw)
    config.name_or_path = str(args.source.resolve())
    torch.manual_seed(739)
    torch.set_num_threads(1)
    model = (
        AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, attn_implementation="eager"
        )
        .float()
        .eval()
    )
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name.endswith("e_score_correction_bias"):
                tensor.uniform_(-0.25, 0.25)
            elif "norm" in name:
                tensor.uniform_(0.65, 1.35)
            else:
                tensor.normal_(std=0.06)
        checkpoint = {
            k: v.bfloat16().contiguous() for k, v in model.state_dict().items()
        }
        model.load_state_dict(checkpoint)
        prompt = [7, 19, 22, 4, 83, 6, 25, 113, 2]
        continuation = [3, 11, 89]
        logits = model(torch.tensor([prompt + continuation]), use_cache=False).logits
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(checkpoint, args.output / "model.safetensors")
    for name, data in [
        ("config", raw),
        ("prompt", prompt),
        ("continuation", continuation),
    ]:
        (args.output / f"{name}.json").write_text(json.dumps(data))
    logits[0, len(prompt) - 1 :].contiguous().numpy().tofile(
        args.output / "reference.f32"
    )


if __name__ == "__main__":
    main()
