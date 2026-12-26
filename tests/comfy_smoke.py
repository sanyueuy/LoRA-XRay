"""Offline integration test. Put a ComfyUI checkout on PYTHONPATH, then run this file."""

import asyncio
import json
from pathlib import Path

import torch
from comfy.cli_args import args

ROOT = Path(__file__).resolve().parents[1]


def models():
    import comfy.model_base
    import comfy.model_patcher
    import comfy.sd
    import comfy.supported_models

    torch.manual_seed(42)
    cpu = torch.device("cpu")
    config = comfy.supported_models.Flux(
        {
            "image_model": "flux",
            "in_channels": 16,
            "out_channels": 16,
            "vec_in_dim": 16,
            "context_in_dim": 16,
            "hidden_size": 32,
            "mlp_ratio": 2.0,
            "num_heads": 2,
            "depth": 1,
            "depth_single_blocks": 1,
            "axes_dim": [4, 6, 6],
            "theta": 10000,
            "qkv_bias": True,
            "guidance_embed": True,
            "patch_size": 2,
            "txt_ids_dims": [],
        }
    )
    config.set_inference_dtype(torch.float32, None)
    model = comfy.model_base.Flux(config, device=cpu)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.08)
    base = comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)
    key = "diffusion_model.final_layer.linear"
    out_dim, in_dim = model.state_dict()[key + ".weight"].shape
    lora = {
        key + ".lora_up.weight": torch.randn(out_dim, 2) * 0.18,
        key + ".lora_down.weight": torch.randn(2, in_dim) * 0.18,
    }
    adapted, _ = comfy.sd.load_lora_for_models(base, None, lora, 0.8, 0)
    assert adapted.patches and not base.patches
    return base, adapted


def main():
    args.cpu = True
    import nodes

    assert asyncio.run(nodes.load_custom_node(str(ROOT)))
    probe = nodes.NODE_CLASS_MAPPINGS["LoRAXRayProbe"]()
    switch = nodes.NODE_CLASS_MAPPINGS["LoRAXRaySwitch"]()
    base, adapted = models()
    pos = [[torch.randn(1, 8, 16), {"pooled_output": torch.randn(1, 16), "guidance": 3.5}]]

    def run(model, **kw):
        return probe.measure(base, model, pos, 60101, 128, 160, **kw)

    assert run(base)[:2] == (0, 0)
    states = []
    hook = base.model.diffusion_model.register_forward_pre_hook(
        lambda _module, args: states.append(args[0].clone())
    )
    try:
        low, total, image, mask, summary, details = run(adapted)
    finally:
        hook.remove()
    assert len(states) == 6
    assert not torch.equal(states[0], states[2])
    for original, replay in zip(states[:3], states[3:], strict=True):
        assert torch.equal(original, replay)
    assert 0 < low < total
    assert image.shape == (1, 160, 128, 3) and mask.shape == (1, 160, 128)
    assert 0 <= mask.min() < mask.max() <= 1 and 0 <= image.min() < image.max() <= 1
    assert len(json.loads(details)["steps"]) == 3
    assert switch.choose(base, adapted, low, low) == (base, True)
    assert switch.choose(base, adapted, low, low + 0.1) == (adapted, False)
    # Exercise Comfy's patch removal and reapplication across model switches.
    identity = run(base)
    assert identity[:2] == (0, 0) and not identity[3].any()
    assert run(adapted)[:2] == (low, total)
    separate = run(
        base,
        lora_positive=[[pos[0][0], {**pos[0][1], "guidance": 1.0}]],
        sigmas=torch.linspace(1, 0, 5),
    )
    assert separate[1] > 0 and json.loads(separate[-1])["conditioning"] == "separate"

    def sample(threshold):
        model, _ = switch.choose(base, adapted, low, threshold)
        result = nodes.common_ksampler(
            model,
            60101,
            3,
            1.0,
            "euler",
            "simple",
            pos,
            pos,
            {"samples": torch.zeros(1, 16, 20, 16)},
        )[0]["samples"]
        assert result.shape == (1, 16, 20, 16) and torch.isfinite(result).all()
        return result

    original = sample(low)
    assert not torch.equal(original, sample(low + 1))
    torch.testing.assert_close(original, sample(low), rtol=0, atol=0)
    print("ComfyUI smoke passed.", summary)


if __name__ == "__main__":
    main()
