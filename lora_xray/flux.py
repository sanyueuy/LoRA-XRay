"""Local Diffusers runner. Keep both branches on the same base-model trajectory."""

import json
import math
from importlib.resources import files
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .probe import score_step


def _schedule(scheduler, tokens, device):
    cfg = scheduler.config
    if cfg.get("use_dynamic_shifting", False):
        start = cfg.get("base_image_seq_len", 256)
        fraction = (tokens - start) / (cfg.get("max_image_seq_len", 4096) - start)
        base = cfg.get("base_shift", 0.5)
        mu = base + fraction * (cfg.get("max_shift", 1.15) - base)
        scheduler.set_timesteps(sigmas=np.linspace(1, 1 / 24, 24), mu=mu, device=device)
    else:
        scheduler.set_timesteps(24, device=device)
    return scheduler.timesteps[:3], scheduler.sigmas[:4].cpu().tolist()


def _velocity(pipe, latent, timestep, image_ids, embeddings):
    text, pooled, text_ids = embeddings
    return pipe.transformer(
        hidden_states=latent,
        timestep=timestep.expand(len(latent)).to(latent.dtype) / 1000,
        guidance=latent.new_full((len(latent),), 3.5),
        pooled_projections=pooled,
        encoder_hidden_states=text,
        txt_ids=text_ids,
        img_ids=image_ids,
        return_dict=False,
    )[0]


@torch.no_grad()
def measure(pipe, lora, prompts, *, seed, strength, trigger, combined, device, grid=(48, 32)):
    """Use a fresh FLUX.1-dev pipeline. It retains the loaded adapter on return."""
    if not prompts or not math.isfinite(strength):
        raise ValueError("Provide prompts and a finite strength")
    if combined and not trigger.strip():
        raise ValueError("--combined requires --trigger")
    if pipe.transformer.config.in_channels != 64 or not pipe.transformer.config.guidance_embeds:
        raise ValueError("Expected a FLUX.1-dev transformer with guidance embeddings")
    h, w = grid
    dtype = pipe.transformer.dtype
    times, sigmas = _schedule(pipe.scheduler, h * w, device)
    initial, ids = pipe.prepare_latents(
        1, 16, h * 16, w * 16, dtype, device, torch.Generator(device="cpu").manual_seed(seed)
    )
    clean = list(prompts.values())
    texts = [f"{trigger.strip()}, {p}" for p in clean] if trigger.strip() else clean

    def encode(batch):
        return pipe.encode_prompt(
            prompt=batch, prompt_2=batch, device=device, max_sequence_length=128
        )

    latent = initial.repeat(len(prompts), 1, 1)
    embeddings = encode(clean if combined else texts)
    trace = []
    for i, t in enumerate(times):
        velocity = _velocity(pipe, latent, t, ids, embeddings)
        trace.append((latent, velocity))
        latent = latent + (sigmas[i + 1] - sigmas[i]) * velocity

    # The only adapter is loaded after recording the unmodified reference.
    pipe.load_lora_weights(
        str(lora.parent),
        weight_name=lora.name,
        adapter_name="xray",
        local_files_only=True,
        use_safetensors=True,
    )
    if "xray" not in pipe.get_list_adapters().get("transformer", []):
        raise ValueError("No FLUX transformer adapter was loaded")
    pipe.set_adapters("xray", adapter_weights=strength)
    embeddings = encode(texts)
    details = {name: [] for name in prompts}
    for i, (z, v) in enumerate(trace):
        adapted = _velocity(pipe, z, times[i], ids, embeddings)
        for name, metrics in zip(prompts, score_step(v, adapted, grid), strict=True):
            details[name].append(metrics)
    scores = {k: mean(s[k] for rows in details.values() for s in rows) for k in ("low", "total")}
    if strength and not combined and scores["total"] == 0:
        raise ValueError("No measurable adapter effect. Check adapter compatibility and precision.")
    return {
        "mode": "combined" if combined else "matched",
        "seed": seed,
        "strength": strength,
        "trigger_present": bool(trigger.strip()),
        "sigmas": sigmas[:3],
        "scores": scores,
        "per_prompt": details,
    }


def run(args):
    from diffusers import FluxPipeline

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu only with sufficient host memory.")
    if not (args.model / "model_index.json").is_file():
        raise ValueError("--model requires a local Diffusers directory with model_index.json")
    if not args.lora.is_file() or args.lora.suffix.lower() != ".safetensors":
        raise ValueError("--lora requires one local .safetensors file")
    prompts = json.loads(files("lora_xray").joinpath("prompts.json").read_text(encoding="utf-8"))
    if args.prompt:
        prompts = {"custom": args.prompt}
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    pipe = FluxPipeline.from_pretrained(
        str(args.model.resolve()),
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=dtype,
        vae=None,
    ).to(device)
    return measure(
        pipe,
        Path(args.lora).resolve(),
        prompts,
        seed=args.seed,
        strength=args.strength,
        trigger=args.trigger,
        combined=args.combined,
        device=device,
    )
