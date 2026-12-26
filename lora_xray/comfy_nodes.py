"""ComfyUI adapter. Evaluation goes through Comfy's model and patch management."""

import json
import math

import torch
from torch.nn import functional as F

from .probe import pack, score_step


def _schedule(width, height, sigmas):
    if min(width, height) < 80 or max(width, height) > 4096 or width % 16 or height % 16:
        raise ValueError("Use multiples of 16 between 80 and 4096 for width and height")
    if sigmas is None:
        # FLUX.1-dev dynamic shift, first three intervals of 24 Euler steps.
        tokens = (width // 16) * (height // 16)
        shift = math.exp(0.5 + 0.65 * (tokens - 256) / (4096 - 256))
        return torch.tensor([shift / (shift + i / (24 - i)) for i in range(4)], dtype=torch.float32)
    s = sigmas.detach().to(device="cpu", dtype=torch.float32)[:4]
    if s.shape != (4,) or not (s[0] == 1 and s[-1] >= 0 and (s[:-1] > s[1:]).all()):
        raise ValueError("Supply at least four decreasing non-negative FLUX sigmas starting at 1")
    return s


def _compare(reference, candidate):
    records = []
    energy = []
    for base, adapted in zip(reference, candidate, strict=True):
        h, w = base.shape[-2:]
        records.append(score_step(pack(base), pack(adapted), (h // 2, w // 2))[0])
        energy.append((adapted - base).square().mean(1))
    scores = {key: sum(r[key] for r in records) / len(records) for key in ("low", "total")}
    # Relative spatial response for this pair only. Black for the identity control.
    rms = torch.stack(energy).mean(0).sqrt()
    mask = F.interpolate(
        (rms / rms.amax().clamp_min(1e-8)).unsqueeze(1),
        scale_factor=8,
        mode="bilinear",
        align_corners=False,
    )[:, 0].clamp(0, 1)
    image = torch.stack((mask, (mask * 2 - 1).relu(), (1 - (mask * 2 - 1).abs()) * 0.55), dim=-1)
    return scores, records, image, mask


def _run(model, positive, noise, schedule, seed, states, *, replay):
    import comfy.sample
    import comfy.samplers

    velocities = []

    def sample(denoise, x, sigmas, extra_args=None, **kwargs):
        for i, sigma in enumerate(sigmas[:-1]):
            if replay:
                x = states[i].to(x)
            else:
                states.append(x.detach().cpu().clone())
            clean = denoise(x, sigma.expand(x.shape[0]), **(extra_args or {}))
            # FLUX's CONST prediction returns denoised = x - sigma * velocity.
            velocity = (x.float() - clean.float()) / sigma
            velocities.append(velocity.detach().cpu())
            if not replay:
                x = x + (sigmas[i + 1] - sigma) * velocity
        return x  # Discarded. No final frame or VAE is needed.

    comfy.sample.sample_custom(
        model,
        noise,
        1.0,
        comfy.samplers.KSAMPLER(sample),
        schedule,
        positive,
        positive,
        torch.zeros_like(noise),
        disable_pbar=True,
        seed=seed,
    )
    if len(velocities) != 3:
        raise RuntimeError("Expected exactly three FLUX predictions per model")
    return velocities


class Probe:
    CATEGORY = "LoRA-XRay"
    FUNCTION = "measure"
    RETURN_TYPES = ("FLOAT", "FLOAT", "IMAGE", "MASK", "STRING", "STRING")
    RETURN_NAMES = ("low", "total", "heatmap", "response", "summary", "details_json")
    DESCRIPTION = "Compare FLUX.1-dev predictions on three shared latents. Brighter areas changed more. Scores measure change, not quality."

    @classmethod
    def INPUT_TYPES(cls):
        size = {"min": 80, "max": 4096, "step": 16}
        return {
            "required": {
                "base_model": ("MODEL",),
                "lora_model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "seed": (
                    "INT",
                    {"default": 60101, "min": 0, "max": 2**64 - 1, "control_after_generate": True},
                ),
                "width": ("INT", {"default": 512, **size}),
                "height": ("INT", {"default": 768, **size}),
            },
            "optional": {
                "lora_positive": (
                    "CONDITIONING",
                    {
                        "tooltip": "Only connect to measure the joint effect of a text change and the adapter."
                    },
                ),
                "sigmas": (
                    "SIGMAS",
                    {
                        "tooltip": "Optional full-denoise FLUX schedule. Uses the first three intervals."
                    },
                ),
            },
        }

    @torch.inference_mode()
    def measure(
        self, base_model, lora_model, positive, seed, width, height, lora_positive=None, sigmas=None
    ):
        from comfy.model_base import Flux
        from comfy.model_sampling import CONST

        for model in (base_model, lora_model):
            if not isinstance(model.model, Flux):
                raise TypeError("Expected a FLUX.1-dev MODEL on both inputs")
            cfg = model.model.model_config.unet_config
            if (
                cfg.get("image_model") != "flux"
                or not cfg.get("guidance_embed")
                or cfg.get("in_channels") != 16
                or cfg.get("out_channels") != 16
                or not isinstance(model.get_model_object("model_sampling"), CONST)
            ):
                raise ValueError("Use standard 16-channel FLUX.1-dev with flow sampling")
        schedule = _schedule(width, height, sigmas)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(
            (1, 16, height // 8, width // 8), generator=generator, device="cpu", dtype=torch.float32
        )
        states = []
        reference = _run(base_model, positive, noise, schedule, seed, states, replay=False)
        matched = lora_positive is None
        candidate = _run(
            lora_model,
            positive if matched else lora_positive,
            noise,
            schedule,
            seed,
            states,
            replay=True,
        )
        scores, records, image, mask = _compare(reference, candidate)
        steps = [
            {"step": i + 1, "sigma": s, **record}
            for i, (s, record) in enumerate(zip(schedule.tolist()[:3], records, strict=True))
        ]
        mode = "shared" if matched else "separate"
        summary = f"Low {scores['low']:.5f}  ·  Total {scores['total']:.5f}  ·  3 steps  ·  {mode} conditioning"
        details = json.dumps(
            {
                "scores": scores,
                "steps": steps,
                "seed": seed,
                "width": width,
                "height": height,
                "conditioning": mode,
            },
            allow_nan=False,
        )
        return scores["low"], scores["total"], image, mask, summary, details


class Switch:
    CATEGORY = "LoRA-XRay"
    FUNCTION = "choose"
    RETURN_TYPES = ("MODEL", "BOOLEAN")
    RETURN_NAMES = ("model", "used_base")
    DESCRIPTION = (
        "Use the base model at or above your threshold. Calibrate on your own paired renders."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_model": ("MODEL",),
                "lora_model": ("MODEL",),
                "score": ("FLOAT", {"forceInput": True}),
                "threshold": (
                    "FLOAT",
                    {
                        "default": 0.2,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.001,
                        "tooltip": "Example only. Choose a cutoff for your metric and workflow.",
                    },
                ),
            }
        }

    def choose(self, base_model, lora_model, score, threshold):
        if not all(math.isfinite(v) and v >= 0 for v in (score, threshold)):
            raise ValueError("Expected finite, non-negative score and threshold")
        used_base = score >= threshold
        return (base_model if used_base else lora_model), used_base
