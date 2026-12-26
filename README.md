# LoRA-XRay

[中文说明](README.zh-CN.md) · [Method and data](docs/method.md) · [Research notes](https://aimai.me/posts/2026-11-23-when-lora-breaks-composition/)

How much will a LoRA change a composition? LoRA-XRay measures how a FLUX.1-dev adapter changes the velocity field during the first three steps of a 24-step schedule. It compares two predictions on the **same base-model latents**. No image decoding is needed.

In our small study the scores tracked **visual structure change**. They gave little evidence about whether a specific prompt would be obeyed. A large shift may be exactly what an artist wants.

![Left, the early low-frequency score tracks structural drift. Right, it has little association with the prompt deviation proxy. Each plot shows 18 held-out adapters.](docs/holdout.svg)

## Recompute the benchmark

Use Python 3.10 or newer. This command uses the standard library and 36 [archived measurements](lora_xray/measurements.csv). It works offline, without a GPU, model weights or an account.

```sh
git clone https://github.com/sanyueuy/LoRA-XRay.git
cd LoRA-XRay
python -m lora_xray benchmark
```

The study used 18 development and 18 held-out adapters. Each adapter contributed one observation averaged across four prompts at a single seed.

| Held-out score | Spearman ρ with drift | ρ with prompt deviation proxy | AUC for high drift |
|---|---:|---:|---:|
| Low-frequency change | 0.8204 | −0.1187 | 0.9643 |
| Total change | 0.9051 | −0.3127 | 1.0000 |

The **simpler total change** ranked drift better on this split. Only four held-out examples were in the low-drift class. The perfect AUC in the last cell concerns ranking on that small set. Avoid using it as an accuracy claim for new prompts or models.

## Probe a local adapter

Install the optional dependencies in a fresh environment with a suitable PyTorch build. Supply a trusted local [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) Diffusers directory and a compatible transformer LoRA. The CLI reads local files. It does not download or redistribute model weights.

```sh
python -m pip install '.[flux]'
lora-xray probe --model /path/to/FLUX.1-dev \
  --lora /path/to/adapter.safetensors \
  --trigger "your trigger" --strength 1.0 --seed 60101
```

The runner evaluates all [four prompts](lora_xray/prompts.json) in a batch. To test a single composition, add `--prompt "a yellow umbrella on the left and a bicycle on the right"`. The default CUDA path uses BF16 and keeps the transformer and text encoders resident. Plan for a high-memory GPU. `--device cpu` uses FP32 and requires substantial host memory. There is no quantization or offload path in v0.1.

- **Matched** is the default. Both branches receive the same text, including any trigger.
- **Combined** adds the trigger only to the adapted branch. Pass `--combined --trigger "your trigger"` to follow the historical text protocol. This measures the joint effect of the trigger and adapter.
- The JSON output contains `scores.low`, `scores.total` and per-prompt values for each step. Compare strengths with the same seed, text, model and mode. Validate interesting cases with paired full renders.

## Scope and tests

Version 0.1 includes the early-step probe, anonymized measurements and statistical replay. The archived experiment used full-size FLUX.1-dev. The extracted runner has been tested end to end with a tiny random Diffusers model and a synthetic LoRA on CPU. Full-size GPU replication of this release remains open. The archive supports recomputing statistics, not reconstructing individual images.

```sh
python -m unittest discover -s tests -v
python -m docs.plot
```

The model tests skip when the optional dependencies are absent. The plot command regenerates the figure from the CSV. Contributions with new seeds, matched-trigger controls and independent human judgments of composition are especially useful. See [how to report a replication](docs/method.md#replications).

[MIT](LICENSE) · by [sanyueuy](https://github.com/sanyueuy)
