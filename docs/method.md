# What the probe measures

Consider the same noisy state at the beginning of a diffusion trajectory. How much does an adapter change the predicted velocity here? LoRA-XRay repeats this comparison at three early states, then reports two relative magnitudes. It measures a response to a specific prompt set and seed. It cannot determine the artistic desirability of that response.

## Two text protocols

| Mode | Reference | Comparison | Question |
|---|---|---|---|
| Matched (default) | Base + text including trigger | Adapter + identical text | What changes when I enable this adapter? |
| Combined (archive) | Base + clean text | Adapter + prefixed trigger | How much does my usual recipe change the base result? |

Every archived adapter had a trigger. The archived comparison includes both effects. Recalibrate on your own data before using a cutoff for matched text, another architecture, a different scheduler or individual prompts.

## Sampling and scores

1. The historical setup used FLUX.1-dev, 512 × 768 pixels, BF16, guidance 3.5, 128 text tokens, adapter strength 1.0 and seed 60101. Four [prompts](../lora_xray/prompts.json) cover overhead, low-angle, left/right and action scenes. Replicate the initial CPU-generated noise across prompts.
2. Create the 24-step FlowMatch schedule. Its first three σ values were approximately 1.0000, 0.9792 and 0.9575. Saving the first three states of the full schedule preserves their noise levels. A three-step schedule would evaluate different states.
3. Save the base velocity and noisy state before each Euler update. Evaluate the adapted model at the same saved states. The adapted prediction never feeds into the next reference state.
4. Unpack the velocity difference `Δv = v_adapter − v_base` from a 48 × 32 token grid with 64 channels to a 96 × 64 spatial grid with 16 channels. Subtract each channel's spatial mean. Blur the centered difference with a separable 19 × 19 Gaussian (σ = 3 latent cells, reflect padding), then center the blurred result again.
5. The three components are the channel mean, the centered smooth part, and the residual detail. They sum to Δv before rounding. Their energies need not be additive. Match the original calculation by converting each component back to the inference dtype, then evaluating the norms in float32.
6. Divide the norm of the smooth part (**low**) and the norm of the reassembled difference (**total**) by `‖v_base‖₂ + 1e-8`. Average the ratios over three steps and four prompts. The archive also ran a portrait diagnostic outside that average. The extracted CLI omits that diagnostic and the intervention passes.

See [probe.py](../lora_xray/probe.py) for the tensor operations and [flux.py](../lora_xray/flux.py) for the paired runner.

## Measurements

The [CSV](../lora_xray/measurements.csv) contains aggregate measurements from an earlier study. Each adapter is represented by an anonymous ID. The development and holdout sets have no source repository in common. They share the prompts and seed.

| Column | Definition |
|---|---|
| split, id | Cohort and anonymous identifier |
| low, total | Early relative magnitudes, stored to five decimal places |
| drift | One minus mean DINOv2 patch self-similarity correlation across four paired, full 24-step renders |
| tower_loss | Positive part of the decrease in the V4 watchtower's segmented area |
| margin_drop | Decrease of the R1 left/right spatial margin |
| clip_drop | Decrease in mean CLIP image-to-text similarity across the four scenes |
| prompt_proxy | Mean of the last three component z-scores, computed within each split using population standard deviations and rounded to four decimals |
| seconds | Archived timed probe region per adapter on an NVIDIA RTX PRO 6000 Blackwell Server Edition |

For each image, the original evaluator used normalized [DINOv2-base](https://huggingface.co/facebook/dinov2-base) patch descriptors and their pairwise cosine similarities. It compared the strict upper triangles of the two similarity matrices by Pearson correlation. Style and content can also change this measurement. The prompt proxy uses automatic segmentation and text alignment measures. Human preference and prompt adherence need separate evaluation.

The original timings reused base trajectories and encoded text, and included additional diagnostic work. They omit model startup and adapter loading. They do not estimate wall time for a new invocation of this CLI.

## Reproduce the table

Run `python -m lora_xray benchmark`. It recomputes the proxy from the three components, checks it against the archive, and uses average ranks for ties in Spearman correlation. AUC compares every positive/negative pair and gives tied scores half credit.

High drift was defined as drift above 0.50. The low-score cutoff maximizing Youden's J on the 18 development rows was 0.19479. Applying that cutoff unchanged to the 18 holdout rows gives 12 true positives, 4 true negatives, 0 false positives and 2 false negatives. The low-score AUC is 0.9643. The total-score baseline reached 1.0000 on this same small split. Selecting a new rule after seeing those numbers needs a new holdout set.

The release includes enough information to recompute the statistics. It does not include identifying adapter metadata, the full image-level dataset, third-party models, training data or the historical rendering environment. It cannot reproduce the original pixels.

## The umbrella example

The two images on the front page are paired final renders from the [original study](https://aimai.me/en/posts/2026-11-23-when-lora-breaks-composition/). They use prompt R1 and seed 60101, with a film adapter at strength 1.0 and a trigger only on the adapted side. The archived early scores for this **single prompt** were 0.30293 (low) and 0.41882 (total). The CSV contains four-prompt averages, so the cover numbers cannot be recovered by selecting a row. The probe measures the joint intervention here and cannot identify which object moved.

## Replications

A useful replication includes several independent seeds and new adapters. Freeze the score, prompts and decision threshold before evaluating a new holdout set. Keep every seed, including failures.

- For each seed, compare base and adapted renders with the same text. If triggers are important, add separate control runs with and without the trigger on both sides.
- Report the score for each seed and prompt, then summarize by adapter. Report structural change separately from violations such as an absent tower or reversed objects.
- Include the total-score baseline. Describe negative results and selection criteria.
- For an issue or pull request, include the package version, device, runtime versions, model family, text protocol and sanitized observations. Share only files you have permission to distribute.
