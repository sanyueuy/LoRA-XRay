# ComfyUI

[中文接线说明](#中文接线说明) · [Research article](https://aimai.me/en/posts/2026-11-23-when-lora-breaks-composition/) · [Method](method.md)

## Try one adapter

Clone the **repository** into `ComfyUI/custom_nodes/LoRA-XRay` and restart ComfyUI. The repository root registers the nodes. The CLI wheel alone does not. The extension uses ComfyUI's PyTorch and sampler stack.

1. Drop [probe.json](../examples/probe.json) on the canvas. Select your local FLUX.1-dev diffusion model, CLIP-L, T5-XXL and a compatible model LoRA. The file names in the example are placeholders.
2. Run with the seed fixed. The example previews the heatmap, scores and the switch decision. It does not generate a final picture or save images. No VAE is required.
3. For a control, connect the base model to both model inputs of the probe. With deterministic execution, the scores should be zero and the heatmap black. Restore the adapter, change only its strength, and compare scores. Check the effect in full renders before making a routing rule.

For automation [probe-api.json](../examples/probe-api.json) is a ComfyUI API prompt graph. Replace the four filenames before using it as the `prompt` field. Node IDs 7, 8 and 10 preview the heatmap, summary and switch decision. Use output index 5 on node 6 for JSON.

## Wire an existing graph

- Branch the same **Load Diffusion Model** into `base_model` and **Load LoRA (Model Only)**. Connect the latter's output to `lora_model`.
- Connect **CLIP Text Encode → FluxGuidance** to `positive`. Start at guidance 3.5. Both models share this conditioning. Leave `lora_positive` unplugged unless you want a separate prompt on the adapted side. Separate text measures the combined intervention.
- Match the sampler's seed, width and height. Use multiples of 16. Keep the seed fixed between comparisons. Default sampling follows the first three intervals of a dynamically shifted 24-step FLUX schedule. Optionally wire a full-denoise **BasicScheduler** to `sigmas`. The first four entries must start at 1 and decrease strictly to a non-negative value. The probe always advances the base with Euler.
- Use one prompt and a standard 16-channel FLUX.1-dev text-to-image model. Other architectures, inpainting, ControlNet and reference conditioning are outside the tested scope.

| Probe output | Type | Suggested connection |
|---|---|---|
| `low` | FLOAT | Low-frequency relative change → switch or numeric comparator |
| `total` | FLOAT | Total relative change → threshold or log |
| `heatmap` | IMAGE | Preview Image, brighter where predictions differed more |
| `response` | MASK | Convert Mask to Image, or adjust and inspect before blending |
| `summary` | STRING | Preview as Text |
| `details_json` | STRING | Log or parse scores, steps, sigmas, seed, dimensions and conditioning mode |

**Model Switch** takes the same model pair and one score. At or above the threshold it returns the base model and `used_base = true`. Below it returns the adapted model and `false`. Connect `model` to KSampler or a guider, and `used_base` to a Boolean input. The switch does not rewrite prompts. Use shared conditioning for automatic routing. The example's 0.2 is illustrative. Calibrate each metric independently with your own renders.

## Read the outputs

The probe makes six model evaluations. The base runs three times and the adapted model replays those same three inputs. It uses ComfyUI's ordinary model patching, with CFG 1 and FLUX guidance supplied through conditioning. It reconstructs velocity from the denoised prediction in FP32. Scheduler, precision, text encoding and noise differences can change the values relative to the Diffusers CLI.

The mask is the root mean square velocity difference across steps and channels, normalized by its own maximum on the latent grid and upsampled to the requested resolution. Each pair has its own scale. Compare the **scores** across runs. A bright patch shows relative sensitivity, with no guarantee that an object will move there. Neither output predicts image quality.

## Testing

Tested with [ComfyUI 0.50.0](https://github.com/Comfy-Org/ComfyUI/commit/42fcf290e59d10fc02f0ffeda9a2be8232402b88) and frontend 1.62.3. From this repository, using a Python environment that already runs ComfyUI, run the CPU integration test with a local ComfyUI checkout. It creates a tiny random FLUX model and a rank-two LoRA, checks all three shared states and sends both routes through KSampler. No weights are downloaded.

```sh
PYTHONPATH=/path/to/ComfyUI python tests/comfy_smoke.py
```

## 中文接线说明

从 ComfyUI 目录执行下面的命令，重启后搜索 `LoRA-XRay`。请安装整个仓库，命令行用的 wheel 不包含节点注册入口。

```sh
git clone https://github.com/sanyueuy/LoRA-XRay.git custom_nodes/LoRA-XRay
```

把 [probe.json](../examples/probe.json) 拖入画布，选择本机 FLUX.1-dev、CLIP-L、T5-XXL 和 LoRA。示例里的文件名需要换成自己的。运行后能看到热力图、两项分数以及是否选回基座。这个示例只测量，无需 VAE。调用 API 时用 [probe-api.json](../examples/probe-api.json) 作为请求的 `prompt` 字段。

1. 从加载扩散模型的输出分两路，一路直连 `base_model`，另一路经过只加载模型权重的 LoRA 节点再接 `lora_model`。
2. 把文本编码结果经过 FluxGuidance 接到 `positive`，可先用 3.5。两边默认共用一份提示词。只有想测触发词和权重的共同影响时，再单独给 `lora_positive` 接另一份条件。
3. 固定种子，宽高取 16 的倍数。默认取 24 步计划开头的三个区间。可以把 BasicScheduler 的完整 `SIGMAS` 接进来，前四个数要从 1 开始严格递减，不能为负。基座沿 Euler 走三步，挂 LoRA 的模型在相同的三个位置各测一次，共计算六次。
4. 先把同一个基座同时接到两端做检查。确定性运行下，两项分数应为零，热力图应为黑色。再接回 LoRA，保持其他设置不变，逐档调整权重。

| 输出 | 类型 | 接到哪里 |
|---|---|---|
| `low`、`total` | FLOAT | 低频变化、总变化，可接数值比较或模型切换节点 |
| `heatmap` | IMAGE | 接预览图，越亮表示本次对照中预测差异越大 |
| `response` | MASK | 接遮罩预览或混合节点，使用前先查看范围 |
| `summary` | STRING | 接文本预览 |
| `details_json` | STRING | 接日志或 JSON 解析，包含每一步分数、噪声水平、种子、尺寸和条件模式 |

**Model Switch** 也接收同一对模型。把一项分数接到 `score`，达到阈值就返回基座模型和布尔值 `true`，否则返回挂有 LoRA 的模型和 `false`。把 `model` 接给 KSampler 或引导器，`used_base` 可用于后续分支。切换器只切模型，自动选择时建议共用文本条件。示例里的 0.2 仅展示接线，两个指标需要分别用实际成图确定阈值。

遮罩按本次对照的最大响应归一化，表示三个步骤所有通道上速度差的均方根。跨图比较请看分数。热区不代表物体轮廓，也不能直接判定构图有问题。已测试范围为小型 FLUX 文生图模型，其他架构、局部重绘、ControlNet 和参考图控制尚未验证。精度、编码器和噪声计划不同，结果也可能与命令行版本有差异。

[返回中文首页](../README.md#中文说明) · [实验原文](https://aimai.me/posts/2026-11-23-when-lora-breaks-composition/)
