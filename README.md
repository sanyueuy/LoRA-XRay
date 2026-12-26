# LoRA-XRay

**English** · [中文说明](#中文说明) · [Method and data](docs/method.md) · [Research notes](https://aimai.me/posts/2026-11-23-when-lora-breaks-composition/)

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

---

## 中文说明

[English](#lora-xray) · [实验方法与数据字段](docs/method.md) · [为什么有的 LoRA 会锁死构图](https://aimai.me/posts/2026-11-23-when-lora-breaks-composition/)

假设提示词写着「左边一把黄伞，右边一辆自行车」。加上胶片风格 LoRA 后，画面的色调变了，伞也可能缩成一小团。在等整张图生成之前，能否先看出这份 LoRA 的影响有多大？

LoRA-XRay 取 FLUX.1-dev 的 24 步采样计划，只检查最前面的 3 步。在基座模型走过的同一位置，分别计算开关 LoRA 时的预测差异。输出包括平滑后的低频变化和全部变化。探针无需解码成图。

![18 个留出 LoRA 的低频分数与画面结构变化、提示词偏离代理指标的关系](docs/holdout.svg)

**这批实验里，探针能帮助判断画面结构会变多少。它对是否遵守提示词的判断还不可靠。** 比如，人物从远景变成特写是否有问题，取决于你想要的镜头。

### 不用显卡，先复算历史实验

需要 Python 3.10 或更新版本。下载代码后即可离线运行，无需安装任何依赖。

```sh
git clone https://github.com/sanyueuy/LoRA-XRay.git
cd LoRA-XRay
python -m lora_xray benchmark
```

[原始统计表](lora_xray/measurements.csv)包含 36 条匿名记录，开发组与留出组各 18 份。每份 LoRA 以同一个种子测试四条提示词，再汇总成一行。下面只列留出组。

| 前三步的测量值 | 与结构漂移的秩相关 | 与提示词偏离代理指标的秩相关 | 高漂移分类 AUC |
|---|---:|---:|---:|
| 低频变化 | 0.8204 | −0.1187 | 0.9643 |
| 总变化 | 0.9051 | −0.3127 | 1.0000 |

这次简单的总变化指标表现更好。留出组中只有 4 个低漂移样本。表里的 1.0000 表示这一小组的正负样本排序完全分开，新模型上的准确率仍需单独测量。

### 测自己的 LoRA

请在独立的 Python 环境中安装适合本机的 PyTorch 和探针依赖。模型目录需采用 Diffusers 格式，并提供兼容 FLUX.1-dev 的本地 LoRA 文件。

```sh
python -m pip install '.[flux]'
lora-xray probe --model /path/to/FLUX.1-dev \
  --lora /path/to/adapter.safetensors \
  --trigger "your trigger" --strength 1.0 --seed 60101
```

默认同时测试[四个构图](lora_xray/prompts.json)。可以用 `--prompt` 指定单个镜头。默认在 CUDA 上用 BF16，完整加载主模型与文本编码器，需要大显存。CPU 模式 `--device cpu` 使用 FP32，内存需求也很高。当前版本没有量化或分层卸载功能。

- 默认模式下，基座和 LoRA 两边都使用同样的触发词，方便观察权重本身的影响。
- 如需沿用历史实验设置，加上 `--combined` 并指定 `--trigger`。这时只给 LoRA 一侧添加触发词，分数会包含文字变化的影响。
- 输出中的 `scores.low` 和 `scores.total` 表示两种变化幅度，`per_prompt` 列出各场景逐步结果。建议固定提示词与种子，比较多档权重，再用成图验证。

### 已验证的范围

历史实验使用完整的 FLUX.1-dev。本次整理出的命令行工具用小型随机 FLUX 模型和合成 LoRA 在 CPU 上跑通。尚未用正式发布代码重跑完整 GPU 实验。本仓库提供统计复算数据，没有包含原图、模型权重、自动修复器或 ComfyUI 节点。

欢迎贡献多种子复验、触发词对照和构图盲评。请先看[复现实验建议](docs/method.md#replications)。

[MIT 许可证](LICENSE) · [sanyueuy](https://github.com/sanyueuy)

[回到顶部](#lora-xray)
