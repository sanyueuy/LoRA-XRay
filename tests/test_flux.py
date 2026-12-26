"""Offline integration test using a small, randomly initialized Diffusers pipeline."""

import json
import os
import tempfile
import unittest
from argparse import Namespace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if not all(find_spec(name) for name in ("torch", "peft", "diffusers", "transformers")):
    raise unittest.SkipTest("Requires the flux extra")

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTokenizer,
    T5Config,
    T5EncoderModel,
    T5TokenizerFast,
)

from lora_xray.flux import run


def tiny_model(directory):
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "blue": 3, "bike": 4}
    model = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    model.pre_tokenizer = Whitespace()
    tokenizer = T5TokenizerFast(tokenizer_object=model, extra_ids=0)
    vocab_path = directory / "vocab.json"
    vocab_path.write_text(json.dumps({"<|startoftext|>": 0, "<|endoftext|>": 1}))
    merges_path = directory / "merges.txt"
    merges_path.write_text("#version: 0.2\n")
    clip = CLIPTokenizer(str(vocab_path), str(merges_path), model_max_length=32)
    transformer = FluxTransformer2DModel(
        patch_size=1,
        in_channels=64,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=1,
        joint_attention_dim=16,
        pooled_projection_dim=16,
        guidance_embeds=True,
        axes_dims_rope=(4, 6, 6),
    )
    pipe = FluxPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
        vae=None,
        text_encoder=CLIPTextModel(
            CLIPTextConfig(
                vocab_size=8,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                max_position_embeddings=32,
                eos_token_id=1,
            )
        ),
        text_encoder_2=T5EncoderModel(
            T5Config(
                vocab_size=16,
                d_model=16,
                d_ff=32,
                num_layers=1,
                num_heads=2,
                d_kv=8,
            )
        ),
        tokenizer=clip,
        tokenizer_2=tokenizer,
        transformer=transformer,
    )
    pipe.save_pretrained(directory / "base")
    target = "transformer.transformer_blocks.0.attn.to_v"
    save_file(
        {
            target + ".lora_A.weight": torch.randn(2, 16) * 0.25,
            target + ".lora_B.weight": torch.randn(16, 2) * 0.25,
        },
        directory / "test.safetensors",
    )


class FluxTests(unittest.TestCase):
    @patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"})
    def test_real_runner(self):
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            directory = Path(tmp)
            tiny_model(directory)
            args = Namespace(
                model=directory / "base",
                lora=directory / "test.safetensors",
                device="cpu",
                seed=42,
                prompt="bike",
                trigger="blue",
                combined=False,
                strength=0.0,
            )
            off = run(args)
            self.assertLess(off["scores"]["total"], 1e-6)
            args.strength = 1.0
            on = run(args)
            self.assertEqual(len(on["per_prompt"]["custom"]), 3)
            self.assertGreater(on["scores"]["total"], 0.0)
            self.assertGreater(on["scores"]["low"], 0.0)
            self.assertEqual(on["mode"], "matched")
            args.strength = 0.0
            args.combined = True
            self.assertGreater(run(args)["scores"]["total"], 0.0)

            args.prompt = None
            args.strength = 1.0
            default = run(args)
            self.assertEqual(list(default["per_prompt"]), ["V1", "V4", "R1", "A1_parkour"])
            self.assertEqual([round(s, 4) for s in default["sigmas"]], [1.0, 0.9792, 0.9575])
