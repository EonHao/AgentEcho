"""Tiny random-weight models with the attention structure of the real ones (built from the real configs in
tests/model_configs), and a character-level tokenizer with a chat template."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from echo.latent.hf import TextLM

CONFIGS = Path(__file__).parent / "model_configs"


class FakeTok:
    """Printable ASCII round-trips exactly, one token per character; every other id decodes to a printable
    character, so text sampled from tiny models is never empty."""
    bos_token_id, eos_token_id = 1, 2

    def encode(self, text, add_special_tokens=False):
        out, i = ([1] if add_special_tokens else []), 0
        while i < len(text):
            if text.startswith("<bos>", i):
                out.append(1)
                i += 5
                continue
            c = ord(text[i])
            out.append(3 + (c - 32 if 32 <= c < 127 else c % 95))
            i += 1
        return out

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(32 + (t - 3) % 95) for t in ids if t >= 3)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "<bos>" + "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs) + \
            ("<model>" if add_generation_prompt else "")


def _cfg(name):
    return json.loads((CONFIGS / name / "config.json").read_text())["text_config"]


def tiny_ministral(seed=0) -> TextLM:
    from transformers import Ministral3Config, Ministral3ForCausalLM
    cfg = dict(_cfg("mistralai__Ministral-3-8B-Instruct-2512-BF16"))
    cfg.update(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
               head_dim=16, vocab_size=512, max_position_embeddings=4096)
    for k in ("architectures", "model_type"):
        cfg.pop(k, None)
    torch.manual_seed(seed)
    m = Ministral3ForCausalLM(Ministral3Config(**cfg))
    m.config._attn_implementation = "sdpa"
    return TextLM(m.float(), FakeTok(), max_mask_chunk=7)  # a small chunk exercises chunked prefill


def tiny_gemma(seed=0, window=8) -> TextLM:
    from transformers import Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig
    cfg = dict(_cfg("google__gemma-4-12B-it"))
    cfg.update(hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
               head_dim=16, global_head_dim=32, vocab_size=512, sliding_window=window, max_position_embeddings=4096,
               layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2)
    for k in ("architectures", "model_type", "per_layer_config"):
        cfg.pop(k, None)
    torch.manual_seed(seed)
    m = Gemma4UnifiedForCausalLM(Gemma4UnifiedTextConfig(**cfg))
    m.config._attn_implementation = "sdpa"
    return TextLM(m.float(), FakeTok(), max_mask_chunk=7)


def tiny_gemma_e4b(seed=0, window=8) -> TextLM:
    """Gemma 4 E-model structure: per-layer input embeddings and cross-layer KV sharing."""
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    cfg = dict(_cfg("google__gemma-4-E4B-it"))
    cfg.update(hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
               head_dim=16, global_head_dim=32, vocab_size=512, vocab_size_per_layer_input=512,
               hidden_size_per_layer_input=8, sliding_window=window, max_position_embeddings=4096,
               num_kv_shared_layers=3,
               layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
                            "sliding_attention", "full_attention", "sliding_attention", "full_attention"])
    for k in ("architectures", "model_type", "per_layer_config"):
        cfg.pop(k, None)
    torch.manual_seed(seed)
    m = Gemma4ForCausalLM(Gemma4TextConfig(**cfg))
    m.config._attn_implementation = "sdpa"
    return TextLM(m.float(), FakeTok(), max_mask_chunk=7)


MODELS = {"ministral3": tiny_ministral, "gemma4": tiny_gemma, "gemma4_e4b": tiny_gemma_e4b}
