"""A Hugging Face decoder with explicit positions and per-layer attention masks, for KV relay.

* Every forward receives absolute positions; a pre-hook on every attention module replaces the attention mask with
  one computed from positions, the layer type (full or sliding window) and a per-layer allow-list of cache slots.
  This makes layer subsets (KVComm), dropped slots and gaps in positions exact.
* Caches are `DynamicCache()` without a config: sliding layers keep every position and the window is enforced by
  the mask.
* Cross-layer KV sharing (Gemma 4 E-models): the last `num_kv_shared_layers` decoder layers own no cache and read the
  KV of the last earlier layer of the same type; `n_layers` counts the layers that own KV (the ones transmitted), and
  every decoder layer attends with the mask of its KV source.

`HFModel` puts a `TextLM` behind the repo's ChatModel interface (chat template, model-card sampling), so the same
object serves text protocols and KV protocols.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from transformers import DynamicCache

from ..llm.base import Completion


@dataclass
class ForwardOut:
    logits: torch.Tensor | None  # [1, k, V] for the last k positions
    hidden: torch.Tensor | None  # [1, L, d] final-norm hidden states (if requested)


def _find_decoder(model: nn.Module) -> nn.Module:
    best = None
    for m in model.modules():
        layers = getattr(m, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) and hasattr(layers[0], "self_attn") and hasattr(m, "norm"):
            if best is None or len(layers) > len(best.layers):
                best = m
    if best is None:
        raise RuntimeError("could not locate the text decoder (module with .layers[*].self_attn and .norm)")
    return best


class TextLM:
    def __init__(self, model: nn.Module, tokenizer, *, max_mask_chunk: int = 1024):
        self.model, self.tok, self.max_mask_chunk = model.eval(), tokenizer, max_mask_chunk
        self.decoder = _find_decoder(model)
        cfg = getattr(self.decoder, "config", None) or model.config
        self.cfg = cfg
        n_dec = len(self.decoder.layers)
        lt = list(getattr(cfg, "layer_types", None) or ["full_attention"] * n_dec)
        if any(t not in ("full_attention", "sliding_attention") for t in lt):
            raise NotImplementedError(f"unsupported layer types {sorted(set(lt))}")
        attn = [layer.self_attn for layer in self.decoder.layers]
        shared = [bool(getattr(a, "is_kv_shared_layer", False)) for a in attn]
        n_kv = shared.index(True) if any(shared) else n_dec
        if any(shared[:n_kv]) or not all(shared[n_kv:]):
            raise NotImplementedError("KV-shared layers must form a suffix of the decoder")
        src = list(range(n_dec))
        for i in range(n_kv, n_dec):
            owners = [j for j in range(n_kv) if lt[j] == lt[i] and getattr(attn[j], "store_full_length_kv", False)]
            if len(owners) != 1:
                raise RuntimeError(f"layer {i}: expected one KV source of type {lt[i]}, found {owners}")
            src[i] = owners[0]
        self.n_decoder_layers, self.n_layers, self.kv_source = n_dec, n_kv, src
        self.kv_consumers = [[i for i in range(n_dec) if src[i] == s] for s in range(n_kv)]
        self.is_sliding = [t == "sliding_attention" for t in lt[:n_kv]]
        self.window = getattr(cfg, "sliding_window", None)
        if any(self.is_sliding) and not self.window:
            raise ValueError("sliding layers without sliding_window in config")
        self.per_layer_input = bool(getattr(cfg, "hidden_size_per_layer_input", 0))
        self.pad_id = getattr(cfg, "pad_token_id", None)
        if self.per_layer_input and self.pad_id is None:
            raise ValueError("per-layer-input model without pad_token_id")
        self._layer_masks: list[torch.Tensor] | None = None
        self._hidden: list[torch.Tensor] | None = None
        self._attn: list[list] | None = None
        self._attn_reduce = None
        self._eager = False
        for i, layer in enumerate(self.decoder.layers):
            layer.self_attn.register_forward_pre_hook(self._mask_hook(i), with_kwargs=True)
            layer.self_attn.register_forward_hook(self._attn_hook(i), with_kwargs=True)
        self.decoder.norm.register_forward_hook(self._hidden_hook)

    # ------------------------------------------------------------------ hooks
    def _mask_hook(self, i: int):
        def hook(module, args, kwargs):
            if self._layer_masks is None:
                return None
            hs = kwargs.get("hidden_states", args[0] if args else None)
            m = self._layer_masks[self.kv_source[i]].to(hs.device)
            if self._eager:  # eager attention adds the mask to the scores
                m = torch.zeros(m.shape, dtype=hs.dtype, device=hs.device).masked_fill(~m, torch.finfo(hs.dtype).min)
            kwargs["attention_mask"] = m
            return args, kwargs
        return hook

    def _attn_hook(self, i: int):
        def hook(module, args, kwargs, output):
            if self._attn is not None and isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                a = output[1].detach()
                self._attn[i].append(self._attn_reduce(i, a) if self._attn_reduce else a.float())
        return hook

    def _hidden_hook(self, module, inp, out):
        if self._hidden is not None:
            self._hidden.append(out.detach())

    @contextmanager
    def capture_attention(self, reduce=None):
        """Eager attention; records per decoder layer the attention probabilities [1, Hq, Lq, Lkv] of every forward
        inside the context, or `reduce(layer, probs)` of them."""
        prev = getattr(self.decoder.config, "_attn_implementation", "sdpa")
        self.decoder.set_attn_implementation("eager")
        self._eager, self._attn, self._attn_reduce = True, [[] for _ in range(self.n_decoder_layers)], reduce
        try:
            yield self._attn
        finally:
            self._eager, self._attn, self._attn_reduce = False, None, None
            self.decoder.set_attn_implementation(prev)

    # ------------------------------------------------------------------ properties
    @property
    def embed(self) -> nn.Module:
        return self.decoder.embed_tokens

    def embed_scale(self) -> float:
        sc = getattr(self.embed, "embed_scale", None)
        return float(sc) if sc is not None else 1.0

    def mean_input_embedding_norm(self, chunk: int = 32768) -> float:
        W, total = self.embed.weight, 0.0
        for s in range(0, W.shape[0], chunk):
            total += W[s:s + chunk].float().norm(dim=-1).sum().item()
        return total / W.shape[0] * self.embed_scale()

    @property
    def device(self) -> torch.device:
        return self.decoder.layers[0].self_attn.q_proj.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.decoder.layers[0].self_attn.q_proj.weight.dtype

    # ------------------------------------------------------------------ masks and forward
    def build_masks(self, q_pos: torch.Tensor, kv_pos: torch.Tensor, allow) -> list[torch.Tensor]:
        """[1, 1, Lq, Lkv] boolean masks per KV layer: allowed, not in the future, within the window."""
        q, k = q_pos.view(-1, 1), kv_pos.view(1, -1)
        causal, cache, out = k <= q, {}, []
        for l in range(self.n_layers):
            a = allow[l]
            key = (self.is_sliding[l], id(a) if a is not None else None)
            if key not in cache:
                m = causal & ((q - k) < self.window) if self.is_sliding[l] else causal
                if a is not None:
                    m = m & a.view(1, -1)
                cache[key] = m.view(1, 1, *m.shape)
            out.append(cache[key])
        return out

    @torch.no_grad()
    def forward(self, ids, positions, cache: DynamicCache, cache_positions, allow=None, *, logits_last: int = 1,
                want_hidden: bool = False, embeds: torch.Tensor | None = None):
        """Appends `ids` (or `embeds`) at absolute `positions` to `cache`, in chunks. `cache_positions` are the
        positions of the slots already cached; `allow` the per-layer allow-lists over them (None = all). Returns the
        output, the new slot positions and the extended allow-lists (None if none were given)."""
        dev = self.device
        if embeds is not None:
            embeds, L = embeds.to(dev, self.dtype), embeds.shape[0]
        else:
            ids, L = ids.to(dev), ids.numel()
        positions, cache_positions = positions.to(dev), cache_positions.to(dev)
        given = allow is not None
        allow = [a.to(dev) if a is not None else None for a in (allow if given else [None] * self.n_layers)]
        hidden, logits, first_needed = [], [], L - logits_last
        for s in range(0, L, self.max_mask_chunk):
            e = min(L, s + self.max_mask_chunk)
            kv_pos = torch.cat([cache_positions, positions[:e]])
            full = [torch.cat([a, torch.ones(e, dtype=torch.bool, device=dev)]) if a is not None else None
                    for a in allow]
            q_pos = positions[s:e]
            self._layer_masks = self.build_masks(q_pos, kv_pos, full)
            self._hidden = [] if want_hidden else None
            keep = max(0, e - max(s, first_needed)) if logits_last else 0
            try:
                if embeds is not None:
                    inp = {"inputs_embeds": embeds[s:e].unsqueeze(0)}
                    if self.per_layer_input:  # soft inputs take the per-layer token embedding of PAD
                        pad = torch.full((1, e - s), int(self.pad_id), dtype=torch.long, device=dev)
                        inp["per_layer_inputs"] = self.decoder.get_per_layer_inputs(pad, None)
                else:
                    inp = {"input_ids": ids[s:e].view(1, -1)}
                out = self.model(**inp, position_ids=q_pos.view(1, -1), past_key_values=cache, use_cache=True,
                                 attention_mask=None, logits_to_keep=max(keep, 1))
            finally:
                self._layer_masks = None
            if want_hidden:
                hidden.append(self._hidden[-1])
                self._hidden = None
            if keep:
                logits.append(out.logits[:, -keep:, :])
        new_allow = [torch.cat([a, torch.ones(L, dtype=torch.bool, device=dev)]) if a is not None else None
                     for a in allow] if given else None
        return (ForwardOut(torch.cat(logits, 1) if logits else None, torch.cat(hidden, 1) if want_hidden else None),
                torch.cat([cache_positions, positions]), new_allow)

    @torch.no_grad()
    def decode(self, cache, cache_positions, allow, first_logits, next_pos: int, max_new: int, *,
               sampling: dict | None = None, generator: torch.Generator | None = None,
               stop_ids: Sequence[int] = ()) -> tuple[list[int], bool]:
        """Samples from `first_logits` on (greedy when the temperature is 0 or unset). -> (ids, hit max_new)."""
        out, logits, pos = [], first_logits, next_pos
        for _ in range(max_new):
            t = sample_token(logits, sampling or {}, generator)
            if t in stop_ids:
                return out, False
            out.append(t)
            o, cache_positions, allow = self.forward(torch.tensor([t]), torch.tensor([pos]), cache, cache_positions,
                                                     allow, logits_last=1)
            logits, pos = o.logits[0, -1], pos + 1
        return out, True


def sample_token(logits: torch.Tensor, sampling: dict, generator: torch.Generator | None) -> int:
    temp = sampling.get("temperature") or 0.0
    if temp <= 0:
        return int(torch.argmax(logits).item())
    lg = logits.float() / temp
    if sampling.get("top_k"):
        kth = torch.topk(lg, min(int(sampling["top_k"]), lg.numel())).values[-1]
        lg = lg.masked_fill(lg < kth, float("-inf"))
    probs = torch.softmax(lg, -1)
    if sampling.get("top_p") and sampling["top_p"] < 1:
        sp, si = torch.sort(probs, descending=True)
        drop = torch.cumsum(sp, -1) - sp > sampling["top_p"]
        probs = probs.scatter(0, si, sp.masked_fill(drop, 0.0))
        probs = probs / probs.sum()
    return int(torch.multinomial(probs.cpu(), 1, generator=generator).item())


class HFModel:
    """ChatModel over an in-process TextLM: chat template, model-card sampling seeded by the call key, and a lock,
    since TextLM keeps per-forward state."""

    def __init__(self, lm: TextLM, name: str, *, sampling: dict | None = None, max_tokens: int = 2048,
                 chat_kwargs: dict | None = None):
        self.lm, self.tok, self.name = lm, lm.tok, name
        self.sampling, self.max_tokens, self.chat_kwargs = dict(sampling or {}), max_tokens, dict(chat_kwargs or {})
        self.lock = threading.RLock()
        ids = {getattr(self.tok, "eos_token_id", None)}
        gen = getattr(getattr(lm.model, "generation_config", None), "eos_token_id", None)
        ids |= set(gen) if isinstance(gen, (list, tuple)) else {gen}
        self.stop_ids = sorted(i for i in ids if i is not None)

    def render(self, messages: list[dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **self.chat_kwargs)

    def enc(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False) if text else []

    def generator(self, key: str) -> torch.Generator:
        return torch.Generator().manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))

    def complete(self, cache, positions, allow, tail: list[int], start: int, *, key: str) -> Completion:
        """Appends the prompt tail at `start` and samples the reply."""
        t0 = time.time()
        with self.lock:
            o, positions, allow = self.lm.forward(torch.tensor(tail), torch.arange(start, start + len(tail)), cache,
                                                  positions, allow, logits_last=1)
            out, hit = self.lm.decode(cache, positions, allow, o.logits[0, -1], start + len(tail), self.max_tokens,
                                      sampling=self.sampling, generator=self.generator(key), stop_ids=self.stop_ids)
        return Completion(self.tok.decode(out, skip_special_tokens=True).strip(), input_tokens=start + len(tail),
                          output_tokens=len(out), finish_reason="length" if hit else "stop", latency=time.time() - t0)

    def chat(self, messages: list[dict], *, key: str) -> Completion:
        ids = self.enc(self.render(messages))
        cache = DynamicCache()
        return self.complete(cache, torch.empty(0, dtype=torch.long), None, ids, 0, key=key)


def load_tokenizer(path: str):
    """Mistral-family tokenizers need `fix_mistral_regex=True` for correct pre-tokenization."""
    from transformers import AutoConfig, AutoTokenizer
    try:
        mt = AutoConfig.from_pretrained(path).model_type
    except Exception:
        mt = ""
    kw = {"fix_mistral_regex": True} if ("mistral" in mt or "ministral" in mt or "mistral" in path.lower()) else {}
    return AutoTokenizer.from_pretrained(path, **kw)


def load_text_lm(path: str, *, dtype=torch.bfloat16, device_map="auto", attn_implementation: str = "sdpa",
                 max_mask_chunk: int = 1024) -> TextLM:
    """Loads a decoder; multimodal checkpoints load with their conditional-generation class and are used through
    text only. Refuses to run with missing or mismatched weights."""
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(path)
    subs = list(getattr(cfg, "sub_configs", {}) or {})
    attn = {k: (attn_implementation if k == "text_config" else "eager") for k in subs} if "text_config" in subs \
        else attn_implementation
    kw = dict(dtype=dtype, device_map=device_map, attn_implementation=attn, output_loading_info=True)
    try:
        model, info = AutoModelForCausalLM.from_pretrained(path, **kw)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model, info = AutoModelForImageTextToText.from_pretrained(path, **kw)
    bad = list(info.get("missing_keys") or []) + list(info.get("mismatched_keys") or [])
    if bad:
        raise RuntimeError(f"{path}: {len(bad)} missing or mismatched weights, e.g. {bad[:5]}")
    return TextLM(model, load_tokenizer(path), max_mask_chunk=max_mask_chunk)


def load_hf_model(name: str, path: str | None = None, **kw) -> HFModel:
    """The model of configs/models/<name>.yaml in process, with the same decoding as its served version."""
    from ..config import model_config
    cfg = model_config(name)
    extra = dict(cfg.get("extra_body") or {})
    sampling = dict(cfg.get("sampling") or {})
    if "top_k" in extra:
        sampling["top_k"] = extra["top_k"]
    return HFModel(load_text_lm(path or cfg.get("hf_path") or cfg["model"], **kw), name, sampling=sampling, max_tokens=cfg["max_tokens"],
                   chat_kwargs=extra.get("chat_template_kwargs"))
