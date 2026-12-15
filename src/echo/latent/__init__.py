"""Latent (KV) communication for open models: exact KV relay, int4 quantization, KVComm and LatentMAS."""
from .channel import PROTOCOLS, Segments, decider_segments, pasted_text, run_kv
from .hf import HFModel, TextLM, load_hf_model, load_text_lm
from .latentmas import run_latentmas
from .relay import RelayMessage, WorkerState, assemble_decider_cache, build_relay, prefill_worker
