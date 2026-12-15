from __future__ import annotations

from ..config import ROOT, model_config
from .base import ChatModel, Completion, answered, resample
from .cache import Cache
from .mock import MockModel
from .openai_compat import OpenAICompatModel


def load_model(name: str, cache: bool = True, concurrency: int | None = None) -> ChatModel:
    """`concurrency` overrides the config's cap on requests in flight (e.g. for short coding calls)."""
    cfg = model_config(name)
    if concurrency:
        cfg = {**cfg, "concurrency": concurrency}
    return OpenAICompatModel(cfg, Cache(ROOT / "cache" / f"{name}.sqlite") if cache else None)
