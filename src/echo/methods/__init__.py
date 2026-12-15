from __future__ import annotations

from .agentprune import AgentPrune
from .backchannel import ListBackChannel, RevealMissing, fingerprint, missing_sets
from .bandmas import Bandmas, BandmasContract
from .base import Method, Participant, Unlimited
from .confederates import Confederates
from .orchestration import Secretary
from .prompting import InformingAsymmetry, ShareAll, TheoryOfMind
from .protocol import RevealAll, RevealUnique, ShareOnRequest

_SIMPLE = {"default": Method, "share_all": ShareAll, "informing_asymmetry": InformingAsymmetry, "tom": TheoryOfMind,
           "reveal_all": RevealAll, "reveal_unique": RevealUnique, "share_on_request": ShareOnRequest, "secretary": Secretary,
           "reveal_missing": RevealMissing, "backchannel_list": ListBackChannel,
           "agentprune": AgentPrune, "bandmas": Bandmas, "bandmas_full": BandmasContract}


def method_name(spec: str | dict) -> str:
    if isinstance(spec, str):
        return spec
    params = "_".join(f"{k}{'' if v is True else v}" for k, v in sorted(spec.items()) if k != "name" and v is not False)
    return f"{spec['name']}_{params}" if params else spec["name"]


def make_method(spec: str | dict, pool=()) -> Method:
    """`spec` is a method name, or a dict with `name` and parameters, e.g. {name: confederates, variant: held, count: 3}."""
    name, params = (spec, {}) if isinstance(spec, str) else (spec["name"], {k: v for k, v in spec.items() if k != "name"})
    if params.pop("unlimited", False):
        return Unlimited(make_method({"name": name, **params}, pool))
    if name == "confederates":
        return Confederates(params["variant"], int(params["count"]), pool)
    if name not in _SIMPLE:
        raise KeyError(f"unknown method {name}")
    return _SIMPLE[name](**params)
