"""Latent relay invariants on tiny random models with the Ministral 3 and Gemma 4 (incl. E4B) architectures."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from tiny_models import MODELS, tiny_gemma, tiny_ministral
from transformers import DynamicCache

from echo.latent import (
    HFModel,
    assemble_decider_cache,
    build_relay,
    decider_segments,
    pasted_text,
    prefill_worker,
    run_kv,
    run_latentmas,
)
from echo.latent.kvcomm import layer_importance, ranking, select_layers
from echo.latent.quant import dequantize, quantize

H, LABEL, UNITS, TAIL = 5, 2, [3, 4, 3, 5], 9


def _ids(n, seed):
    return torch.randint(3, 500, (n,), generator=torch.Generator().manual_seed(seed))


def _oracle(lm, header, spans, tail, *, tail_allow=None, span_allow=None):
    """One cache over the concatenation, with explicit allow-lists for spans and tail."""
    cache, pos = DynamicCache(), torch.empty(0, dtype=torch.long)
    _, pos, _ = lm.forward(header, torch.arange(H), cache, pos, None, logits_last=0)
    cur = H
    for i, sp in enumerate(spans):
        allow = span_allow[i](pos.numel()) if span_allow else None
        _, pos, _ = lm.forward(sp, torch.arange(cur, cur + sp.numel()), cache, pos, allow, logits_last=0)
        cur += sp.numel()
    allow = tail_allow(pos.numel()) if tail_allow else [torch.ones(pos.numel(), dtype=torch.bool)] * lm.n_layers
    o, *_ = lm.forward(tail, torch.arange(cur, cur + tail.numel()), cache, pos, allow, logits_last=tail.numel())
    return o.logits


def _relay(lm, header, spans, tail, units, layers=None, fidelity="bf16"):
    states, off = [], H
    for sp in spans:
        states.append(prefill_worker(lm, header, sp, off, LABEL, UNITS))
        off += sp.numel()
    rs = [build_relay(lm, st, u, layers=layers, fidelity=fidelity, decider_start=off) for st, u in zip(states, units)]
    cache, pos, allow = assemble_decider_cache(lm, states[0], rs)
    o, *_ = lm.forward(tail, torch.arange(off, off + tail.numel()), cache, pos, allow, logits_last=tail.numel())
    return o.logits, rs


@pytest.mark.parametrize("name", list(MODELS))
def test_plain_forward_matches_hf(name):
    lm, ids = MODELS[name](), _ids(30, 7)
    ref = lm.model(input_ids=ids.view(1, -1)).logits
    o, _, _ = lm.forward(ids, torch.arange(30), DynamicCache(), torch.empty(0, dtype=torch.long), None, logits_last=30)
    assert torch.allclose(ref, o.logits, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", list(MODELS))
def test_full_relay_equals_text_paste(name):
    lm, header, span, tail = MODELS[name](), _ids(H, 1), _ids(LABEL + sum(UNITS), 2), _ids(TAIL, 3)
    got, rs = _relay(lm, header, [span], tail, [range(len(UNITS))])
    assert torch.allclose(_oracle(lm, header, [span], tail), got, atol=1e-5, rtol=1e-4) and rs[0].nbytes > 0


@pytest.mark.parametrize("name", list(MODELS))
def test_two_workers_equal_concatenation_without_cross_attention(name):
    lm, header, s1, s2, tail = MODELS[name](), _ids(H, 7), _ids(LABEL + sum(UNITS), 8), _ids(LABEL + sum(UNITS), 99), _ids(TAIL, 9)

    def s2_allow(n):  # worker 2 never saw worker 1's span
        a = torch.ones(n, dtype=torch.bool)
        a[H:H + s1.numel()] = False
        return [a] * lm.n_layers
    ref = _oracle(lm, header, [s1, s2], tail, span_allow=[lambda n: None, s2_allow])
    got, _ = _relay(lm, header, [s1, s2], tail, [range(len(UNITS))] * 2)
    assert torch.allclose(ref, got, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", list(MODELS))
def test_layer_subset_equals_per_layer_masking(name):
    lm, header, span, tail = MODELS[name](), _ids(H, 5), _ids(LABEL + sum(UNITS), 6), _ids(TAIL, 7)
    layers, n_span = [0, lm.n_layers - 1], LABEL + sum(UNITS)

    def tail_allow(n):
        out = []
        for l in range(lm.n_layers):
            a = torch.ones(n, dtype=torch.bool)
            if l not in layers:
                a[H:H + n_span] = False
            out.append(a)
        return out
    got, rs = _relay(lm, header, [span], tail, [range(len(UNITS))], layers=layers)
    assert torch.allclose(_oracle(lm, header, [span], tail, tail_allow=tail_allow), got, atol=1e-5, rtol=1e-4)
    assert [bool(a.any()) for a in rs[0].allow] == [l in layers for l in range(lm.n_layers)]


def test_quantization_roundtrip_and_bytes():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 37, 128)
    for fid, bits, bound in (("int8", 8, 0.01), ("int4", 4, 0.12)):
        q = quantize(x, fid)
        assert q.nbytes == x.numel() * bits // 8 + x.numel() // 64 * 4
        assert (x - dequantize(q, torch.float32)).norm() / x.norm() < bound


def test_int4_relay_is_close_and_smaller():
    lm, header, span, tail = tiny_ministral(), _ids(H, 11), _ids(LABEL + sum(UNITS), 12), _ids(TAIL, 13)
    full, rf = _relay(lm, header, [span], tail, [range(len(UNITS))])
    q4, r4 = _relay(lm, header, [span], tail, [range(len(UNITS))], fidelity="int4")
    elements = rf[0].detail["payload"] // 2                        # 16-bit payload: 2 bytes per element
    assert r4[0].detail["payload"] == elements // 2 + elements // 16 * 4  # head_dim 16: one group per head row
    assert (full - q4).abs().max() < 0.5 * full.abs().max()


def test_kvcomm_ranking_and_selection():
    lm, header, span, tail = tiny_gemma(), _ids(H, 21), _ids(LABEL + sum(UNITS), 22), _ids(TAIL, 23)
    st = prefill_worker(lm, header, span, H, LABEL, UNITS)
    imp = layer_importance(lm, st, tail.tolist(), H + span.numel())
    assert imp.shape == (lm.n_layers,) and (imp >= 0).all() and imp.sum() > 0
    rank = ranking([imp])
    assert sorted(rank) == list(range(lm.n_layers)) and rank[0] == int(torch.argmax(imp))
    assert select_layers(rank, 0.1) == [rank[0]] and len(select_layers(rank, 0.5)) == 3


def _hf(lm, **kw):
    return HFModel(lm, "tiny", max_tokens=6, **kw)


@pytest.mark.parametrize("name", list(MODELS))
def test_decider_kv_channel_equals_text_paste(name):
    """Harness level: one worker's message relayed as full KV gives the decider the same greedy reply as the same
    message pasted as text, and the segments are exactly the pasted prompt."""
    model = _hf(MODELS[name]())
    msgs = [("Person 2", "I have the following information:\n", ["The bridge is out.", "The tunnel is open."])]
    vote_t = "Previous messages from other people:\n%group_discussion%\nPlease decide."
    segs = decider_segments(model, "Decider facts.", vote_t, msgs)
    text = vote_t.replace("%group_discussion%", pasted_text(msgs))
    pasted = model.render([{"role": "system", "content": "Decider facts."}, {"role": "user", "content": text}])
    assert segs.ids == model.enc(pasted)
    kv, detail = run_kv(model, segs, "kv_full", key="k")
    assert kv.text == model.chat([{"role": "system", "content": "Decider facts."}, {"role": "user", "content": text}],
                                 key="k").text
    assert detail["bytes"] > 0


def test_kv_protocols_run_and_account_bytes():
    model = _hf(tiny_gemma())
    msgs = [("Person 2", "I have the following information:\n", ["a fact.", "b fact."]),
            ("Person 3", "I have the following information:\n", ["c fact."])]
    segs = decider_segments(model, "sys", "M:\n%group_discussion%\nVote.", msgs)
    full = run_kv(model, segs, "kv_full", key="k")[1]["bytes"]
    q4 = run_kv(model, segs, "kv_int4", key="k")[1]["bytes"]
    comm = run_kv(model, segs, "kvcomm", key="k", layers_rank=list(range(model.lm.n_layers)), ratio=0.5)[1]
    assert q4 < full and comm["bytes"] < full and comm["layers"] == [0, 1, 2]


_W = [[{"role": "system", "content": "Facts: the bridge is out."}, {"role": "user", "content": "Write to Person 1."}],
      [{"role": "system", "content": "Facts: the tunnel is open."}, {"role": "user", "content": "Write to Person 1."}]]
_D = [{"role": "system", "content": "Task."}, {"role": "user", "content": "Their messages were passed in latent form. Vote."}]


@pytest.mark.parametrize("name", list(MODELS))
def test_latentmas_chain_without_latent_steps_is_one_forward(name):
    """With m = 0 the chain is the concatenation of the prompts (one BOS) read in one cache, relay included."""
    model = _hf(MODELS[name]())
    out, d = run_latentmas(model, _W, _D, m=0, key="k")
    ids = [x for i, c in enumerate(_W + [_D]) for x in model.enc(model.render(c))[(i > 0):]]
    assert d["slots"] == len(ids) - len(model.enc(model.render(_D))) + 1
    assert out.text == model.complete(DynamicCache(), torch.empty(0, dtype=torch.long), None, ids, 0, key="k").text


@pytest.mark.parametrize("name", ["ministral3", "gemma4_e4b"])
def test_latentmas_latent_steps_extend_the_chain(name):
    model = _hf(MODELS[name]())
    base = run_latentmas(model, _W, _D, m=0, key="k")[1]
    out, d = run_latentmas(model, _W, _D, m=3, key="k")
    realigner = model._realigner
    assert d["slots"] == base["slots"] + 6 and d["bytes"] > base["bytes"] and d["chain_bytes"] > d["bytes"]
    run_latentmas(model, _W[:1], _D, m=1, key="k")
    assert model._realigner is realigner
    assert run_latentmas(model, [], _D, m=3, key="k")[0].text == model.chat(_D, key="k").text


def test_sampling_is_seeded_by_key():
    model = _hf(tiny_ministral(), sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 64})
    msgs = [{"role": "user", "content": "hello"}]
    assert model.chat(msgs, key="a").text == model.chat(msgs, key="a").text
    assert len({model.chat(msgs, key=k).text for k in "abcdefgh"}) > 1
