import json
import math
import resource
import sys
import time

import torch
import torch.nn.functional as F

from artifacts.recovery.trainer import dflash2_gguf as gg
from artifacts.recovery.trainer.dflash2_calibration import _prepare_dflash2_streams
from artifacts.recovery.trainer.dflash2_model import DFlash2Control, greedy_walk_lattice
from artifacts.recovery.trainer.synthetic_fixtures import write_dflash2_gguf
from bitdraft.io import sha256_file
from bitdraft.model.calibration import SampledSequence, Selection, _device_bound, fit_rows
from bitdraft.model.gguf_io import open_gguf

from .assets import MASK, OUT, RAW, SHA, TARGET_SHA, D, V, config, source, tables

START = time.monotonic()
STAGES = []


def stage(name):
    item = dict(
        stage=name,
        seconds=round(time.monotonic() - START, 3),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    STAGES.append(item)
    print(item, flush=True)


def sample(seed):
    rng = torch.Generator().manual_seed(seed)
    return SampledSequence(
        f"synthetic-{seed}",
        torch.randn(65, D * 5, generator=rng),
        tuple(torch.randint(V, (65,), generator=rng).tolist()),
        (8, 24, 40, 64),
        False,
    )


def evaluate(m):
    x = sample(20261231)
    h = m.group_hidden(x.features, x.tokens, x.anchors)
    fused = m.fusion(x.features[:64])
    hh = m.group_hidden(F.pad(fused, (0, 0, 0, 1)), x.tokens, x.anchors, fused=True)
    assert torch.equal(h, hh)
    logits = m.scores(h)
    c, s, _ = m.selector_lattice(h, torch.tensor([x.tokens[i] for i in x.anchors]))
    draft = torch.tensor(greedy_walk_lattice(c, s))
    assert h.shape == (4, 16, D) and logits.shape == (4, 16, V) and draft.shape == (4, 15)
    assert all(torch.isfinite(y).all() for y in (h, logits, s))
    stage("finite forward and exact fused parity")
    return dict(hidden=h, logits=logits, candidates=c, lattice=s, draft=draft)


def calibrate(m):
    x = sample(20261230)
    states, meta = _prepare_dflash2_streams(m, Selection((x,), {}), 16)
    enc, pos, p, _, local, slots, cr, br, n, b = meta[0]
    state = states[0]
    report = {}
    for i, layer in enumerate(m.blocks):
        r = layer.attend(state, layer.context(enc, pos, None, cr), p, local, slots, None, br)
        z, dyn = layer.prepare_ffn_input(r, n, b)
        for names in [("gate", "up"), ("down",)]:
            projs = [getattr(layer, k) for k in names]
            weights = (
                torch.cat([q.latent_sign for q in projs])
                if len(projs) > 1
                else projs[0].latent_sign
            )
            bound = _device_bound(projs[0], [z], weights)
            del weights
            projs[0].log_clip.fill_(math.log(bound))
            for k, q in zip(names, projs, strict=True):
                report[f"{i}.{k}"] = dict(
                    bits=q.bits, bound=bound, **fit_rows(q, [z], q.latent_sign, True)
                )
            if names[0] == "gate":
                z = F.silu(layer.gate(z)) * layer.up(z)
        state = layer.finish_ffn_output(r, layer.down(z), dyn, n, b)
        stage(f"calibrated layer {i}")
    return report


def metadata(m):
    path = OUT / "geometry.gguf"
    write_dflash2_gguf(
        path,
        m.geometry,
        {},
        MASK,
        {
            "dflash.context_length": 1048576,
            "dflash.vocab_size": V,
            "dflash.attention.causal": False,
            "dflash.rope.dimension_count": 128,
        },
    )
    with open_gguf(path) as reader:
        fields = [
            (k, bytes(v.raw_kv))
            for k, v in reader.fields.items()
            if v.raw_kv is not None and not k.startswith("GGUF.")
        ]
    m.gguf_raw_metadata = tuple(fields)
    m.source_sha256 = SHA
    m.target_tables_sha256 = TARGET_SHA
    m.native_codes = tuple(
        (
            k,
            tuple(x.shape[:-1]) + (2 * x.shape[-1],),
            "BF16",
            x.bfloat16().view(torch.uint8).numpy().tobytes(),
        )
        for k, x in gg._frozen_operands(m).items()
    )


def load(bits):
    assert sha256_file(RAW) == SHA
    t = source()
    emb, head = tables()
    stage("verified files and shapes")
    from .reload import MappedTables

    with MappedTables((emb, head)) as mode:
        model = DFlash2Control(
            t,
            emb,
            head,
            MASK,
            geometry=config(),
            plain=not bits,
            gate_up_bits=bits or 4,
            vocab_dtype=torch.bfloat16,
        )
    assert mode.borrowed == 2
    del t, emb, head
    stage("loaded control")
    return model


def compare(a, b):
    rec = {}
    for key in ("hidden", "logits"):
        x, y = a[key][:, 1:], b[key][:, 1:]
        rec[key] = {
            "relative_l2": float((x - y).norm() / x.norm()),
            "mean_cosine": float(F.cosine_similarity(x, y, dim=-1).mean()),
        }
    rec["unary_matches"] = int((a["candidates"][:, 1:, 0] == b["candidates"][:, 1:, 0]).sum())
    rec["draft_matches"] = int((a["draft"] == b["draft"]).sum())
    rec["positions"] = a["draft"].numel()
    return rec


def run(mode):
    torch.set_num_threads(5)
    bits = 0 if mode == "bf16" else int(mode[-1])
    tag = "bf16" if not bits else f"w1a{bits}"
    path = OUT / (tag + ".gguf")
    rec = dict(mode=mode, torch=torch.__version__, stages=STAGES)
    if mode.startswith("reload"):
        from .reload import reload_model

        m, rec["reload"] = reload_model(path)
        stage("reloaded")
    else:
        m = load(bits)
        if bits:
            rec["calibration"] = calibrate(m)
            metadata(m)
            rec["export"] = gg.export_dflash2_w1ax(
                m,
                path,
                {
                    "control.source_sha256": SHA,
                    "control.calibration": "synthetic-20261230",
                    "control.frozen": "BF16",
                },
            )
            stage("export and byte readback")
    rec["frozen_bytes"], rec["trainable_bytes"] = m.resident_bytes()
    rec["native_cache_bytes"] = sum(len(x[3]) for x in m.native_codes)
    data = evaluate(m)
    rec["draft"] = data["draft"].tolist()
    rec["rms"] = {k: float(data[k].square().mean().sqrt()) for k in ("hidden", "logits")}
    if bits:
        rec["vs_bf16"] = compare(torch.load(OUT / "bf16.pt", weights_only=True), data)
    if mode.startswith("reload"):
        prev = torch.load(OUT / (tag + ".pt"), weights_only=True)
        rec["max_abs"] = {k: float((v - prev[k]).abs().max()) for k, v in data.items()}
        print(rec["max_abs"], flush=True)
        assert all(v == 0 for v in rec["max_abs"].values())
        from .single import single

        single(m, tag)
        stage("single anchor reference")
    else:
        torch.save(data, OUT / (tag + ".pt"))
    stage("complete")
    (OUT / (mode + ".json")).write_text(json.dumps(rec, indent=2) + "\n")
    print(rec.get("vs_bf16"), flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        run(sys.argv[1])
