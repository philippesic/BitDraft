import json
import math
import struct
import sys
from pathlib import Path

import arithmetic as cpu
import head
import numpy as np
import torch
import torch.nn.functional as F

from artifacts.recovery.compression.assets import MASK, OUT, TABLES, D, V
from artifacts.recovery.compression.control import sample
from artifacts.recovery.trainer import dflash2_gguf as gg
from artifacts.recovery.trainer.dflash2_model import dflash2_conv
from bitdraft.model.gguf_io import open_gguf
from bitdraft.model.w1m import Projection, rms, rope

torch.set_num_threads(5)
torch.set_grad_enabled(False)
tag, mode = sys.argv[1:3]
assert tag in ("w1a4", "w1a8")
assert mode in ("python", "local", "rounded", "codes", "cpu", "cpu_fc", "cpu_sum")
local = mode == "local"
match = mode.startswith("cpu")
rounded = mode in ("local", "rounded")
trace = "--blind" not in sys.argv
assert trace or mode in ("cpu", "python", "rounded")
if trace:
    nodes = [line.split("\t") for line in Path("nodes.tsv").read_text().splitlines()]
    assert len(nodes) == 679 and nodes[0][8:] == ["fc.weight", "inp_target_features"]
    assert nodes[678][1] == "dflash2_lattice"
report = {}
x = sample(20261231)
features = x.features[:8]
tokens = [x.tokens[8]] + [MASK] * 15
fixture = struct.pack("<Iiiii", 0x49324644, 8, D * 5, 1, 16) + features.numpy().tobytes()
fixture += struct.pack("<40i", *range(8), *tokens, *range(8, 24))
assert fixture == (OUT / "native-input.bin").read_bytes()


def native(i):
    row = nodes[i]
    assert int(row[0]) == i
    dtype = {"f32": np.float32, "i32": np.int32, "f16": np.float16}[row[3]]
    return (
        torch.from_numpy(np.fromfile(f"{i}.bin", dtype=dtype))
        .reshape(*map(int, row[4:8][::-1]))
        .squeeze()
    )


def measure(key, actual, expected):
    a, b = actual.float().reshape(-1), expected.float().reshape(-1)
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    delta = a - b
    report[key] = dict(
        neq=int((a != b).sum()),
        n=a.numel(),
        max_abs=float(delta.abs().max()),
        rel=float(delta.norm() / b.norm().clamp_min(1e-20)),
    )
    return report[key]


def compare(key, actual, i):
    if not trace:
        return actual
    expected = native(i).reshape_as(actual)
    measure(key, actual, expected)
    return expected if local else actual


def table(name):
    return torch.from_file(str(OUT / (name + ".bf16")), size=V * D, dtype=torch.bfloat16).view(V, D)


def weight(name, raw=False):
    item = records[name]
    if item.tensor_type.name == "BF16":
        offset = item.data_offset // 2
        data = torch.from_file(
            str(OUT / (tag + "-native.gguf")), size=offset + item.n_elements, dtype=torch.bfloat16
        )
        w = data[offset:].reshape(tuple(map(int, item.shape[::-1])))
        return w if raw else w.float()
    return gg._decode_any_tensor(item, tuple(map(int, item.shape[::-1])))


def dense(key, a, i, name):
    if trace:
        assert nodes[i][2] == "MUL_MAT" and nodes[i][8] == name
    assert records[name].tensor_type.name == "BF16"
    if key == "fusion" and mode in ("cpu_fc", "cpu_sum"):
        x = a if mode == "cpu_fc" else a.bfloat16().float()
        return compare(key, F.linear(x, weight(name)), i)
    if match:
        return compare(key, cpu.linear(a, weight(name, raw=True)), i)
    w = weight(name)
    if local:
        measure(key + ".unrounded", F.linear(a, w), native(i))
    return compare(key, F.linear(a.bfloat16().float() if rounded else a, w), i)


def norm(key, a, name, i):
    if match:
        return compare(key, cpu.rms(a, cfg.epsilon) * weight(name), i)
    return compare(key, rms(a, weight(name), cfg.epsilon), i)


def conv(key, a, dyn, name, side, i):
    result = dflash2_conv(
        a, dyn, weight(name), side, n_blocks=1, block_size=16, group_size=cfg.conv_group_size
    )
    return compare(key, result, i)


def pack(key, a, i, name):
    if trace:
        assert nodes[i][2] == "W1AX_PACK" and nodes[i][9] == name + ".w1ax_gain"
    bits = int(reader.fields[name + ".w1ax.bits"].contents())
    bound = float(reader.fields[name + ".w1ax.clip"].contents())
    gain = weight(name + ".w1ax_gain")
    p = Projection(
        torch.ones((1, 1)),
        bits,
        torch.nn.Parameter(gain.log()),
        torch.nn.Parameter(torch.tensor(math.log(bound))),
    )
    if not match:
        codes, _, step, _ = p._quantize_detail(a)
    else:
        codes = (a * gain * torch.tensor(p.maximum / bound)).clamp(-p.maximum, p.maximum).round()
        step = torch.tensor(bound / p.maximum)
    if not trace:
        return codes, step
    packed = native(i)
    expected = packed.view(torch.int8)[: a.numel()].view_as(a).float()
    beta, sums = packed.view(torch.float32)[-32:].chunk(2)
    assert (beta == beta[0]).all() and torch.equal(expected.sum(-1) * beta, sums)
    measure(key, codes, expected)
    measure(key + ".step", step, beta[0])
    if local:
        inv = torch.tensor(p.maximum / bound, dtype=torch.float32)
        exact = (a * gain * inv).clamp(-p.maximum, p.maximum).round()
        measure(key + ".direct", exact, expected)
        assert torch.equal(exact, expected)
        assert torch.equal(torch.tensor(bound / p.maximum), beta[0])
    if local or mode == "codes":
        return expected, beta[0]
    return codes, step


def binary(key, packed, i, name):
    if trace:
        assert nodes[i][2] == "W1A1_MUL_MAT" and nodes[i][8] == name + ".w1a1_packed"
    codes, step = packed
    scale = weight(name + ".w1a1_scale")
    mid = weight(name + ".w1ax_midpoint")
    raw = records[name + ".w1a1_packed"].data.view(np.uint8).reshape(len(scale), -1)
    dots = []
    for start in range(0, len(scale), 512):
        signs = (
            torch.from_numpy(np.unpackbits(raw[start : start + 512], axis=-1, bitorder="little"))
            .float()
            .mul_(2)
            .sub_(1)
        )
        dots.append(F.linear(codes, signs))
    dot = torch.cat(dots, -1)
    scaled = (dot * scale) * step
    sums = codes.sum(-1, keepdim=True) * step
    out = torch.addcmul(scaled, sums, mid) if match else scaled + sums * mid
    return compare(key, out, i)


def layer(j, enc, state):
    p, k = f"blk.{j}.", f"{j}."
    c, b = 3 + j * 13, 69 + j * 109
    if trace:
        assert nodes[b + 108 + (j == 4)][1] == f"l_out-{j}"

    def qk(label, a, at, name, start):
        h = cfg.heads if name == "q" else cfg.kv_heads
        v = dense(k + label, a, at, p + "attn_" + name + ".weight").view(len(a), h, 128)
        v = norm(k + label + "_norm", v, p + "attn_" + name + "_norm.weight", at + 3)
        if match:
            return compare(k + label + "_rope", cpu.rotate(v, start, cfg.theta), at + 4)
        return compare(
            k + label + "_rope", rope(v, torch.arange(start, start + len(a)), cfg.theta), at + 4
        )

    ck = qk("context.k", enc, c, "k", 0)
    cv = dense(k + "context.v", enc, c + 7, p + "attn_v.weight").view(8, 8, 128)
    a = norm(k + "noise_norm", state, p + "attn_norm.weight", b + 1)
    dyn = dense(k + "attn_dyn", a, b + 2, p + "attn_conv_proj.weight")
    a = conv(k + "attn_conv_in", a, dyn, p + "attn_conv_base", 0, b + 18)
    q = qk("q", a, b + 19, "q", 8)
    sk = qk("k", a, b + 24, "k", 8)
    sv = dense(k + "v", a, b + 29, p + "attn_v.weight").view(16, 8, 128)
    keys = torch.cat([ck, sk]).half().float().permute(1, 0, 2)
    values = torch.cat([cv, sv]).half().float().permute(1, 0, 2)
    if local:
        assert torch.equal(keys, native(b + 40)[:, :24].float())
        assert torch.equal(values, native(b + 38).transpose(1, 2)[:, :24].float())
    q = q.view(16, 8, 4, 128).permute(1, 2, 0, 3).reshape(8, 64, 128)
    if local:
        measure(k + "qk.half", q.half().float() @ keys.transpose(1, 2), native(b + 43)[:, :, :24])
    ctx, blk = keys.split([8, 16], dim=1)
    scores = torch.cat([q @ ctx.transpose(1, 2), q @ blk.transpose(1, 2)], -1)
    if match:
        scores = cpu.grouped(q, keys, lanes=4)
    if trace:
        raw = native(b + 43)[:, :, :24].reshape_as(scores)
        measure(k + "qk", scores, raw)
    weights = ((raw if local else scores) / math.sqrt(128)).softmax(-1)
    if match:
        weights = cpu.softmax(raw if local else scores, 128)
    if trace:
        probs = native(b + 44)
        assert not probs[:, :, 24:].count_nonzero()
        measure(k + "softmax", weights, probs[:, :, :24])
    if local:
        weights = probs[:, :, :24].reshape_as(weights)
    if local:
        measure(k + "kqv.half", weights.half().float() @ values, native(b + 45))
    wc, ws = weights.split([8, 16], dim=-1)
    vc, vs = values.split([8, 16], dim=1)
    attended = wc @ vc + ws @ vs
    if match:
        attended = cpu.grouped(F.pad(weights, (0, 8)), F.pad(values.transpose(1, 2), (0, 8)))
    attended = attended.view(8, 4, 16, 128).permute(2, 0, 1, 3).reshape(16, -1)
    a = compare(k + "kqv", attended, b + 47)
    b += j == 4
    a = dense(k + "attn_proj", a, b + 55, p + "attn_output.weight")
    a = conv(k + "attn_conv_out", a, dyn, p + "attn_conv_base", 1, b + 64)
    residual = compare(k + "residual", state + a, b + 65)
    a = norm(k + "ffn_norm", residual, p + "ffn_norm.weight", b + 67)
    dyn = dense(k + "ffn_dyn", a, b + 68, p + "ffn_conv_proj.weight")
    a = conv(k + "ffn_conv_in", a, dyn, p + "ffn_conv_base", 0, b + 91)
    shared = pack(k + "gate_codes", a, b + 92, p + "ffn_gate")
    up = binary(k + "up", shared, b + 93, p + "ffn_up")
    gate = binary(k + "gate", shared, b + 94, p + "ffn_gate")
    silu = compare(k + "silu", cpu.silu(gate) if match else F.silu(gate), b + 95)
    mul = compare(k + "mul", up * silu, b + 96)
    down = binary(
        k + "down", pack(k + "down_codes", mul, b + 97, p + "ffn_down"), b + 98, p + "ffn_down"
    )
    a = conv(k + "ffn_conv_out", down, dyn, p + "ffn_conv_base", 1, b + 107)
    return compare(k + "out", residual + a, b + 108)


def body():
    enc = dense("fusion", features, 0, "fc.weight")
    enc = norm("encoder_norm", enc, "enc.output_norm.weight", 2)
    state = compare("embedding", table(TABLES[0])[tokens].float(), 68)
    for i in range(5):
        state = layer(i, enc, state)
        if trace:
            print(i, report[f"{i}.out"], flush=True)
    return norm("hidden", state, "output_norm.weight", 616)


with open_gguf(OUT / (tag + "-native.gguf")) as reader:
    records = gg._tensor_map(reader, tag)
    cfg, mask = gg._geometry_from_reader(reader)
    assert mask == MASK and int(tag[-1]) == int(
        reader.fields["blk.0.ffn_gate.w1ax.bits"].contents()
    )
    assert (
        cfg.hidden,
        cfg.intermediate,
        cfg.heads,
        cfg.kv_heads,
        cfg.head_dim,
        cfg.layers,
        cfg.slots,
        cfg.selector_top_k,
        cfg.selector_rank,
    ) == (D, D * 3, 32, 8, 128, 5, 16, 16, 256)
    assert cfg.window > 24 and not cfg.selector_softcap_after_correction
    h = body()
    expected_calls = 40 + int(mode == "cpu") if match else 0
    print("CPU BF16 body matrix multiplies", cpu.calls)
    assert cpu.calls == expected_calls
    if not local:
        scores = head.logits(h, cfg, match)
        lattice = head.selector(h, scores, tokens[0], weight, match)
        draft = head.walk(lattice)
        ref = torch.load(OUT / (tag + "-single.pt"), weights_only=True)
        nh, ns, nl = head.baseline(tag)
        nd = head.walk(nl)
        print("draft", draft.tolist())
        for name, value, target in [
            ("native.hidden", h, nh),
            ("native.logits", scores, ns),
            ("native.ids", lattice[1:, :16], nl[1:, :16]),
            ("native.lattice", lattice, nl),
            ("native.drafts", draft, nd),
            ("python.hidden", h, ref["hidden"]),
            ("python.logits", scores, ref["logits"]),
            ("python.drafts", draft, ref["draft"]),
        ]:
            print(name, measure(name, value, target))
        if mode == "cpu":
            aligned = head.align(lattice, nl)
            print("aligned", measure("native.aligned", aligned, nl))
            assert torch.equal(head.walk(aligned), draft)
            assert torch.equal(aligned, nl)
            assert report["python.drafts"]["neq"] == 15
            for name in ("hidden", "logits", "drafts"):
                assert not report["native." + name]["neq"]
        if mode == "python":
            for name in ("hidden", "logits", "drafts"):
                assert not report["python." + name]["neq"]
    Path(mode + ".json").write_text(json.dumps(report, indent=2) + "\n")
