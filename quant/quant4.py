"""4-bit LUT weights for the Qwen3-ASR-1.7B text decoder: RTN, or GPTQ with Hessians from quant/calib_h.py.

    quant/quant4.py <source model dir> <out prefix> [hessians.pt]     env FMT (default "LUT4 per-group-8 (anemll)"), ONLYHEAD=1

Writes <out>.safetensors with <name>.lut (16 values, or (G, 16) per-group LUTs) fp16, <name>.idx uint8 (Cout, Cin) and
<name>.s fp16 (Cout), and <out>.report.json (SNR per matrix, Hessian-weighted SNR with GPTQ). Names L<i>.<q|k|v|o|g|u|dn>
and head.<p> (the tied embedding split in 4 row parts like export/decoder.py). The formats, the rounders and GPTQ come from
ANEMLL Forge (scripts/qwen3_lut_common.py). The released build: per-group-8 (one 16-entry LUT per 8 output rows) + GPTQ.
"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import FORGE_SCRIPTS
sys.path.insert(0, str(FORGE_SCRIPTS))
from qwen3_lut_common import FORMATS, make_rounder, encode, gptq
from safetensors.torch import load_file, save_file

torch.set_grad_enabled(False); torch.set_num_threads(8)
md, out = sys.argv[1], sys.argv[2]; H = torch.load(sys.argv[3]) if len(sys.argv) > 3 else {}
SPEC = FORMATS[os.environ.get("FMT", "LUT4 per-group-8 (anemll)")][1]
SD = {}
for f in sorted(os.listdir(md)):
    if f.endswith(".safetensors"): SD.update({k: v for k, v in load_file(f"{md}/{f}").items() if not k.startswith("audio_tower")})


def deq(p):
    w = SD[p + ".weight"].numpy().view(np.uint8).astype(np.float32); s = SD[p + ".scales"].float().numpy(); b = SD[p + ".biases"].float().numpy()
    o, i = w.shape; g = i // s.shape[1]
    return torch.from_numpy((w.reshape(o, -1, g) * s[..., None] + b[..., None]).reshape(o, i)).half().float()


NL = json.load(open(f"{md}/config.json"))["thinker_config"]["text_config"]["num_hidden_layers"]
mats = [] if os.environ.get("ONLYHEAD") else [(f"L{i}.{n}", f"model.layers.{i}.{m}") for i in range(NL) for n, m in
        (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"), ("o", "self_attn.o_proj"), ("g", "mlp.gate_proj"), ("u", "mlp.up_proj"), ("dn", "mlp.down_proj"))]
res, t0, rep = {}, time.time(), []


def deq4(lut, idx, s):
    if lut.dim() == 2: G = lut.shape[0]; return torch.gather(lut.float(), 1, idx.long().reshape(G, -1)).reshape(idx.shape) * s.float()[:, None]
    return lut.float()[idx.long()] * s.float()[:, None]


def do(name, w):
    rnd = make_rounder(w, SPEC); h = H.get(name)
    q = gptq(w, h, rnd) if h is not None else rnd(w)
    if rnd.codebook.dim() == 2 and rnd.codebook.shape[0] > 1:   # per-group scalar LUTs (G, 16), groups of consecutive output rows
        c = rnd.codebook; G = c.shape[0]; qq = q.reshape(G, -1)
        idx = torch.cat([(qq[r:r + 64, :, None] - c[r:r + 64, None]).abs().argmin(-1) for r in range(0, G, 64)]).reshape(q.shape).to(torch.uint8)
        lut, s = c.half(), torch.ones(q.shape[0]).half()
    else:
        lut, idx, s = encode(rnd, q); lut = lut.reshape(-1)
    res.update({name + ".lut": lut, name + ".idx": idx, name + ".s": s})
    wq = deq4(lut, idx, s)
    e = ((wq - w) ** 2).sum() / (w ** 2).sum(); eh = None
    if h is not None: d = wq - w; eh = float(((d @ h) * d).sum() / ((w @ h) * w).sum())
    rep.append({"m": name, "snr_db": round(float(-10 * torch.log10(e)), 2), **({"hsnr_db": round(-10 * np.log10(eh), 2)} if eh else {})})


for name, p in mats:
    do(name, deq(p))
    if name.endswith(".dn"): print(json.dumps({**rep[-1], "secs": round(time.time() - t0)}), flush=True)
for j, w in enumerate(deq("model.embed_tokens").chunk(4, 0)): do(f"head.{j}", w.contiguous())
save_file({k: v.contiguous() for k, v in res.items()}, out + ".safetensors")
json.dump(rep, open(out + ".report.json", "w")); print(json.dumps({"done": out, "secs": round(time.time() - t0), "snr_mean": round(float(np.mean([r["snr_db"] for r in rep])), 2)}), flush=True)
