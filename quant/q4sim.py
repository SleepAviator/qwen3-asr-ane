"""CPU fp32 simulation of decoder weight-quantization variants on held-out prompts (teacher forced): top-1 agreement with the
unquantized decoder on the text positions, top-1 agreement with the reference text, and the reference text NLL.

    quant/q4sim.py <source model dir> <x0.pt> <calib dir> VARIANT...     VARIANT = name=<quant4 .safetensors>[:keep]

<x0.pt> is the _x0.pt that quant/calib_h.py saves for the held-out set (X0ONLY=1). keep = comma list of matrix-name
regexes kept at per-channel int8 RTN, e.g. g8_dn8=work/q4_g8gptq.safetensors:L\\d+\\.dn (the released mix).
"""
import sys, os, re, json, numpy as np, torch, torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer
torch.set_grad_enabled(False); torch.set_num_threads(10)
md, x0p, cdir = sys.argv[1:4]; variants = sys.argv[4:]
cfg = json.load(open(f"{md}/config.json"))["thinker_config"]["text_config"]
D, NH, NKV, HD, NL, EPS = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_hidden_layers"], cfg["rms_norm_eps"]
SD = {}
for f in sorted(os.listdir(md)):
    if f.endswith(".safetensors"): SD.update({k: v for k, v in load_file(f"{md}/{f}").items() if not k.startswith("audio_tower")})
def deq(p):
    w = SD[p + ".weight"].numpy().view(np.uint8).astype(np.float32); s = SD[p + ".scales"].float().numpy(); b = SD[p + ".biases"].float().numpy()
    o, i = w.shape; g = i // s.shape[1]
    return torch.from_numpy((w.reshape(o, -1, g) * s[..., None] + b[..., None]).reshape(o, i)).half().float()
MAT = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj", "g": "mlp.gate_proj", "u": "mlp.up_proj", "dn": "mlp.down_proj"}
tok = AutoTokenizer.from_pretrained(md)
X0 = torch.load(x0p); rows = [json.loads(l) for l in open(f"{cdir}/calib.jsonl")]
tgt = [torch.tensor(tok.encode(r["text"], add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]) for r in rows]
def rms(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w
inv = 1e6 ** (-torch.arange(0, HD, 2).float() / HD)
def i8(w): s = (w.abs().amax(1, keepdim=True) / 127).half().float().clamp_min(2 ** -24); return (w / s).round().clamp(-127, 127) * s
def weights(qx, keep):
    Q = load_file(qx) if qx else None; pats = [re.compile(p + "$") for p in keep]
    def get(name, w):
        if Q is None: return w
        if any(p.match(name) for p in pats): return i8(w)
        lut, idx, s = Q[name + ".lut"].float(), Q[name + ".idx"].long(), Q[name + ".s"].float()
        if lut.dim() == 2: return torch.gather(lut, 1, idx.reshape(lut.shape[0], -1)).reshape(idx.shape) * s[:, None]
        return lut[idx] * s[:, None]
    return get
def forward(get):
    X = [x.clone() for x in X0]
    for i in range(NL):
        p = f"model.layers.{i}."; W = {a: get(f"L{i}.{a}", deq(p + m)) for a, m in MAT.items()}; g = lambda k: SD[p + k].float()
        for j, x in enumerate(X):
            T = len(x); h = rms(x, g("input_layernorm.weight"))
            q = rms((h @ W["q"].T).reshape(T, NH, HD), g("self_attn.q_norm.weight")); k = rms((h @ W["k"].T).reshape(T, NKV, HD), g("self_attn.k_norm.weight")); v = (h @ W["v"].T).reshape(T, NKV, HD)
            ang = torch.outer(torch.arange(T).float(), inv); c, s = torch.cat([ang, ang], -1).cos()[:, None], torch.cat([ang, ang], -1).sin()[:, None]
            rope = lambda t: t * c + torch.cat([-t[..., HD // 2:], t[..., :HD // 2]], -1) * s
            o = F.scaled_dot_product_attention(rope(q).transpose(0, 1), rope(k).transpose(0, 1).repeat_interleave(NH // NKV, 0), v.transpose(0, 1).repeat_interleave(NH // NKV, 0), is_causal=True)
            x = x + o.transpose(0, 1).reshape(T, NH * HD) @ W["o"].T; h = rms(x, g("post_attention_layernorm.weight"))
            X[j] = x + (F.silu(h @ W["g"].T) * (h @ W["u"].T)) @ W["dn"].T
    head = torch.cat([get(f"head.{j}", w.contiguous()) for j, w in enumerate(deq("model.embed_tokens").chunk(4, 0))])
    out = []
    for x, t in zip(X, tgt):
        n = len(t); lg = rms(x[-n - 1:-1], SD["model.norm.weight"].float()) @ head.T
        out.append((lg.argmax(-1), F.cross_entropy(lg, t, reduction="sum").item(), n))
    return out
ref = forward(weights(None, []))
def report(name, res):
    agree = sum(int((a[0] == b[0]).sum()) for a, b in zip(res, ref)); n = sum(r[2] for r in res)
    ok = sum(int((r[0] == t).sum()) for r, t in zip(res, tgt))
    print(json.dumps({"v": name, "top1_vs_fp": round(agree / n, 4), "top1_vs_text": round(ok / n, 4), "nll": round(sum(r[1] for r in res) / n, 4), "seq_exact": sum(int((a[0] == b[0]).all()) for a, b in zip(res, ref))}), flush=True)
report("fp", ref)
for v in variants:
    name, spec = v.split("=", 1); qx, _, keep = spec.partition(":")
    report(name, forward(weights(qx, [k for k in keep.split(",") if k])))
