"""Qwen3-ASR-1.7B audio encoder -> Core ML (FP16) for the ANE: one 8 s window (8 x 100 mel frames -> 104 tokens).

    export/encoder.py <source model dir> <out prefix> [mel.npy]      -> <out>.mlpackage, <out>.json (cosine vs torch fp32)

Inputs mel [1, 128, 800] (log-mel, zero-padded like mlx-audio pads the last chunk) and an additive key mask km [1, 1, 1, 104]
(0 for valid tokens, -30000 for padding) so windows shorter than 8 s give the same result as the original model.
Output emb [1, 104, 2048]. Compile the package for distribution with `xcrun coremlcompiler compile <out>.mlpackage <dir>`.

GELU: the ANE's erf/tanh GELU has ~4% error per op, ~20% over the 24 layers. The default here is the sigmoid form
x * sigmoid(1.5957691 * (x + 0.044715 x^3)) (2.1% over the encoder, same as CPU fp16). env GELU=erf|tanh|sig|sig2 to compare.
LN_S=<s> divides LayerNorm inputs by s (scale invariant) if activations ever overflow fp16; 1 is enough for this model.
"""
import sys, json, math, time, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file
import coremltools as ct

_G = os.environ.get("GELU", "sig")
_gelu0 = F.gelu


def _gelu(x):
    if _G == "tanh": return _gelu0(x, approximate="tanh")
    if _G == "sig": return x * torch.sigmoid(1.5957691216057308 * (x + 0.044715 * x * x * x))
    if _G == "sig2": return x * torch.sigmoid(1.702 * x)
    return _gelu0(x)


F.gelu = _gelu
md, out = sys.argv[1], sys.argv[2]
cfg = json.load(open(f"{md}/config.json"))["thinker_config"]["audio_config"]
D, H, FF, L, C = cfg["d_model"], cfg["encoder_attention_heads"], cfg["encoder_ffn_dim"], cfg["encoder_layers"], cfg["downsample_hidden_size"]
OUT = cfg["output_dim"]; NCH = 8; TOK = 13
W = {}
for f in sorted(os.listdir(md)):
    if f.endswith(".safetensors"):
        W.update({k[len("audio_tower."):]: v.float() for k, v in load_file(f"{md}/{f}").items() if k.startswith("audio_tower.")})
LN_S = float(os.environ.get("LN_S", "1"))


class SLN(nn.LayerNorm):   # LayerNorm is scale invariant: normalise x/LN_S so x^2 stays inside fp16 on the ANE
    def forward(s, x):
        return F.layer_norm(x * (1.0 / LN_S), s.normalized_shape, s.weight, s.bias, s.eps / (LN_S * LN_S))


class Layer(nn.Module):
    def __init__(s):
        super().__init__(); s.ln1 = SLN(D); s.ln2 = SLN(D)
        s.q, s.k, s.v, s.o = (nn.Linear(D, D) for _ in range(4)); s.fc1 = nn.Linear(D, FF); s.fc2 = nn.Linear(FF, D)

    def forward(s, x, km):
        h = s.ln1(x); B, T, _ = h.shape; hd = D // H
        q = (s.q(h) * hd ** -0.5).view(B, T, H, hd).transpose(1, 2); k = s.k(h).view(B, T, H, hd).transpose(1, 2); v = s.v(h).view(B, T, H, hd).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-1, -2) + km, -1) @ v
        x = x + s.o(a.transpose(1, 2).reshape(B, T, D))
        return x + s.fc2(F.gelu(s.fc1(s.ln2(x))))


class Enc(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1 = nn.Conv2d(1, C, 3, 2, 1); s.c2 = nn.Conv2d(C, C, 3, 2, 1); s.c3 = nn.Conv2d(C, C, 3, 2, 1)
        s.conv_out = nn.Linear(C * 16, D, bias=False); s.layers = nn.ModuleList(Layer() for _ in range(L))
        s.ln_post = SLN(D); s.p1 = nn.Linear(D, D); s.p2 = nn.Linear(D, OUT)
        inv = torch.exp(-math.log(10000.0) / (D // 2 - 1) * torch.arange(D // 2).float()); t = torch.arange(TOK).float()[:, None] * inv[None]
        s.register_buffer("pos", torch.cat([torch.sin(t), torch.cos(t)], 1))

    def forward(s, mel, km):                  # mel [1,128,800], km [1,1,1,104]
        x = mel.view(128, NCH, 100).permute(1, 0, 2).unsqueeze(1)   # 8 chunks of 1 s: [8,1,128,100]
        x = F.gelu(s.c3(F.gelu(s.c2(F.gelu(s.c1(x))))))             # [8,C,16,13]
        b, c, f, t = x.shape
        x = s.conv_out(x.permute(0, 3, 1, 2).reshape(b, t, c * f)) + s.pos[None]
        x = x.reshape(1, b * t, D)
        for l in s.layers: x = l(x, km)
        return s.p2(F.gelu(s.p1(s.ln_post(x))))


m = Enc().eval()
sd = {"c1.weight": W["conv2d1.weight"].permute(0, 3, 1, 2), "c1.bias": W["conv2d1.bias"], "c2.weight": W["conv2d2.weight"].permute(0, 3, 1, 2), "c2.bias": W["conv2d2.bias"],
      "c3.weight": W["conv2d3.weight"].permute(0, 3, 1, 2), "c3.bias": W["conv2d3.bias"], "conv_out.weight": W["conv_out.weight"],
      "ln_post.weight": W["ln_post.weight"], "ln_post.bias": W["ln_post.bias"], "p1.weight": W["proj1.weight"], "p1.bias": W["proj1.bias"], "p2.weight": W["proj2.weight"], "p2.bias": W["proj2.bias"]}
for i in range(L):
    p = f"layers.{i}."; mp = {"ln1": "self_attn_layer_norm", "ln2": "final_layer_norm", "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.out_proj", "fc1": "fc1", "fc2": "fc2"}
    for a, b in mp.items():
        for t in ("weight", "bias"): sd[p + a + "." + t] = W[p + b + "." + t]
sd["pos"] = m.pos; m.load_state_dict(sd, strict=True)
mel = torch.from_numpy(np.load(sys.argv[3])).float() if len(sys.argv) > 3 else torch.randn(1, 128, 800) * 0.5
KM = torch.zeros(1, 1, 1, 104)
with torch.no_grad():
    _G, g = "erf", _G; ref = m(mel, KM).numpy(); _G = g          # reference: the original erf GELU in fp32
t0 = time.time()
ml = ct.convert(torch.jit.trace(m, (mel, KM), check_trace=False),
                inputs=[ct.TensorType("mel", shape=(1, 128, 800), dtype=np.float16), ct.TensorType("km", shape=(1, 1, 1, 104), dtype=np.float16)],
                outputs=[ct.TensorType("emb", dtype=np.float16)], compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
ml.save(out + ".mlpackage"); print(json.dumps({"saved": out + ".mlpackage", "gelu": _G, "convert_s": round(time.time() - t0, 1)}), flush=True)
x = {"mel": np.ascontiguousarray(mel.numpy(), dtype=np.float16), "km": np.zeros((1, 1, 1, 104), np.float16)}
res = {}
for name, cu in [(n, c) for n, c in (("ane", ct.ComputeUnit.CPU_AND_NE), ("gpu", ct.ComputeUnit.CPU_AND_GPU), ("cpu", ct.ComputeUnit.CPU_ONLY)) if n in os.environ.get("CUS", "ane")]:
    t0 = time.time(); mm = ct.models.MLModel(out + ".mlpackage", compute_units=cu); load = time.time() - t0
    y = mm.predict(x)["emb"].astype(np.float32)
    for _ in range(5): mm.predict(x)
    ts = []
    for _ in range(30):
        t = time.perf_counter(); mm.predict(x); ts.append((time.perf_counter() - t) * 1000)
    cos = float((y * ref).sum() / np.linalg.norm(y) / np.linalg.norm(ref)); rel = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
    res[name] = {"load_s": round(load, 1), "p50_ms": round(float(np.median(ts)), 2), "cos_vs_fp32_erf": round(cos, 5), "rel_err": round(rel, 4)}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(out + ".json", "w"))
