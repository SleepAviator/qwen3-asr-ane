"""Streaming dictation over the luoke-bench voice sets, the way a dictation app sends audio: 1 s more audio per request,
a draft after each second (waited for), then the final on the whole audio; every request passes the previous text as the
draft. Scored with the bench's own score_text.

    eval/stream_eval.py ane|gpu <out.jsonl> [--model DIR] [--parts aishell,cv,ascend,long] [--limit N] [--nodraft] [--noreuse]

ane: asr_ane.AneASR on --model (default models/Qwen3-ASR-1.7B-CoreAI-ANE), decoders from env ANE_DECS (default cai_q4m).
gpu: eval/gpu_mlx.GpuASR on --model (default models/Qwen3-ASR-1.7B-8bit).
long: 20-30 s dictations made by joining AISHELL items of one speaker with 0.3 s of silence.
Summarize with eval/e2e_sum.py.
"""
import os, sys, json, time, argparse, subprocess, resource, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from paths import BENCH_VOICE, WORK
sys.path.insert(0, str(BENCH_VOICE))
import common, run_voice as RV

ap = argparse.ArgumentParser(); ap.add_argument("backend", choices=("ane", "gpu")); ap.add_argument("out"); ap.add_argument("--model")
ap.add_argument("--parts", default="aishell,cv,ascend"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--nodraft", action="store_true"); ap.add_argument("--noreuse", action="store_true"); a = ap.parse_args()


def wired_mb():
    o = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return round(next(int(l.split()[-1].rstrip(".")) for l in o.splitlines() if "wired down" in l) * 16384 / 2**20)


MEM = {"wired_before_mb": wired_mb()}
if a.backend == "ane":
    from asr_ane import AneASR
    asr = AneASR(a.model or f"{ROOT}/models/Qwen3-ASR-1.7B-CoreAI-ANE", decs=tuple(os.environ.get("ANE_DECS", "cai_q4m").split(","))); asr.reuse = not a.noreuse
else:
    from eval.gpu_mlx import GpuASR
    asr = GpuASR(a.model or f"{ROOT}/models/Qwen3-ASR-1.7B-8bit")
MEM["wired_after_load_mb"] = wired_mb()
CACHE = WORK / "bench_pcm"; os.makedirs(CACHE, exist_ok=True); fo = open(a.out, "w")


def pcm_of(part, rid):
    p = f"{CACHE}/{part}_{rid}.npy"
    if not os.path.exists(p): np.save(p, np.frombuffer(common.to_pcm(common.audio_path(part, rid)), "<i2"))
    return np.load(p).astype(np.float32) / 32768.0


def long_rows():
    by = {}
    for r in common.read_set("aishell"): by.setdefault(r["note"], []).append(r)
    out = []
    for spk, rs in by.items():
        pcm, ref, ids = [], "", []
        for r in rs:
            pcm += [pcm_of("aishell", r["id"]), np.zeros(4800, np.float32)]; ref += r["ref"]; ids.append(r["id"])
            if sum(len(x) for x in pcm) >= 20 * 16000: break
        out.append({"id": "+".join(ids), "ref": ref, "pcm": np.concatenate(pcm)})
    return out


T_START = time.time(); N_ITEMS = 0
for part in a.parts.split(","):
    rows = (long_rows() if part == "long" else common.read_set(part))[: a.limit or None]
    for r in rows:
        pcm = r["pcm"] if "pcm" in r else pcm_of(part, r["id"]); n = len(pcm); prev = ""; drafts = []; N_ITEMS += 1
        for end in list(range(16000, n, 16000)) + [n]:
            res = asr.transcribe(pcm[:end], draft="" if a.nodraft else prev); prev = res["text"]
            if end < n: drafts.append(res["ms"])
        sc = RV.score_text(r["ref"], res["text"])
        fo.write(json.dumps({"part": part, "id": r["id"], "secs": round(n / 16000, 2), "ref": r["ref"], "hyp": res["text"], **sc,
                             "final_ms": res["ms"], "draft_ms": drafts, **{k: v for k, v in res.items() if k not in ("text", "ms")}}, ensure_ascii=False) + "\n"); fo.flush()
fo.close()
MEM.update(wired_end_mb=wired_mb(), maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
print(json.dumps({"label": a.backend + "_" + a.parts, "start": T_START, "end": time.time(), "n": N_ITEMS, **MEM}), flush=True)
