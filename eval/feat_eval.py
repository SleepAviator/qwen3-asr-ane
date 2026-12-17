"""luoke-bench voice "features" part (hot words, context, silence, short words), judged by the bench itself:
run_voice.run_speech / summarize_speech with run_voice.dictate replaced by local dictation (2 s blocks like the bench, a draft
after each block with the previous text as the draft, the final on the whole audio, the context on every request).

    eval/feat_eval.py ane|gpu <out prefix> [model dir]      -> <out>.summary.json, <out>.items.jsonl
"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from paths import BENCH_VOICE
sys.path.insert(0, str(BENCH_VOICE))
import common, run_voice as RV

backend, out = sys.argv[1], sys.argv[2]
if backend == "ane":
    from asr_ane import AneASR
    asr = AneASR(sys.argv[3] if len(sys.argv) > 3 else f"{ROOT}/models/Qwen3-ASR-1.7B-CoreAI-ANE", decs=tuple(os.environ.get("ANE_DECS", "cai_q4m").split(",")))
else:
    from eval.gpu_mlx import GpuASR
    asr = GpuASR(sys.argv[3] if len(sys.argv) > 3 else f"{ROOT}/models/Qwen3-ASR-1.7B-8bit")
CAPS = []


def dictate(hub, pcm, context="", language=None):
    a = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float32) / 32768.0; n = len(a); chunk = RV.SR * 2
    ends = list(range(chunk, n, chunk)) + [n] if n else [0]; prev, drafts = "", []
    for e in ends:
        r = asr.transcribe(a[:max(e, 1)], context=context, draft=prev) if e else {"text": "", "ms": 0.0}; prev = r["text"]
        if e < n: drafts.append(r["ms"])
    CAPS.append(r.get("cap"))
    return {"text": r["text"], "final_ms": r["ms"], "draft_ms": drafts, "model": backend, "resent": 0}


RV.dictate = dictate
items = RV.load_items(["features"], 0); hot = RV.hotword_list()
res = RV.run_speech(None, items, hot, "Chinese", progress=False)
summ = RV.summarize_speech([r[:5] for r in res])
json.dump(summ, open(out + ".summary.json", "w"), ensure_ascii=False, indent=1)
with open(out + ".items.jsonl", "w") as f:
    for (part, row, variant, j, t, d), cap in zip(res, CAPS):
        f.write(json.dumps({"id": row["id"], "cat": row["cat"], "variant": variant, "ref": row.get("ref"), "text": d["text"], "cap": cap, **j, **t}, ensure_ascii=False) + "\n")
print(json.dumps(summ, ensure_ascii=False))
