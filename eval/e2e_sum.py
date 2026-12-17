"""Summarize eval/stream_eval.py outputs: character accuracy per part (bench rules: total errors / total characters),
final and draft latency p50 / p90; with two files, how many hypotheses are identical and the first differences.

    eval/e2e_sum.py <run.jsonl>...
"""
import sys, json, numpy as np
runs = {f.split("/")[-1].split(".")[0]: [json.loads(l) for l in open(f)] for f in sys.argv[1:]}
def pct(v, q): return round(float(np.percentile(v, q))) if v else None
for name, R in runs.items():
    for part in ("aishell", "cv", "ascend", "all"):
        S = [r for r in R if part in ("all", r["part"])]
        if not S: continue
        e, n = sum(r["errors"] for r in S), sum(r["n"] for r in S)
        fin = [r["final_ms"] for r in S]; dr = [d for r in S for d in r["draft_ms"]]
        print(json.dumps({"run": name, "part": part, "items": len(S), "char_acc": round(100 - 100 * e / n, 2), "final_p50": pct(fin, 50), "final_p90": pct(fin, 90),
                          "draft_p50": pct(dr, 50), "draft_p90": pct(dr, 90), "secs_mean": round(float(np.mean([r["secs"] for r in S])), 1)}))
if len(runs) == 2:
    (a, A), (b, Bs) = runs.items(); m = {(r["part"], r["id"]): r for r in Bs}
    same = [(r, m[(r["part"], r["id"])]) for r in A if (r["part"], r["id"]) in m]
    diff = [(x, y) for x, y in same if x["hyp"] != y["hyp"]]
    print(json.dumps({"compared": len(same), "same_text": len(same) - len(diff)}))
    for x, y in diff[:12]:
        print(json.dumps({"id": x["part"] + "/" + x["id"], "ref": x["ref"], a: x["hyp"], b: y["hyp"], f"err_{a}": x["errors"], f"err_{b}": y["errors"]}, ensure_ascii=False))
