"""Calibration audio outside any benchmark: Chinese sentences from the alpaca-zh outputs (shibing624/alpaca-zh), spoken by
the macOS zh_CN voices with `say`.

    quant/calib_tts.py <out dir> [N=128] [offset=0]   -> <out>/<i>.wav (16 kHz PCM16) + <out>/calib.jsonl {"id", "text", "voice"}

The released build used N=128, offset 0 (GPTQ Hessians) and a held-out set of 48 sentences at offset 128 (quant/q4sim.py).
Sentence order is fixed by the seed; the voice names are looked up from `say -v ?` so the script works in any system language.
"""
import sys, os, re, json, random, subprocess
from huggingface_hub import hf_hub_download

out, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 128; OFF = int(sys.argv[3]) if len(sys.argv) > 3 else 0
os.makedirs(out, exist_ok=True)
src = hf_hub_download("shibing624/alpaca-zh", "alpaca_gpt4_data_zh.json", repo_type="dataset")
sents = []
for r in json.load(open(src)):
    for s in re.split(r"(?<=[。！？])", r["output"].replace("\n", "")):
        s = s.strip().lstrip("-•·:： ")
        if 10 <= len(s) <= 45 and not re.search(r"[0-9#*`|<>_=\\/]", s) and re.search(r"[一-鿿]", s): sents.append(s)
rng = random.Random(20261206); rng.shuffle(sents)
listing = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
installed = {}
for line in listing.splitlines():
    m = re.match(r"^(.+?)\s+zh_CN\s", line)
    if m: installed.setdefault(m.group(1).split(" (")[0], m.group(1).strip())
voices = [installed[v] for v in ("Tingting", "Eddy", "Flo", "Reed", "Sandy", "Shelley", "Rocko", "Grandpa") if v in installed]
if not voices: sys.exit("no zh_CN voices: add them in System Settings > Accessibility > Spoken Content > System voice > Manage Voices")
with open(f"{out}/calib.jsonl", "w") as f:
    for i, s in enumerate(sents[OFF:OFF + N]):
        v = voices[i % len(voices)]
        subprocess.run(["say", "-v", v, "-o", f"{out}/{i}.wav", "--data-format=LEI16@16000", s], check=True)
        f.write(json.dumps({"id": i, "text": s, "voice": v}, ensure_ascii=False) + "\n")
print(json.dumps({"n": min(N, len(sents) - OFF), "pool": len(sents), "voices": len(voices)}))
