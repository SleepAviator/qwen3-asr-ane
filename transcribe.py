"""Transcribe audio files with Qwen3-ASR-1.7B on the ANE.

    transcribe.py <model dir> <audio>... [--language Chinese|English|...|auto] [--context "hot words, names"] [--stream]

Any format macOS can read (wav, m4a, mp3, ...) is converted to 16 kHz mono with afconvert. --stream replays the file
the way a dictation app sends it (1 s more audio per request, the previous text as the draft) and prints each partial.
"""
import os, sys, argparse, subprocess, tempfile, wave, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_audio(path):
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "a.wav")
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", path, out], check=True, capture_output=True)
        with wave.open(out) as w: return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("audio", nargs="+")
    ap.add_argument("--language", default="Chinese", help="language name the model knows, or 'auto' to let it decide")
    ap.add_argument("--context", default="", help="text that helps recognition (hot words, names, topic)")
    ap.add_argument("--decoder", default="cai_q4m"); ap.add_argument("--stream", action="store_true")
    a = ap.parse_args()
    from asr_ane import AneASR
    asr = AneASR(a.model, decs=(a.decoder,)); lang = "" if a.language == "auto" else a.language
    for path in a.audio:
        pcm = load_audio(path); asr.prev, asr.enc_cache = None, {}
        if a.stream:
            prev = ""
            for end in list(range(16000, len(pcm), 16000)) + [len(pcm)]:
                r = asr.transcribe(pcm[:end], a.context, lang, draft=prev); prev = r["text"]
                print(f"  {end / 16000:5.1f} s  {r['ms']:6.0f} ms  {r['text']}", flush=True)
        else:
            r = asr.transcribe(pcm, a.context, lang)
        print(f"{os.path.basename(path)}\t{len(pcm) / 16000:.1f} s\t{r['ms']:.0f} ms\t{r['text']}", flush=True)


if __name__ == "__main__":
    main()
