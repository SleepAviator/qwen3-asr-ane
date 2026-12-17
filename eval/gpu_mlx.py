"""GPU baseline: Qwen3-ASR on MLX (mlx-audio), greedy, with the same previous-draft verification as the ANE runtime
(up to 8 tokens per forward: the token just chosen + 7 from the draft; rejected rows are trimmed from the KV cache).

    from eval.gpu_mlx import GpuASR; asr = GpuASR("models/Qwen3-ASR-1.7B-8bit"); asr.transcribe(pcm, draft=prev)["text"]
"""
import time, numpy as np
import mlx.core as mx
from mlx_audio.stt.utils import load

VERIFY = 8


class GpuASR:
    def __init__(self, md, cache_mb=512):
        mx.set_cache_limit(cache_mb * 2**20)
        self.m = load(md); self.eos = set(self.m._eos_token_ids()); self.tok = self.m._tokenizer
        self.transcribe(np.zeros(16000, np.float32)); self.transcribe(np.zeros(16000, np.float32), draft="你好")

    def transcribe(self, audio, context="", language="Chinese", draft="", max_tokens=512):
        m = self.m; t0 = time.perf_counter()
        feats, fmask, n_audio = m._preprocess_audio(mx.array(np.asarray(audio, np.float32)))
        ids = m._build_prompt(n_audio, language or None, context or None)
        emb = m._build_inputs_embeds(ids, m.get_audio_features(feats, fmask)); cache = m.make_cache()
        nxt = int(mx.argmax(m._forward_with_embeds(emb, cache=cache)[:, -1, :], -1).item())
        guess = self.tok.encode(draft, add_special_tokens=False) if draft and language else []
        out, calls = [], 1
        while nxt not in self.eos and len(out) < max_tokens:
            out.append(nxt); k = len(out)
            prop = guess[k:k + VERIFY - 1] if out == guess[:k] else []
            am = np.array(mx.argmax(m(mx.array([[nxt] + prop]), cache=cache)[0], -1)).tolist(); calls += 1
            i = 0; nxt = am[0]
            while i < len(prop) and nxt == prop[i] and nxt not in self.eos: out.append(nxt); i += 1; nxt = am[i]
            if len(prop) - i:
                for c in cache: c.trim(len(prop) - i)
        text = self.tok.decode(out, skip_special_tokens=True).strip()
        if not language and "<asr_text>" in text: text = text.split("<asr_text>", 1)[1].strip()
        return {"text": text, "ms": round((time.perf_counter() - t0) * 1000, 1), "gen_tok": len(out), "calls": calls}
