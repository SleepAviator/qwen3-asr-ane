"""Where things live. Every path can be overridden with an environment variable.

ASR_SRC         source checkpoint for export / quantization: mlx-community/Qwen3-ASR-1.7B-8bit (the text decoder is
                read as MLX 8-bit and dequantized; the audio encoder is stored unquantized in the same files)
FORGE_DIR       ANEMLL Forge checkout (Swift bridge to Core AI + LUT/GPTQ helpers), see scripts/setup.sh
ASR_WORK        scratch space for calibration audio, Hessians, quantized weights, logs
LUOKE_BENCH     luoke-bench checkout (voice sets + scorer) for eval/, https://github.com/luokelabs/luoke-bench
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _p(env, default):
    return Path(os.path.expanduser(os.environ.get(env, str(default))))


SRC_MODEL = _p("ASR_SRC", ROOT / "models/Qwen3-ASR-1.7B-8bit")
FORGE = _p("FORGE_DIR", ROOT / "third_party/anemll-forge")
BRIDGE = FORGE / "coreai/swift_bridge"
FORGE_SCRIPTS = FORGE / "scripts"
WORK = _p("ASR_WORK", ROOT / "work")
BENCH = _p("LUOKE_BENCH", ROOT / "third_party/luoke-bench")
BENCH_VOICE = BENCH / "ime/voice"


def coreai_cache_dirs():
    """Core AI's compiled-program cache, one folder per macOS build (e.g. 26A434/python)."""
    base = Path.home() / "Library/Caches/coreai-cache"
    return sorted(p for p in base.glob("*/*") if p.is_dir()) if base.exists() else []
