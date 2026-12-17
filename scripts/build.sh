#!/bin/bash
# Rebuild the released model from mlx-community/Qwen3-ASR-1.7B-8bit: encoder export, calibration audio, GPTQ Hessians,
# 4-bit LUT weights, decoder export, release layout. Heavy steps run under scripts/memguard.sh.
#   scripts/build.sh [out dir]          (default models/Qwen3-ASR-1.7B-CoreAI-ANE-rebuild)
#   env ASR_SRC (source checkpoint), ASR_WORK (scratch, default ./work)
set -euo pipefail
cd "$(dirname "$0")/.."
P=.venv/bin/python; G=scripts/memguard.sh
SRC=${ASR_SRC:-models/Qwen3-ASR-1.7B-8bit}; W=${ASR_WORK:-work}; OUT=${1:-models/Qwen3-ASR-1.7B-CoreAI-ANE-rebuild}
mkdir -p "$W" "$OUT" logs

echo "== 1. audio encoder -> Core ML (fp16, sigmoid GELU, 8 s window with key mask)"
[ -d "$W/e17m.mlpackage" ] || $G logs/encoder $P export/encoder.py "$SRC" "$W/e17m"
rm -rf "$OUT/e17m.mlmodelc"; xcrun coremlcompiler compile "$W/e17m.mlpackage" "$OUT" > /dev/null

echo "== 2. calibration audio (macOS zh_CN voices): 128 sentences + 48 held out"
[ -f "$W/calib/calib.jsonl" ] || $P quant/calib_tts.py "$W/calib" 128 0
[ -f "$W/calib_ho/calib.jsonl" ] || $P quant/calib_tts.py "$W/calib_ho" 48 128

echo "== 3. GPTQ Hessians (teacher-forced fp32 forward)"
[ -f "$W/calib_h.pt" ] || $G logs/calib_h $P quant/calib_h.py "$SRC" "$W/e17m.mlpackage" "$W/calib" "$W/calib_h.pt"
[ -f "$W/calib_ho_x0.pt" ] || X0ONLY=1 $P quant/calib_h.py "$SRC" "$W/e17m.mlpackage" "$W/calib_ho" "$W/calib_ho.pt"

echo "== 4. 4-bit LUT weights: one 16-entry LUT per 8 output rows, GPTQ"
[ -f "$W/q4_g8gptq.safetensors" ] || FMT="LUT4 per-group-8 (anemll)" $G logs/quant4 $P quant/quant4.py "$SRC" "$W/q4_g8gptq" "$W/calib_h.pt"
$P quant/q4sim.py "$SRC" "$W/calib_ho_x0.pt" "$W/calib_ho" g8gptq="$W/q4_g8gptq.safetensors" "g8gptq_dn8=$W/q4_g8gptq.safetensors:L\d+\.dn" | tee logs/q4sim.txt

echo "== 5. text decoder -> Core AI: 4 chunks x 7 layers + head, p64 entry, KV 512, down_proj int8"
for c in 0 1 2 3 head; do
  ONLY=$c CAP=512 NCHUNK=4 TS=64 HEAD_TS=1,64 DS=128 QUANT=lut4 QG=8 QX="$W/q4_g8gptq.safetensors" KEEP8='L[0-9]+\.dn' \
    $G logs/decoder_$c $P export/decoder.py "$SRC" "$OUT/cai_q4m"
done
mv "$OUT/cai_q4m/embed.f16" "$OUT/embed.f16"

echo "== 6. tokenizer and configs, first compile for the ANE"
for f in config.json generation_config.json preprocessor_config.json tokenizer_config.json vocab.json merges.txt chat_template.json; do
  [ -f "$SRC/$f" ] && cp "$SRC/$f" "$OUT/"
done
$P fix_cache.py "$OUT/cai_q4m"
echo "built $OUT"
