# Quantization

Source: [mlx-community/Qwen3-ASR-1.7B-8bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit) (MLX affine 8-bit,
group 64; the audio encoder is stored unquantized). Every script reads it and dequantizes to fp32 / fp16.
`scripts/build.sh` runs the chain below; the file names are the ones it writes under `work/`.

## Encoder: fp16

`export/encoder.py` → `e17m.mlpackage` → `xcrun coremlcompiler compile` → `e17m.mlmodelc` (606 MB). An 8-bit LUT encoder
lost 1.1 points on Common Voice, and k-means palettization did not finish in 3.5 hours, so the encoder stays fp16.

## Decoder: 4-bit LUT, `down_proj` INT8

1. **Calibration audio** (`quant/calib_tts.py`): Chinese sentences from the alpaca-zh outputs, 10–45 characters, spoken
   by the eight macOS zh_CN voices (`say`), 16 kHz. 128 for calibration, 48 more (offset 128) held out. None of them come
   from the test sets.
2. **Hessians** (`quant/calib_h.py`): teacher-forced fp32 forward of the real ASR prompt (the encoder output of the
   calibration audio on the ANE, the reference text, `<|im_end|>`); H = XᵀX / n for the input of every linear layer
   (q, k, v share one, so do gate and up) and of the LM head.
3. **GPTQ** (`quant/quant4.py`, `FMT="LUT4 per-group-8 (anemll)"`): one 16-entry LUT per 8 consecutive output rows, GPTQ
   column by column with the Hessian, using ANEMLL Forge's rounders (`scripts/qwen3_lut_common.py`). Output: LUTs, 4-bit
   indices and per-channel scales for every matrix, plus SNR reports.
4. **Simulation** (`quant/q4sim.py`): the whole decoder in fp32 on the CPU with the quantized weights, teacher-forced on
   the held-out sentences: top-1 agreement with the unquantized model, agreement with the text, NLL. Much cheaper than an
   export plus a benchmark run; use it to screen variants, then confirm on real recordings (the mixed-calibration row below shows why).
5. **Export** (`export/decoder.py`, `QUANT=lut4 QG=8 KEEP8='L[0-9]+\.dn'`): the 4-bit matrices become fp16 weights with at
   most 16 values per 8-row group, palettized in `UNIQUE` mode (exact); the `down_proj` matrices are left out of
   palettization and get per-channel INT8 afterwards. The LM head is 4-bit.

## What was tried

| Variant | Where it failed or won |
|---|---|
| 4-bit LUT without calibration (round to nearest) | 0.2% top-1 agreement on held-out sentences: unusable |
| 4-bit per-8-row LUT, GPTQ (all matrices) | 94.52% on 300 items; −3 points on code-switched ASCEND, p90 239 ms (more draft rejections) |
| **+ `down_proj` per-channel INT8** | **95.35%, p90 131 ms: released** |
| + mixed zh / en / code-switch calibration (256 sentences) | better in simulation (74.8% → 97.3% agreement on synthetic code-switch), worse on real recordings (95.07%) |
| 8-bit LUT encoder | −1.1 points on CV |

`down_proj` is the matrix that receives Qwen3's massive activations (the product of gate and up); keeping only it at INT8
recovered both the code-switch accuracy and the tail latency for +53 MB per chunk.

## Sizes

| Part | Size |
|---|---:|
| `e17m.mlmodelc` (fp16) | 606 MB |
| `cai_q4m/chunk0..3.aimodel` | 4 × 221 MB |
| `cai_q4m/head.aimodel` | 156 MB |
| `embed.f16` (memory-mapped) | 594 MB |
