<div align="center">
  <h1>ComfyUI-LongCat-AudioDIT-TTS</h1>

  <p>
    ComfyUI custom nodes for
    <b><em>LongCat AudioDiT + AudioDiT2 NAR · TTS, voice cloning and dialogue</em></b>
  </p>
  <p>
    <a href="https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI"><img src="https://img.shields.io/badge/Hugging%20Face-AudioDiT2%20NAR%20%7C%20BF16%20%2B%20INT8-ffcc4d" alt="AudioDiT2 NAR models on Hugging Face"></a>
    <a href="https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-bf16"><img src="https://img.shields.io/badge/AudioDiT%20v1-BF16-orange" alt="AudioDiT v1 BF16"></a>
    <a href="https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-fp8"><img src="https://img.shields.io/badge/AudioDiT%20v1-FP8-purple" alt="AudioDiT v1 FP8"></a>
    <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
    <img src="https://img.shields.io/badge/version-0.2.3-blue" alt="Version">
  </p>
</div>


[简体中文](README_zh.md) · [AudioDiT2 models on Hugging Face](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/tree/main) · [AudioDiT2 example workflow](example_workflows/LongCat-AudioDiT2_NAR.json) · [Original AudioDiT workflow](example_workflows/LongCat-AudioDIT-TTS_example_workflow.json)

Generate English or Chinese speech as mono **24 kHz ComfyUI AUDIO**. Use [AudioDiT2 NAR 3.5B](https://github.com/meituan-longcat/LongCat-AudioDiT2) or the three original [AudioDiT](https://github.com/meituan-longcat/LongCat-AudioDiT) nodes. Existing workflows keep their node IDs.

**New in v0.2.3** · The Registry package includes all six nodes, tokenizer, configurations and example workflows. Tests and developer tools stay in the GitHub source. AudioDiT2 now validates INT8 layers directly against the model. Existing checkpoints and workflows work without changes.

**Terminal progress (v0.2.2)** · A persistent `tqdm` line shows sampling progress, elapsed seconds, estimated time remaining and speed. The final time includes decoding and excludes model loading. Dialogue uses one bar for the whole script. ComfyUI's progress display and cancellation still work.

DMDR counts 2 updates per turn and NFT counts 15. Original AudioDiT uses the `steps` setting for time points, so the default 16 points give 15 Euler updates. Changing the progress display leaves the sampling schedules unchanged.

**CUDA graphs (v0.2.1)** · Turn on `cuda_graphs` in **LongCat AudioDiT2 Load Model** to speed up NFT and repeated DMDR generations on NVIDIA GPUs. The switch defaults to off, keeping ComfyUI's normal memory management and AIMDO where available. [See the RTX 5090 benchmarks](#benchmarks).

## AudioDiT2 nodes

| Node | What it does |
|---|---|
| **LongCat AudioDiT2 Load Model** | Loads one [NFT or DMDR checkpoint](#models-and-disk-space) in BF16 or INT8 ConvRot. The same loader can feed both synthesis nodes. |
| **LongCat AudioDiT2 TTS & Voice Clone** | Generates speech from text. Add `prompt_audio` and its transcript in `prompt_text` to match a voice. |
| **LongCat AudioDiT2 Multi-Speaker TTS** | Renders tagged dialogue for 2–10 speakers with a reference clip and transcript per speaker. |

Version 0.2.0 also fixed v1 model selection in saved workflows, FP8 scale handling, reference normalization and model offloading. New v1 nodes default to BF16. Your existing model selections stay intact.

## Install

Find **LongCat-AudioDiT** in ComfyUI Manager or run this command from `ComfyUI/custom_nodes`. Restart ComfyUI after installation.

```sh
git clone https://github.com/Saganaki22/ComfyUI-LongCat-AudioDIT-TTS.git
```

**Already using v1?** Update the same node pack and restart ComfyUI. Keep your existing v1 model folders.

**No extra pip install is needed on a current ComfyUI installation.** The node pack uses ComfyUI's Python, PyTorch, Transformers, tokenizer and audio packages. It has no install hook, version pins or automatic package changes. Native INT8 needs ComfyUI and Comfy Kitchen with `int8_tensorwise` and ConvRot support. Select BF16 if that feature is unavailable.

## Generate with AudioDiT2

1. Open the [NAR workflow](example_workflows/LongCat-AudioDiT2_NAR.json), or connect **LongCat AudioDiT2 Load Model** to **LongCat AudioDiT2 TTS & Voice Clone** and then **Preview Audio**.
2. Start with **NFT BF16** for voice matching or **DMDR** for fast previews. The checkpoint determines the sampler. NFT uses upstream APG guidance 4.0 on a 16-point time grid. DMDR uses its trained two-pass schedule.
3. Enable `download_if_missing` to fetch the selected checkpoint on first use. Leave it off for strictly local loading.
4. Enter text and queue. Leave the reference inputs empty for text-only generation. For cloning, start with one clear 3–8 second phrase and enter its exact transcript. If the model repeats part of the recording, shorten the clip at a natural pause and trim the transcript to match. Use a voice you have permission to clone.
5. Set `duration_seconds` to 0 to estimate speaking time or choose a target duration for the new speech. The reference and speech share 60 seconds. Split long scripts into shorter turns. Seed 0 generates a new random seed on each run.

For dialogue, connect the same loader to **LongCat AudioDiT2 Multi-Speaker TTS**. Choose 2–10 speakers, connect each recording and transcribe each clip. Use one tag per turn. Untagged continuation lines stay with the preceding speaker.

```text
[speaker_1]: Did you hear the rain?
[speaker_2]: I did. It woke me up.
[speaker_1]: It's finally stopped.
```

The dialogue node synthesizes each turn independently, increments the seed, and inserts the selected pause between turns.

### Models and disk space

**Download one file per model.** The node pack includes a shared UMT5 tokenizer and both sampler configurations in [assets](assets). Each checkpoint includes the text encoder, generator and WavVAE.

| Download from Hugging Face | Size | Use |
|---|---:|---|
| [`LongCat-AudioDiT2-NAR-3.5B-NFT-bf16.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-NFT-bf16.safetensors?download=true) | 7.67 GB | Voice cloning |
| [`LongCat-AudioDiT2-NAR-3.5B-NFT-int8-convrot.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-NFT-int8-convrot.safetensors?download=true) | 4.48 GB | Smaller NFT weights |
| [`LongCat-AudioDiT2-NAR-3.5B-DMDR-bf16.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-DMDR-bf16.safetensors?download=true) | 7.67 GB | Fast previews |
| [`LongCat-AudioDiT2-NAR-3.5B-DMDR-int8-convrot.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-DMDR-int8-convrot.safetensors?download=true) | 4.48 GB | Smaller two-pass model |

**Automatic download** is off by default. When enabled, the loader downloads just the missing file from [Hugging Face](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/tree/main). It checks local files first, even when the toggle is on. All four checkpoints together take about 24.3 GB.

**Manual installation** works offline. Put the selected file directly in `ComfyUI/models/audiodit2/` or a registered `audiodit2` directory. Keep the original filename. The loader also accepts older conversions at `audiodit2/<model name>/model.safetensors`.

### Using another drive

To use custom folders, add a section to ComfyUI's `extra_model_paths.yaml` and restart. Use the directories that contain the v1 checkpoint folders or v2 files directly.

```yaml
longcat_models:
  is_default: true
  audiodit: D:/Models/audiodit
  audiodit2: E:/Speech/LongCat2
```

Both loaders search all registered paths before downloading. ComfyUI's first registered path for a category is its download destination. Use `is_default: true` to put a specific location first. If you already map standard model folders such as `D:/Models/checkpoints`, LongCat also checks existing sibling folders `D:/Models/audiodit` and `D:/Models/audiodit2`. Those inferred paths are for reading only. The node pack leaves your YAML untouched.

### Precision and memory

- **Weight storage** follows the filename. BF16 checkpoints store WavVAE in FP16. INT8 checkpoints convert the 320 attention and feed-forward projections directly from FP32 using ConvRot groups of 256 and per-row FP32 scales. They keep UMT5 and the other generator layers in BF16 and WavVAE in FP16.
- **INT8 computation** uses ComfyUI's native `int8_tensorwise` operations. On supported devices, Comfy Kitchen rotates and dynamically quantizes the activations for INT8 matrix multiplication. When ComfyUI disables INT8 compute, including on CPU in the tested build, the layers dequantize their weights as needed. Check the ComfyUI console at load time to see which mode is enabled.
- **Compute precision** controls floating-point operations independently of the checkpoint. It defaults to BF16 on supported CUDA devices and FP32 on CPU. WavVAE computes in FP16 on the BF16 CUDA path and FP32 otherwise. Choosing `fp32` here still uses the selected BF16 or INT8 file.
- **Device management** uses ComfyUI's dynamic patcher when AIMDO is active on CUDA and the standard patcher otherwise. CPU inference can take several minutes, especially for NFT.

## CUDA graphs

The switch on **LongCat AudioDiT2 Load Model** applies to both synthesis nodes, both samplers and both weight formats. It does not change v1 or ComfyUI's global settings.

| Setting | When to use it |
|---|---|
| **Off** (default) | Start here if VRAM is tight, you share the GPU with other models, or you make short DMDR previews of varying lengths. ComfyUI can move weights as needed and use AIMDO. |
| **On** | Try this when the model fits in VRAM. NFT runs the transformer 30 times per utterance. DMDR runs it twice, so it benefits most when you reuse a graph, for example by changing only the seed. |

Each transformer pass launches many small GPU operations. INT8 ConvRot also rotates and quantizes activations. In a short speech request, the time spent launching those operations can outweigh the faster INT8 matrix multiplication. A CUDA graph records one transformer pass and replays it with fresh inputs. Noise generation, guidance, progress and cancellation stay outside the graph.

Graph replay needs stable weight addresses. With the switch on, this loader uses ComfyUI's standard patcher and records a graph only if the model is fully resident. The first run pays a capture cost. Only the latest shape is cached. Changing the text token count or total audio frame count requires a new capture, as does reloading offloaded weights. A fixed duration alone does not guarantee reuse.

If the model is partially loaded, generation continues without a graph. CPU, unsupported devices, `--novram` and `--disable-cuda-graphs` use the normal loading path. If a recoverable capture error occurs, the loader logs a warning and continues without replay. Turn the switch off if you run out of VRAM.

## Benchmarks

**LongCat AudioDiT TTS v0.2.1 · 2026-12-30 · NVIDIA GeForce RTX 5090**

For a 15-second voice-cloning request, **NFT INT8 went from 7.030 s with default AIMDO to 0.490 s with warm graph replay**. That is 14.3× faster than the default and 13.1× faster than the same resident model without replay. With graphs on, INT8 peaked at 5.46 GiB and BF16 at 8.39 GiB.

**Capture matters for short jobs.** On a warmed model, the first DMDR INT8 generation with capture took 1.116 s, longer than the default 0.810 s. Reusing the graph brought it down to 0.160 s. Both NFT variants saved time even on the run that included capture.

| Model | Default AIMDO | Resident, no graph | Capture only | First run incl. capture | Warm graph | vs resident | vs default |
|---|---:|---:|---:|---:|---:|---:|---:|
| DMDR BF16 | 1.061 s | 0.442 s | 0.537 s | 0.671 s | **0.151 s** | 2.9× | 7.0× |
| DMDR INT8 | 0.810 s | 0.966 s | 0.921 s | 1.116 s | **0.160 s** | 6.0× | 5.1× |
| NFT BF16 | 6.301 s | 4.416 s | 0.434 s | 1.128 s | **0.649 s** | 6.8× | 9.7× |
| NFT INT8 | 7.030 s | 6.409 s | 0.554 s | 1.064 s | **0.490 s** | 13.1× | 14.3× |

Speedups use unrounded warm medians. The first run includes two transformer warm-ups for capture and excludes loading the model. **All 12 paired waveform comparisons matched sample for sample** between resident execution and graph replay at the same seed and precision.

![Generation time with default AIMDO, resident weights and CUDA graph replay](benchmarks/v0.2.1/speed.png)

![Peak dedicated process VRAM for all four AudioDiT2 checkpoints](benchmarks/v0.2.1/vram.png)

<details>
<summary>Test setup and how to read the charts</summary>

- **Default AIMDO** is the normal loader with `cuda_graphs` off. **Resident** is a benchmark control with the same weights kept on the GPU and replay bypassed. **Resident + CUDA graph** is the loader with the switch on. Comparing the last two isolates graph replay. The speedup column compares each run with the default.
- Same English voice-cloning request, 4.36 seconds of reference, 81 text tokens, 227 total latent frames and a 15-second target. The output was 14.93 seconds at 24 kHz after rounding to whole frames.
- Generation time is the median of three synchronized runs with different seeds after warm-up. It includes text encoding, sampling and waveform decoding. Loading and graph capture are excluded.
- Windows sampled dedicated GPU memory for the test process approximately every 25 ms. Peaks include the CUDA context and caches and exclude other applications. Brief spikes may be missed.
- Windows, ComfyUI 0.50.0, Comfy Kitchen 0.2.45, PyTorch 2.10.0+cu130, Transformers 5.22.0. Results vary with GPU, background load, duration and text length.

</details>

## Original AudioDiT nodes

The [v1 example workflow](example_workflows/LongCat-AudioDIT-TTS_example_workflow.json) opens with empty reference inputs. Choose your own recordings and enter their matching transcripts for voice cloning and dialogue.

Keep using **LongCat AudioDiT TTS**, **LongCat AudioDiT Voice Clone TTS** or **LongCat AudioDiT Multi-Speaker TTS**. Each v1 node retains automatic downloads. Local checkpoints live under `models/audiodit/<model name>/`. The bundled [UMT5 tokenizer](https://huggingface.co/google/umt5-base) works offline. An existing tokenizer next to a checkpoint or in `models/audiodit/umt5-base-tokenizer/` takes priority. Old model IDs ending in ` (auto download)` remain accepted.

| Model | Reference and output limit | Notes |
|---|---:|---|
| [LongCat-AudioDiT-1B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B) | 30 s | Smaller original model |
| [LongCat-AudioDiT-3.5B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-3.5B) | 60 s | Original FP32 |
| [LongCat-AudioDiT-3.5B-bf16](https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-bf16) | 60 s | Recommended v1 model |
| [LongCat-AudioDiT-3.5B-fp8](https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-fp8) | 60 s | 3.84 GB download, requires `fp8_scales.json` |

V1 FP8 weights expand to the selected floating-point precision when loaded. The 3.5B model uses about 7.14 GiB for BF16 parameters alone. Choose `auto` to select device precision. Voice cloning protects against FP16 overflow by using BF16 or FP32. Both cloning paths downmix, resample and peak-normalize the reference to −6 dBFS. A transcript is optional for v1.

Start with 16 steps and guidance 4.0. Use CFG for text or APG for cloning. The default attention backend is PyTorch SDPA. Optional SageAttention and FlashAttention require compatible installations and use SDPA when a real padding mask is needed. Keep-loaded caches v1 weights on CPU between successful runs. Turn it off to discard the cache after generation.

## Verification

All four checkpoints generated 24 kHz speech on CPU and on an RTX 5090 with ComfyUI's dynamic model patcher and AIMDO active. The test environment used ComfyUI 0.50.0, Comfy Kitchen 0.2.45, PyTorch 2.10.0 and Transformers 5.22.0.

For one 15-second voice-cloning request without graph replay, a CUDA trace at the Comfy Kitchen operator boundary recorded 640 INT8 ConvRot calls for DMDR and 9,600 for NFT. Both used group size 256. The default CPU path dequantized weights per layer.

### Developer tests

Run these commands from a [GitHub source checkout](https://github.com/Saganaki22/ComfyUI-LongCat-AudioDIT-TTS) with the ComfyUI Python environment. The Registry installation omits `tests/` and `tools/`. For a clone outside `custom_nodes`, set `COMFY_ROOT` to your ComfyUI source folder before running the tests. Pytest is only needed for development.

```sh
python -m pytest tests -q
python tools/check_nar.py --comfy /path/to/ComfyUI --models /path/to/models/audiodit2 --output /path/to/previews
```

The smoke test runs offline on CPU. Use `--plugin` to test a separate installation or extracted Registry package, `--load-only` to check weights without synthesizing, or `--model` with the filename minus `.safetensors` to test one checkpoint.

## Credits

[Extension license](LICENSE) · [Meituan AudioDiT2 inference source and license](audiodit2/LICENSE) · [ComfyUI quantization format](https://github.com/Comfy-Org/ComfyUI/blob/master/QUANTIZATION.md)

The NAR port follows [upstream revision 9c8410e](https://github.com/meituan-longcat/LongCat-AudioDiT2/tree/9c8410e75de218d8b76eb2433c570822309f5955). Configs and tokenizer files come from [the original checkpoint release](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B/tree/ee73b9399a2c3ee4dca55de1b3c9006a3e8ec375). Redistribute weights with the [MIT license](assets/audiodit2/LICENSE), [Apache 2.0 license](assets/umt5-base/LICENSE-APACHE-2.0) and [Google UMT5 notices](assets/umt5-base/THIRD_PARTY_NOTICES.txt).
