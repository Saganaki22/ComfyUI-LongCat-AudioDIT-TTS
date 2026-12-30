# ComfyUI-LongCat-AudioDIT-TTS · v0.2.3

[English](README.md) · [在 Hugging Face 下载 AudioDiT2 模型](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/tree/main) · [AudioDiT2 示例工作流](example_workflows/LongCat-AudioDiT2_NAR.json) · [初代示例工作流](example_workflows/LongCat-AudioDIT-TTS_example_workflow.json)

在 ComfyUI 中合成中英文语音、克隆音色，或让多位说话人轮流对话。输出为 24 kHz 单声道 `AUDIO`，可直接连接 **Preview Audio** 或 **Save Audio**。

**v0.2.3 更新** · Registry 安装包保留全部六个节点、分词器、配置和示例工作流。测试和开发工具仅保留在 GitHub 源码中。AudioDiT2 直接根据模型结构校验 INT8 投影层。已有权重和工作流可直接使用。

**终端进度（v0.2.2）** · 生成时，ComfyUI 终端中的 `tqdm` 进度条会显示采样进度、已用秒数、预计剩余时间和速度。生成结束后保留最终一行。计时包含音频解码，不含模型加载。多人对话共用一条总进度条，ComfyUI 界面进度和中断功能仍然可用。

DMDR 每轮更新 2 次，NFT 每轮更新 15 次。初代 AudioDiT 的 `steps` 表示时间点数，默认 16 个时间点对应 15 次欧拉更新。采样方式保持不变。

**CUDA Graphs（v0.2.1）** · 在 **LongCat AudioDiT2 Load Model** 上开启 `cuda_graphs`，可在 NVIDIA 显卡上加速 NFT 和重复运行的 DMDR。默认关闭，延续 ComfyUI 原有的显存管理方式，支持时使用 AIMDO。[查看 RTX 5090 实测](#性能测试)。

## AudioDiT2 节点

支持 **LongCat-AudioDiT2 NAR 3.5B** 的 NFT 和 DMDR 两种模型，保留初代 AudioDiT 的三个节点和原有模型目录。暂不支持 AudioDiT2 AR 2.5B。

| 节点 | 用途 |
|---|---|
| **LongCat AudioDiT2 Load Model** | 加载一个 NFT 或 DMDR 权重文件，可选 BF16 或 INT8 ConvRot。两个合成节点可共用同一加载器。 |
| **LongCat AudioDiT2 TTS & Voice Clone** | 输入文字生成语音。连接 `prompt_audio` 并在 `prompt_text` 中填写对应原文，即可克隆音色。 |
| **LongCat AudioDiT2 Multi-Speaker TTS** | 为 2–10 位说话人分别提供参考音频和原文，按说话人标签合成对话。 |

v0.2.0 修复了初代工作流中模型选择、FP8 缩放、参考音频归一化及模型卸载的问题。初代新建节点默认使用 BF16，已有工作流保留原来的模型选择。升级时更新同一插件并重启 ComfyUI 即可。

## 安装或升级

在 ComfyUI Manager 中搜索 `LongCat-AudioDiT`，安装或更新后重启 ComfyUI。手动安装可运行以下命令。

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Saganaki22/ComfyUI-LongCat-AudioDIT-TTS.git
```

手动升级时，在插件目录更新代码并重启 ComfyUI 即可。插件使用当前 ComfyUI 自带的 Python、PyTorch、Transformers 和音频处理库，无需额外安装依赖，也不会自行更改版本。使用 INT8 ConvRot 需要支持 `int8_tensorwise` 和 ConvRot 的 ComfyUI 及 Comfy Kitchen。若当前版本不支持，可选择 BF16。

## 第一次使用 AudioDiT2

1. 将 [示例工作流](example_workflows/LongCat-AudioDiT2_NAR.json) 拖入 ComfyUI。工作流已连接 **LongCat AudioDiT2 Load Model** → **LongCat AudioDiT2 TTS & Voice Clone** → **Preview Audio**。
2. 建议先选 `LongCat-AudioDiT2-NAR-3.5B-NFT-bf16`，`device` 和 `precision` 保持 `auto`。**默认关闭下载。** 若本地缺少模型，开启 `download_if_missing` 后运行一次，加载器会从 [Hugging Face](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/tree/main) 仅下载所选的一个权重文件。下载完成后可关闭该选项，离线使用。
3. 在 `text` 中填写要合成的内容。纯文本生成时，`prompt_audio` 和 `prompt_text` 都留空。克隆音色时，将 **Load Audio** 连接到 `prompt_audio`，并在 `prompt_text` 中准确填写录音原文。
4. `duration_seconds=0` 会按文字估算时长，也可指定新生成语音的秒数。**参考录音与生成语音合计最多 60 秒**，长文建议分段。固定非零 `seed` 可复用随机种子，设为 `0` 则每次随机。

### 模型选择与磁盘空间

克隆音色建议先试 NFT。它使用 16 个时间点进行 15 次欧拉更新。DMDR 采用两步蒸馏采样，适合快速试听。

**每个版本只需一个权重文件。** 插件已内置模型配置和 UMT5 分词器。手动安装时，从 [drbaph/LongCat-AudioDiT2-NAR-ComfyUI](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/tree/main) 下载下表中的任意一个文件，保留原文件名，直接放入 `ComfyUI/models/audiodit2/`。

| 从 Hugging Face 下载 | 大小 | 用途 |
| --- | ---: | --- |
| [`LongCat-AudioDiT2-NAR-3.5B-NFT-bf16.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-NFT-bf16.safetensors?download=true) | 7.67 GB | 音色克隆 |
| [`LongCat-AudioDiT2-NAR-3.5B-NFT-int8-convrot.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-NFT-int8-convrot.safetensors?download=true) | 4.48 GB | 较小的 NFT 权重 |
| [`LongCat-AudioDiT2-NAR-3.5B-DMDR-bf16.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-DMDR-bf16.safetensors?download=true) | 7.67 GB | 快速试听 |
| [`LongCat-AudioDiT2-NAR-3.5B-DMDR-int8-convrot.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-DMDR-int8-convrot.safetensors?download=true) | 4.48 GB | 较小的两步采样模型 |

例如，NFT BF16 的完整路径为 `ComfyUI/models/audiodit2/LongCat-AudioDiT2-NAR-3.5B-NFT-bf16.safetensors`。加载器也支持旧版目录结构 `models/audiodit2/<下拉框中的模型名>/model.safetensors`，已有模型无需移动。

- **存储格式**　BF16 包中的 VAE 以 FP16 保存。INT8 ConvRot 从原始 FP32 权重直接转换，仅量化 DiT 中的 320 个投影矩阵，旋转分组大小为 256，按输出通道保存缩放因子。
- **INT8 计算**　使用 ComfyUI 原生的 `int8_tensorwise` 算子。在受支持的设备上，Comfy Kitchen 对激活值进行旋转和动态量化，再执行 INT8 矩阵乘法。若 ComfyUI 禁用了 INT8 计算（如本次测试所用的 CPU），则按层反量化权重。加载模型时可在 ComfyUI 控制台查看启用的模式。
- **计算精度**　`precision=auto` 在 CPU 上使用 FP32，在支持 BF16 的 CUDA 设备上使用 BF16，此时 VAE 使用 FP16。选择 `fp32` 只会改变浮点运算精度，仍使用所选的 BF16 或 INT8 文件。
- **显存管理**　插件通过 ComfyUI 的 ModelPatcher 管理模型。ComfyUI 已启用动态显存管理且 AIMDO 可用时，插件可使用动态加载。

### 使用其他硬盘上的模型

可在 ComfyUI 的 `extra_model_paths.yaml` 中添加以下配置，修改路径后重启。初代模型存放在 `audiodit` 目录的各个模型子目录里，二代的权重文件直接放在 `audiodit2` 指定的目录里。

```yaml
longcat_models:
  is_default: true
  audiodit: D:/Models/audiodit
  audiodit2: E:/Speech/LongCat2
```

加载器会先检查所有路径，找不到模型时才下载到该类别的第一个注册目录。可用 `is_default: true` 指定优先路径。如果已有配置只映射了 `D:/Models/checkpoints` 等标准目录，插件也会查找同级已存在的 `audiodit` 和 `audiodit2` 文件夹。这些自动发现的目录仅用于读取。插件不会修改 YAML 文件。

## 多人对话

将加载器连接到 **LongCat AudioDiT2 Multi-Speaker TTS**。设置 `num_speakers`（2–10），为每位说话人提供 `speaker_N_audio` 和对应录音原文 `speaker_N_ref_text`。每轮从新的一行开始。

```text
[speaker_1]: 雨停了，要不要去河边走走？
[speaker_2]: 好啊，我去拿件外套。
```

节点逐轮生成后拼接，`pause_after_speaker` 控制轮次间的停顿，默认 0.4 秒。每轮单独计算时长上限。建议先用 3–8 秒清晰、完整的短句作为参考音频。若生成结果重复了参考内容，可在自然停顿处缩短录音并同步修改原文。节点会混为单声道、重采样并将峰值归一化至 −6 dBFS。

## CUDA Graphs

`cuda_graphs` 对两个 AudioDiT2 合成节点、两种采样方式以及 BF16 和 INT8 ConvRot 均有效。它不会更改初代节点或 ComfyUI 的全局设置。

| 设置 | 适用场景 |
|---|---|
| **关闭（默认）** | 显存有限、多个模型共用显卡，或使用 DMDR 生成长短不同的短句。ComfyUI 可按需调度权重，支持时使用 AIMDO。 |
| **开启** | 模型能完整放入显存时可尝试。NFT 每句调用 30 次 Transformer，单句就能多次复用计算图。DMDR 只调用两次，更适合仅改变随机种子等可反复复用计算图的场景。 |

每次 Transformer 推理都会启动大量小型 GPU 运算。INT8 ConvRot 还需要旋转并动态量化激活值。对于短语音，启动这些运算的开销可能抵消 INT8 矩阵乘法的速度优势。CUDA Graphs 会记录一次 Transformer 推理，再用新的输入回放。随机采样、引导、进度更新和取消操作仍在图外执行。

回放要求权重的显存地址保持不变。开启后，此加载器使用 ComfyUI 标准 ModelPatcher，仅在模型完全载入显存时捕获计算图。首次捕获需要额外时间，只缓存最近一种输入形状。文本 token 数或音频总帧数变化、卸载后重新加载权重都会触发重新捕获。仅固定时长无法保证复用。

模型未完全载入显存时会跳过捕获。CPU、不支持的设备、`--novram` 和 `--disable-cuda-graphs` 均使用常规加载方式。可恢复的捕获错误会触发日志警告，并切换至常规推理。如果显存不足，请关闭此选项。

## 性能测试

**LongCat AudioDiT TTS v0.2.1 · 2026-12-30 · NVIDIA GeForce RTX 5090**

同一个 15 秒音色克隆任务，**NFT INT8 从默认 AIMDO 的 7.030 秒降至计算图预热后的 0.490 秒**。相对默认模式加速 14.3 倍，相对同样常驻显存但未开启回放的对照组加速 13.1 倍。开启图回放后，INT8 专用显存峰值为 5.46 GiB，BF16 为 8.39 GiB。

**短任务要考虑首次捕获开销。** 模型预热后，DMDR INT8 首次生成连同捕获耗时 1.116 秒，长于默认的 0.810 秒。复用后只需 0.160 秒。两种 NFT 权重即使计入首次捕获也有加速。

| 模型 | 默认 AIMDO | 常驻无图 | 仅捕获 | 首次生成含捕获 | 预热后回放 | 相对常驻无图 | 相对默认 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DMDR BF16 | 1.061 s | 0.442 s | 0.537 s | 0.671 s | **0.151 s** | 2.9× | 7.0× |
| DMDR INT8 | 0.810 s | 0.966 s | 0.921 s | 1.116 s | **0.160 s** | 6.0× | 5.1× |
| NFT BF16 | 6.301 s | 4.416 s | 0.434 s | 1.128 s | **0.649 s** | 6.8× | 9.7× |
| NFT INT8 | 7.030 s | 6.409 s | 0.554 s | 1.064 s | **0.490 s** | 13.1× | 14.3× |

加速倍数按未四舍五入的预热后中位数计算。首次生成包括捕获前的两次 Transformer 预热，不含模型加载。相同种子和精度下，**常驻无图与图回放的 12 组波形逐采样点完全一致**。

![默认 AIMDO、权重常驻显存及 CUDA 图回放的生成耗时](benchmarks/v0.2.1/speed.png)

![四种 AudioDiT2 权重在不同模式下的进程专用显存峰值](benchmarks/v0.2.1/vram.png)

<details>
<summary>测试方法与图表说明</summary>

- **Default AIMDO** 为默认关闭开关的实测。**Resident** 是权重常驻显存、跳过图回放的对照组。**Resident + CUDA graph** 是打开开关的实测。比较后两项可以单独衡量图回放的效果。图中加速倍数以默认模式为基准。
- 使用相同的英文音色克隆请求，参考录音 4.36 秒，文本 81 个 token，共 227 个潜在音频帧。目标时长为 15 秒，按整帧取整后输出 14.93 秒，采样率 24 kHz。
- 预热后使用三个不同的种子，取三次同步计时的中位数。计时包含文本编码、采样和波形解码，排除模型加载和首次捕获。
- Windows 约每 25 毫秒采样一次测试进程的专用显存。统计包括 CUDA 上下文和缓存，排除了其他进程，可能漏掉极短的峰值。
- Windows、ComfyUI 0.50.0、Comfy Kitchen 0.2.45、PyTorch 2.10.0+cu130、Transformers 5.22.0。结果会随硬件、后台负载、文本长度和时长变化。

</details>

## 继续使用初代 AudioDiT

[初代示例工作流](example_workflows/LongCat-AudioDIT-TTS_example_workflow.json) 的参考音频输入已留空。请在克隆或多人对话时选择自己的录音并输入对应原文。

原工作流可继续使用 **LongCat AudioDiT TTS**、**LongCat AudioDiT Voice Clone TTS** 和 **LongCat AudioDiT Multi-Speaker TTS**。初代节点仍会在首次运行时自动下载所选模型，也可以手动将模型目录放入 `ComfyUI/models/audiodit/`。

| 初代模型与下载链接 | 每轮时长上限（含参考音频） |
| --- | ---: |
| [LongCat-AudioDiT-1B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B) | 30 秒 |
| [LongCat-AudioDiT-3.5B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-3.5B) | 60 秒 |
| [LongCat-AudioDiT-3.5B-bf16](https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-bf16) | 60 秒 |
| [LongCat-AudioDiT-3.5B-fp8](https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-fp8) | 60 秒 |

- 初代声音克隆可选填录音原文。建议从 `steps=16`、`guidance_strength=4` 开始，纯文本用 `cfg`，克隆用 `apg`。
- `dtype` 和 `attention` 建议先选 `auto`。克隆时若解析到 FP16，会自动改用 BF16 或 FP32。FP8 模型需保留 `fp8_scales.json`，加载时会还原为浮点权重。
- 开启 `keep_model_loaded` 可在两次生成之间复用卸载到 CPU 的模型。关闭后，运行结束即清除插件缓存。
- 插件已内置 [UMT5 分词器](https://huggingface.co/google/umt5-base)，可直接离线使用。模型目录或 `models/audiodit/umt5-base-tokenizer/` 中已有的完整分词器会优先使用。

四个 AudioDiT2 模型均在 CPU 和 RTX 5090 上生成了 24 kHz 语音。以一次关闭图回放的 15 秒音色克隆为例，在 Comfy Kitchen 算子入口记录到 DMDR 调用 640 次 INT8 ConvRot，NFT 调用 9,600 次，分组大小均为 256。CPU 默认逐层反量化权重。

[AudioDiT 源码](https://github.com/meituan-longcat/LongCat-AudioDiT) · [AudioDiT2 源码](https://github.com/meituan-longcat/LongCat-AudioDiT2) · [MIT 许可证](LICENSE)
