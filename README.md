# ComfyUI-H3-Tela

在 ComfyUI 里跑 **MiniMax-H3** 视频生成。引擎来自 [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（C++20 + CUDA 自研推理），这个插件只做 ComfyUI 封装，**不包括引擎本身**。

**装完就能用**：插件发现没有 tela 引擎，会自动下载官方最新正式版（约 600 MB）并解压到插件的 `.runtime/`，不需要你手动放文件、不需要设环境变量。

## 安装

用 ComfyUI Manager 的「Install via Git URL」填：

```
https://github.com/dsAI-Q/comfyui-h3-Tela.git
```

Manager 会跑 `install.py`，这时引擎就开始下载了。也可以手动：

```
cd ComfyUI/custom_nodes/comfyui-h3-Tela
python install.py
```

首次进 ComfyUI 如果还在下载，插件会在后台继续，节点运行时会等它装完。

## 节点

| 节点 | 用途 |
| --- | --- |
| **dsai H3 Tela Runtime 🐒** | 看引擎装没装、是哪一版；`install_or_update` 可以强制换成最新版 |
| **dsai H3 Tela Sampler 🐒** | 一个节点覆盖 T2VA 文生视频 / FL2VA 首尾帧 / Ref2VA 多模态参考 |

采样节点输出 `images`（24 fps 的 IMAGE 批次）、`audio`（AUDIO）和 `mp4`（成片路径）。接 ComfyUI 自带的 **Create Video**（24 fps）→ **SaveVideo** 就能存片。

## 需要哪些模型

放到 ComfyUI 的 `models/` 下（`extra_model_paths.yaml` 里的目录也认）：

| 目录 | 文件 |
| --- | --- |
| `diffusion_models` | 一个 H3 视频 checkpoint（Ref2VA / FL2VA / image 任选其一） |
| `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| `vae` | `minimax_h3_video_vae_int8_convrot.safetensors`（**推荐，0.5.x 的解码器要 INT8**）、`minimax_h3_video_vae_fp16.safetensors`、`minimax_h3_audio_vae_fp32.safetensors` |
| `loras` | 可选的 H3 加速 LoRA（如 Pika、TaoMate） |

模型还没放进 ComfyUI？每个权重下拉框旁边都有对应的 `*_path` 输入，可以直接填绝对路径（比如复用已有的 tela-Studio 模型目录）。

## 内存 / 显存怎么控制（默认就按你的机器来）

节点里有两个预算：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `vram_budget` | `auto` | 空闲显存 − 2 GB，取能装下的最高档：6 / 8 / 12 / 16 / 24 GB。填死值就按死值跑。 |
| `ram_limit_mb` | `0` | 0 = 自动：可用内存 − 预留（总内存的 15%，夹在 4~8 GB）。填数字就按数字封顶。 |

跑之前会做三件事：

1. 先让 ComfyUI 卸载它自己占的模型、清显存缓存（`unload_all_models` + `soft_empty_cache`）；
2. 读一遍本机可用显存/内存，算预算，日志里打一行 `资源预算：显存预算 12gb（空闲 14.6 / 15.9 GB），常驻内存上限 29.3 GB…`；
3. 把内存上限通过 `H3_HOST_RAM_MB` + `H3_HOST_PIN_LIMIT_MB` 传给 tela，进程内存压在这个值以内。

**实测（RTX 5070 Ti 16 GB / 48 GB 内存，Ref2VA 832×480 / 22 帧 / 5 步）**：

| 设置 | 结果 |
| --- | --- |
| 不设 `H3_HOST_RAM_MB`（只有 PIN 限制） | 可用内存最低掉到 **7.5 GB**，机器接近卡死 |
| `H3_HOST_RAM_MB` = 20 GB（插件默认就是这样） | 可用内存最低 **31 GB**，26 秒出片，速度基本不变 |
| `--vram-budget 12gb` | DiT 只常驻 22/50 块、23 块流式，不再把 16 GB 显存吃满 |

机器小或者是边跑边干别的，直接把 `ram_limit_mb` 填小（比如 `12288`）、`vram_budget` 选 `8gb`。

## 示例 workflow

`example_workflows/dsai_h3_tela_ref2va.json`：一张参考图 → Ref2VA → Create Video(24fps) → Save Video。

导入方法：打开 ComfyUI 页面，把 JSON 拖进画布，或菜单 Workflow → Open 选它。导入后：

1. 「参考图」节点换成你自己的图（会当成 `<Picture 1>`）
2. 采样节点里确认四个下拉：checkpoint 选 H3 ref2va、text_encoder 选 qwen3vl 32b int8、
   video_vae 选 **int8_convrot**（0.5.x 的 ABI 4 要 INT8）、audio_vae 选 fp32
3. 提示词里用 `<Picture 1>` 指代参考图；想更长就调 `seconds`
4. 直接运行，显存/内存按 auto 走

## 三个模式怎么用

- **T2VA 文生视频**：只写提示词。不要接参考图/首尾帧。
- **FL2VA 首尾帧**：接 `first_frame`，可选 `last_frame`。
- **Ref2VA 多模态参考**：最多 3 张 `picture_*`、一个 `guide_video_path`、一个 `reference_audio_path`；提示词里用 `<Picture 1>`、`<Video 1>`、`<Audio 1>` 指代。

尺寸会按 32 自动对齐，时长按 tela 的 17k+5 帧自动对齐，日志里会写「实际多少帧 / 多少秒」。

**参考视频比请求时长短时**，插件会自动把时长压到参考视频的长度（tela 的要求，否则会报
`remake guide has N frames, M needed`）。

## 引擎查找顺序

1. 环境变量 `TELA_EXECUTABLE`
2. `.runtime/active.json`（插件自己装的）
3. `.runtime/tela-*/bin/tela(.exe)`
4. PATH 里的 `tela(.exe)`
5. 都没有 → **自动下载官方最新正式版**（`releases/latest`，不含预发布）

下载走系统代理；Windows 下会读注册表里的「系统代理」设置，Clash 这类加速器默认就是这个模式。

### 离线安装

把官方 `tela-windows-x86_64.zip` 放到插件根目录（和 `install.py` 同级），重启 ComfyUI 即可，插件会校验并解压它。

## 排错

| 现象 | 处理 |
| --- | --- |
| 下载很慢/失败 | 挂加速器后重启；或按上面的离线安装放 zip |
| 引擎装上但报 CUDA 错误 | 更新 NVIDIA 驱动；用 **dsai H3 Tela Runtime** 节点看版本 |
| 报 `ffmpeg not found` | ComfyUI 的 PATH 里要有 `ffmpeg` 和 `ffprobe` |
| 报 `remake guide has N frames, M needed` | 参考视频太短，把 `seconds` 调小（插件已自动收敛，老版本还会遇到） |

## 致谢

- 推理引擎：[sfumato-ai/tela](https://github.com/sfumato-ai/tela)（本插件只调用，不打包其二进制）
- 模型：[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)，使用需遵守其社区许可证

## 许可

MIT（只覆盖本插件代码）。
