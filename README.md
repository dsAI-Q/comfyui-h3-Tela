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
| **dsai H3 Tela 引擎检测 🐒** | 看引擎装没装、是哪一版；「操作」选「安装或更新」可以强制换成最新版 |
| **dsai H3 Tela LoRA 加载器 🐒** | 一次挂一个 LoRA，输出标准 LoRA 栈；几个加载器串起来就是多 LoRA |
| **dsai H3 Tela 采样器 🐒** | 一个节点覆盖 文生视频（T2VA）/ 首尾帧（FL2VA）/ 多模态参考（Ref2VA），参数全部中文 |

采样节点输出 `images`（24 fps 的 IMAGE 批次）、`audio`（AUDIO）和 `mp4`（成片路径）。接 ComfyUI 自带的 **Create Video**（24 fps）→ **SaveVideo** 就能存片。

### 每个参数都有中文注释

三个节点的每个参数（输入口、输出口、节点本身）都写了简短的中文说明：**鼠标停在参数上 0.5 秒**就会弹出来。
不知道某个参数干什么、该填多少，直接把鼠标停上去看。

### 为什么 LoRA 要用它自带的加载器

H3 的 LoRA 是 **tela 引擎**在推理时挂的（`--lora 文件:强度:branch|fold`），权重由引擎自己读，
不走 ComfyUI 的 MODEL。所以 ComfyUI 自带的 `Load LoRA`、rgthree 的 LoRA 加载器、Easy-Use 的堆栈都接不上：
它们改的是 MODEL 权重，而这个采样器根本没有 MODEL 输入口。
本插件的加载器输出的是标准 `LORA_STACK`（名字 + 模型强度 + CLIP 强度），可以一个串一个，
别的认 LoRA 栈的节点也认它；真正挂 LoRA 的还是采样器。

## 需要哪些模型

放到 ComfyUI 的 `models/` 下（`extra_model_paths.yaml` 里的目录也认）：

| 目录 | 文件 |
| --- | --- |
| `diffusion_models` | 一个 H3 **视频** checkpoint（ref2va / fl2va）。`*_image_*` 是出静图的，节点会把它从下拉里过滤掉 |
| `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| `vae` | `minimax_h3_video_vae_int8_convrot.safetensors`（**推荐，0.5.x 的解码器要 INT8**）、`minimax_h3_video_vae_fp16.safetensors`、`minimax_h3_audio_vae_fp32.safetensors` |
| `loras` | 可选的 H3 LoRA：加速（Pika / TaoMate / LightX2V）、人物、风格、滑块类都行；节点支持**同时挂多个** |

模型还没放进 ComfyUI？每个权重下拉框旁边都有对应的 `*_path` 输入，可以直接填绝对路径（比如复用已有的 tela-Studio 模型目录）。

## 内存 / 显存怎么控制（默认就按你的机器来）

节点里有两个预算：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `显存预算` | `自动（按空闲显存算）` | 空闲显存 − 2 GB，取能装下的最高档：6 / 8 / 12 / 16 / 24 GB。填死值就按死值跑。 |
| `内存上限MB` | `0` | 0 = 自动：可用内存 − 预留（总内存的 15%，夹在 4~8 GB）。填数字就按数字封顶。 |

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

机器小或者是边跑边干别的，直接把 `内存上限MB` 填小（比如 `12288`）、`显存预算` 选 `8GB`。

## 长视频 & 分窗重叠帧

「时长秒」可以填到 60 秒（帧数自动按 17k+5 对齐）。超过显存能一口吃下的长度时要靠分窗：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `窗口帧数` | `0` | 0 = 交给 tela 自动（显存不够才分窗）；填数字=固定每窗帧数，比如 `39` |
| `重叠帧数` | `0` | 相邻两窗重叠多少帧，建议窗宽的 1/3~1/2，比如 `17` |
| `窗口混合` | `自动` | 重叠区怎么融：自动 / 平均 / 固定上一窗 / 热身步进 |
| `窗口锚点` | `本窗坐标 local` | 每窗按自己的坐标算；全局坐标更连贯但更慢 |

**实测**（RTX 5070 Ti）：73 帧 / 640×352 / 4 步 / 窗口 39 帧 + 重叠 17 帧 → 60.9 秒出片，重叠区没有跳帧接缝。

注意 tela 的分窗限制（插件会提前拦）：
- 分窗时 **CFG 必须是 1.0**（>1 会被 tela 拒绝）
- 重叠帧数必须小于窗口帧数
- 分窗模式不支持首尾帧关键帧锁定、DWD 适配器

不分窗（窗口帧数=0）时就是一遍过，显存够就最快；显存不够 tela 会自动降级分窗。
## 示例 workflow

`example_workflows/dsai_h3_tela_ref2va.json`：一张参考图 + 两个 LoRA 加载器 → Ref2VA → Create Video(24fps) → Save Video。
「加载视频」「加载音频」两个节点也摆在旁边（没连线）。

导入方法：打开 ComfyUI 页面，把 JSON 拖进画布，或菜单 Workflow → Open 选它。导入后：

1. 「参考图」节点换成你自己的图（会当成 `<Picture 1>`）
2. 要参考视频/音频：把「加载视频」「加载音频」的输出拖到采样器的 `参考视频1` / `参考音频1`
3. 要挂 LoRA：在两个「LoRA 加载器」里各选一个（保持「不挂 LoRA」就不起作用）
4. 采样器里确认四个下拉：模型=H3 ref2va、文本编码器=qwen3vl 32b int8、
   视频VAE=**int8_convrot**（0.5.x 的 ABI 4 要 INT8）、音频VAE=fp32
5. 提示词里用 `<Picture 1>` 指代参考图；想更长就调「时长秒」
6. 直接运行，显存/内存预算按「自动」走

## 三个模式怎么用

- **文生视频（T2VA）**：只写提示词。不要接参考图/首尾帧。
- **首尾帧（FL2VA）**：接「首帧」，可选「尾帧」。
- **多模态参考（Ref2VA）**：最多 9 张参考图、3 段参考视频、3 段参考音频。节点上先只显示「参考图1 / 参考视频1 / 参考音频1」，连一张（或填一段）就自动长出下一个；提示词里用 `<Picture 1>`、`<Video 1>`、`<Audio 1>` 指代。

参考图/视频/音频的接法一样，都是连线：

| 参考 | 接什么 | 节点上长出的口 |
| --- | --- | --- |
| 图 | ComfyUI 自带的 **Load Image**（或任何输出 IMAGE 的节点） | `参考图1` … `参考图9` |
| 视频 | ComfyUI 自带的 **Load Video**（输出 VIDEO） | `参考视频1` … `参考视频3` |
| 音频 | ComfyUI 自带的 **Load Audio**（输出 AUDIO） | `参考音频1` … `参考音频3` |

旧版「参考视频N路径 / 参考音频N路径」输入框还留着（接了线或填了值才显示），老工作流不用改；
同一个参考既连线又填路径会直接报错，不猜你要用哪个。

尺寸会按 32 自动对齐，时长按 tela 的 17k+5 帧自动对齐，日志里会写「实际多少帧 / 多少秒」。

**参考视频比请求时长短时**：只有引擎支持 `--guide`（把视频当「重制引导」）时，插件才会把时长压到参考视频的长度
（否则 tela 会报 `remake guide has N frames, M needed`）。tela 0.5.x 没有 `--guide`，参考视频走 `--ref`，
只是参考，不会缩短成片。

### 声音

| 声音 | 传给 tela | 说明 |
| --- | --- | --- |
| 生成声音 | `--audio generate` | 默认，引擎自己配声音 |
| 不要声音 | `--audio none` | 成片没有音轨 |
| 沿用参考原声 forced | `--audio forced` | 只能有**恰好 1 段带音轨的参考视频**；参考音频和参考视频原声不能同时用（插件会提前拦） |

### 读回帧数上限

成片会被解码成 IMAGE 批次读回 ComfyUI（方便接预览/后续节点），这一步占内存。开跑前插件会算一遍，
超过本机留给它的预算就直接报错并告诉你怎么改。机器内存紧时可以填 `回读帧数上限`（帧数）：
成片 mp4 仍然完整保存，只是读回的画面和音频截到这么多帧。

## 多个 LoRA 同时挂（加速 + 人物 + 风格）

用 **dsai H3 Tela LoRA 加载器**：一个加载器选一个 LoRA、填强度；把上一个加载器的 `LoRA栈` 接到下一个的 `LoRA栈`，
最后一个接到采样器的 `LoRA栈`。想挂几个串几个，顺序就是叠加顺序。

- 采样器上的 `LoRA模式` 是栈里所有 LoRA 共用的：`分支 branch（推荐）`；**INT4 / NVFP4 基底只能用 branch**，
  fold 要融进权重而量化过的权重融不了
- 同一个文件选两次、或强度填 0，会被自动跳过（日志里会写「已跳过」）
- 兼容：采样器上原来的 `LoRA1`~`LoRA4` 四个槽还在（留空时自动隐藏），老工作流照常跑

典型组合：

| 目的 | 加载器 |
| --- | --- |
| 加速 + 风格 | 加载器1 = 4 步加速 LoRA（1.0）＋ 加载器2 = 电影感/风格 LoRA（0.6~0.8） |
| 加速 + 人物 | 加载器1 = 加速 LoRA（1.0）＋ 加载器2 = 人物 LoRA（0.8） |
| 只加速 | 只用加载器1 |

每个 branch LoRA 会额外吃显存（小的约 0.2 GB，几 GB 的大 LoRA 就按大小算），显存紧就把「显存预算」降一档。

## 关于进度条

tela 的 CLI 不输出百分比，所以插件里的进度条是**估算**：每 2 秒挪一格到 90%，跑完跳到 95%，读回画面后 99%。
它只能告诉你「还在跑 / 快完了」，别拿它算剩余时间。真实耗时看日志里的 `[tela:perf] ... total=xx s`。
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
| 报 `remake guide has N frames, M needed` | 参考视频太短：只有引擎支持 `--guide` 时才会遇到，把「时长秒」调小 |
| 报 `image-only checkpoint has no audio stream` | 选成 image 模型了，换成 ref2va / fl2va 的视频模型 |
| 报 `参考视频1同时接了输入又填了「参考视频1路径」` | 同一个参考只能给一个来源：清空路径框，或断开连线 |
| 报 `参考视频1需要接一个 VIDEO（来自「加载视频」节点）` | 接的不是 VIDEO 类型，改用 ComfyUI 自带的 Load Video |
| 报 `把成片读回 ComfyUI 需要约 X GB 内存…超过了` | 缩短「时长秒」、降分辨率，或填「回读帧数上限」（成片仍完整保存） |
| 报 `空闲显存只有 X GB，tela 最低也要 6GB 左右` | 关掉占显卡的程序（浏览器、游戏、其他生成工具），或等上一个任务结束 |
| 日志里 `检测到 N 个已经在跑的 tela 进程` | 上次没退干净的任务占着显存和内存，任务管理器里结束掉再跑 |
| 报 `Value not in list: LoRA3模式: '' not in [...]` | 批处理工具把没填的参数写成了空字符串，见下面「空的参数不会被拒绝」，0.2.1 起不用改工作流 |

### 空的参数不会被拒绝（0.2.1 起）

有些批处理 / 自动改工作流的工具会把「没填的参数」写成空字符串 `""` 再提交，ComfyUI 校验时就会整张工作流报
`Value not in list: … '' not in [...]` 并放弃执行（`Output will be ignored`）。0.2.1 起插件在收到任务时先检查自己的节点：

- 下拉框、数字是空值 → 换回默认值；
- 单行文本框是空值 → 换回默认值（多行提示词框只有真的没传才补）；
- 连线型输入口传了空值 → 当作没接；
- 正常填写的值（包括填错的）不动，别的节点也不碰。

每处改动都会在日志里写一行，例如 `节点 6（DsaiH3TelaSampler）：「LoRA3模式」是空值 → 用默认「分支 branch（推荐）」`。

## 致谢

- 推理引擎：[sfumato-ai/tela](https://github.com/sfumato-ai/tela)（本插件只调用，不打包其二进制）
- 模型：[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)，使用需遵守其社区许可证

## 许可

MIT（只覆盖本插件代码）。
