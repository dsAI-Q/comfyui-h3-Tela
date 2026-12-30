"""ComfyUI nodes for the comfyui-h3-Tela plugin（界面参数全部中文）。"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from . import backend
from .runtime import ensure_runtime, log, read_identity, runtime_info

CATEGORY = "dsai/H3 Tela"
TEMP_PREFIX = "dsai_h3_tela_"

# 界面显示中文，传给 tela 的仍是它认的英文值
MODES = {
    "文生视频（T2VA）": "T2VA",
    "首尾帧（FL2VA）": "FL2VA",
    "多模态参考（Ref2VA）": "Ref2VA",
}
SAMPLERS = {
    "快速 lcm": "lcm",
    "标准 euler": "euler",
    "流式 piflow（pi-H3）": "piflow",
}
VRAM_BUDGETS = {
    "自动（按空闲显存算）": "auto",
    "6GB": "6gb",
    "8GB": "8gb",
    "12GB": "12gb",
    "16GB": "16gb",
    "24GB": "24gb",
}
AUDIO_MODES = {
    "生成声音": "generate",
    "不要声音": "none",
    "沿用参考原声 forced": "forced",
}
LORA_MODES = {
    "分支 branch（推荐）": "branch",
    "融合 fold（INT8/BF16 基底）": "fold",
}
WINDOW_BLENDS = {
    "自动": "auto",
    "平均": "average",
    "固定上一窗": "pin",
    "热身步进": "warmup",
}
WINDOW_ROPES = {
    "本窗坐标 local": "local",
    "全局坐标 global": "global",
}
# 加速：cuda-graph 是 DiT 静态图（tela 官方称与 eager 完全一致）；spark 是稀疏注意力（更快，画质可能有细微变化）
SPEED_MODES = {
    "标准（静态图，推荐）": "graph",
    "激进（静态图 + 稀疏注意力）": "graph+spark",
    "兼容优先（都关）": "off",
}
REF_TOKENS = {
    "不剪（默认）": "full",
    "pcrg（免训练剪枝）": "pcrg",
    "codec（H.264 剪枝，要 LoRA）": "codec",
}
LORA_NONE = "不挂 LoRA"
CONTROLNET_NONE = "不用 ControlNet"
# CFG>1 时引擎强制要求非空的负面提示词（--cfg > 1.0 requires a non-empty --prompt-neg）；
# 留空就自动填这份，够用且不会把画面带偏
DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, distorted face, deformed features, extra fingers, "
    "watermark, text, subtitles, cartoon, 3d render, frozen frame"
)


def _as_bool(value) -> bool:
    """开关控件的值：批处理工具可能写成字符串（"false"/"0"），别让 "false" 变成 True。"""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on", "是", "开")
    return bool(value)


def _lora_slot(index: int, loras: list[str]) -> dict:
    """旧版 LoRA 槽（已弃用，留着是为了老工作流还能跑）。
    控件顺序不能动：老工作流按位置存值，动了就会全部错位。"""
    return {
        f"LoRA{index}": (loras, {"tooltip": "旧版 LoRA 槽（已弃用，建议改用「LoRA 加载器」接 LoRA栈）。"
                                          "选「不挂 LoRA」就不生效。"}),
        f"LoRA{index}强度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                     "tooltip": "这个 LoRA 的强度。0 = 不生效，1 = 原样，越大效果越重。"}),
        f"LoRA{index}模式": (list(LORA_MODES), {
            "tooltip": "分支 branch：不动基底权重，推荐，INT4/NVFP4 只能用这个；"
                       "融合 fold：把 LoRA 融进权重，只有 INT8/BF16 基底能用。"}),
    }


def _image_ref(index: int) -> tuple:
    return ("IMAGE", {"tooltip": f"多模态参考用：参考图 {index}，提示词里写 <Picture {index}> 指代。"
                                 "连上一张才长出下一张。"})


def _video_ref(index: int) -> tuple:
    return ("VIDEO", {"tooltip": f"多模态参考用：参考视频 {index}（接「加载视频」），提示词里写 <Video {index}>；"
                                 "视频自带的声音也会一起用上。"})


def _audio_ref(index: int) -> tuple:
    return ("AUDIO", {"tooltip": f"多模态参考用：参考音频 {index}（接「加载音频」），提示词里写 <Audio {index}>。"})


def _video_path(index: int) -> tuple:
    return ("STRING", {"default": "", "tooltip": f"旧版：直接填参考视频 {index} 的本地路径（已弃用，"
                                                 "改成接「加载视频」）。和连线二选一。"})


def _audio_path(index: int) -> tuple:
    return ("STRING", {"default": "", "tooltip": f"旧版：直接填参考音频 {index} 的本地路径（已弃用，"
                                                 "改成接「加载音频」）。和连线二选一。"})


def _temp_root() -> Path:
    """临时目录优先用 ComfyUI temp，但要求路径全 ASCII：
    tela 历史上读不了非 ASCII 路径，中文用户名/中文 ComfyUI 目录会在这里炸。"""
    candidates = []
    try:
        import folder_paths
        candidates.append(Path(folder_paths.get_temp_directory()))
    except Exception:
        pass
    candidates.append(Path(tempfile.gettempdir()))
    system_root = os.environ.get("SystemRoot") or os.environ.get("windir")
    if system_root:
        candidates.append(Path(system_root) / "Temp")
    for base in candidates:
        try:
            root = base / TEMP_PREFIX.strip("_")
            root.mkdir(parents=True, exist_ok=True)
            if str(root).isascii():
                return root
        except OSError:
            continue
    fallback = Path(tempfile.mkdtemp(prefix=TEMP_PREFIX))
    log(f"找不到纯英文的临时目录，只能用 {fallback}：tela 可能读不了中文路径，"
        "如果报路径相关的错，请把 ComfyUI 装到英文目录。")
    return fallback


def _output_root() -> Path:
    """成片 mp4 存到 ComfyUI 的 output 目录（拿不到就退回临时目录）。"""
    try:
        import folder_paths
        root = Path(folder_paths.get_output_directory())
    except Exception:
        root = _temp_root()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _keep_render(output: Path) -> Path | None:
    """把成片从临时目录挪到 output 目录。文件名带时间戳，同名自动加序号，绝不覆盖。"""
    if not output.is_file():
        return None
    out_root = _output_root()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    saved = out_root / f"h3_tela_{stamp}.mp4"
    index = 2
    while saved.exists():
        saved = out_root / f"h3_tela_{stamp}_{index}.mp4"
        index += 1
    try:
        shutil.move(str(output), str(saved))
    except OSError as error:
        raise backend.TelaError(f"Could not save the mp4 into {out_root}: {error}") from error
    return saved


def _ascii_safe(path: Path, work: Path, label: str, stem: str = "") -> Path:
    """参考视频/音频路径含中文时复制成 ASCII 临时文件，原文件不动。

    临时名 = 用途 + 来源路径的哈希 + 清洗后的文件名：不同目录里清洗后同名的文件
    （D:\\素材A\\动作.mp4 和 D:\\素材B\\表情.mp4 清洗后都变成 __.mp4）不会互相覆盖。
    """
    if path is None or str(path).isascii():
        return path
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    safe_name = re.sub(r"[^0-9A-Za-z._-]", "_", path.name)
    prefix = f"input_{stem}_" if stem else "input_"
    target = work / f"{prefix}{digest}_{safe_name}"
    if not target.is_file():
        shutil.copy2(path, target)
    log(f"{label}路径含非 ASCII 字符，已复制成临时文件：{target.name}")
    return target


def _save_image(image, path: Path, label: str = "图片") -> Path:
    """IMAGE tensor [H,W,C] / [B,H,W,C] -> PNG（一次接多张时只用第一张）。"""
    import numpy as np
    from PIL import Image

    array = image
    if hasattr(array, "detach"):
        array = array.detach().cpu().numpy()
    array = np.asarray(array)
    if array.ndim > 3 and array.shape[0] > 1:
        log(f"{label}一次接了 {array.shape[0]} 张，只用第 1 张（另外 {array.shape[0] - 1} 张没用到）")
    while array.ndim > 3:
        array = array[0]
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3:
        raise backend.TelaError(f"{label}的形状不对：{tuple(array.shape)}（需要 [高, 宽, 通道]）")
    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)        # 灰度图补成 RGB
    elif array.shape[2] == 4:
        array = array[:, :, :3]                     # 丢掉 alpha
    elif array.shape[2] != 3:
        raise backend.TelaError(f"{label}的通道数不对：{array.shape[2]}（需要 3 通道 RGB）")
    if array.dtype != np.uint8:
        array = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(np.ascontiguousarray(array)).save(path)
    return path


def _runtime_progress_bar():
    """ComfyUI 的进度条；没有 comfy.utils 时返回 None（单测环境）。"""
    try:
        from comfy.utils import ProgressBar
        return ProgressBar(100)
    except Exception:
        return None


def _download_progress(bar):
    """把「已下字节/总字节」映射成进度条上的 0~99（没进度条就返回 None）。"""
    if bar is None:
        return None

    def report(received, total):
        if total:
            bar.update(min(99, int(received * 100 / total)))

    return report


def _force_cli() -> bool:
    """H3_TELA_CLI=1 时强制走老命令行链路（原生接口出问题时留的逃生口）。"""
    return str(os.environ.get("H3_TELA_CLI", "")).strip().lower() in ("1", "on", "true", "yes")


def _split_h3_latent(value):
    """ComfyUI 的 H3 LATENT：可能是嵌套张量（视频 + 音频），也可能只有视频。
    视频 latent 的形状是 [1, 24, T, H, W]，T 必须是 5×n+2。"""
    if not isinstance(value, dict) or value.get("samples") is None:
        raise backend.TelaError("H3 Latent 需要接一个 LATENT（本插件的 video_latent 或 ComfyUI 的 H3 采样器）。")
    samples = value["samples"]
    tensors = getattr(samples, "tensors", None)
    video = tensors[0] if tensors else samples
    if hasattr(video, "detach"):
        video = video.detach()
    if video.ndim == 4 and int(video.shape[0]) == 24:
        video = video.unsqueeze(0)
    if video.ndim != 5 or int(video.shape[1]) != 24:
        raise backend.TelaError(
            f"H3 Latent 的形状不对：{tuple(video.shape)}（需要 [1, 24, T, H, W]，24 是 H3 的潜空间通道数）")
    t = int(video.shape[2])
    if t < 2 or (t - 2) % 5:
        raise backend.TelaError(
            f"H3 Latent 的时间长度不对：{t} 个切片（需要 5×n+2，比如 2 / 7 / 12…；"
            f"对应 5 / 22 / 39 … 帧）")
    if int(video.shape[0]) != 1:
        log(f"H3 Latent 一次接进来 {int(video.shape[0])} 条，只用第 1 条")
        video = video[:1]
    return video.float().cpu().contiguous()


def _write_latent_canvas(value, work: Path, denoise: float) -> dict:
    """把接进来的 H3 LATENT 存成 tela 认的 canvas 文件（{"video": [24,T,H,W]} float32）。"""
    from safetensors.torch import save_file

    video = _split_h3_latent(value)
    denoise = max(0.01, min(1.0, float(denoise)))
    if denoise >= 1.0:
        raise backend.TelaError(
            "「潜空间降噪」必须小于 1.0，否则等于把接进来的 latent 整个丢掉重新生成。"
            "想保留原来的画面就从 0.3~0.6 试起。")
    t, h, w = int(video.shape[2]), int(video.shape[3]), int(video.shape[4])
    path = work / "latent_canvas.safetensors"
    save_file({"video": video[0]}, str(path), metadata={"format": "h3_video_latent"})
    return {"path": path, "denoise": denoise,
            "width": w * 16, "height": h * 16, "frames": (t - 2) // 5 * 17 + 5}


def _video_to_file(video, work: Path, stem: str, label: str) -> Path:
    """ComfyUI 的 VIDEO → 本地文件。
    没裁剪过的 mp4 原文件直接用（不重编码，音轨原样保留）；
    裁剪过的、别的容器、内存里的视频才让 ComfyUI 另存一份 mp4。"""
    if not hasattr(video, "save_to"):
        raise backend.TelaError(f"{label}需要接一个 VIDEO（来自「加载视频」节点），"
                                f"现在接的是 {type(video).__name__}。")
    source = None
    trim = (0.0, 0.0)
    crop = None
    try:
        source = video.get_stream_source()
    except Exception:
        source = None
    try:
        start, duration = video.get_active_trim_window()
        trim = (float(start or 0), float(duration or 0))
    except Exception:
        trim = (0.0, 0.0)
    try:
        crop = video.get_active_crop_rect()
    except Exception:
        crop = None
    if (isinstance(source, (str, Path)) and Path(source).is_file()
            and Path(source).suffix.lower() == ".mp4" and trim == (0.0, 0.0) and not crop):
        return _ascii_safe(Path(source), work, label, stem)

    target = work / f"{stem}.mp4"
    try:
        video.save_to(str(target))
    except Exception as error:
        raise backend.TelaError(f"{label}保存成临时文件失败：{error}") from error
    if not target.is_file():
        raise backend.TelaError(f"{label}保存成临时文件失败：没有生成 {target.name}")
    return target


def _audio_to_file(audio, work: Path, stem: str, label: str) -> Path:
    """ComfyUI 的 AUDIO（waveform [B,C,T] + sample_rate）→ 16-bit WAV。"""
    import wave as wav_io

    import numpy as np

    if not isinstance(audio, dict) or audio.get("waveform") is None:
        raise backend.TelaError(f"{label}需要接一个 AUDIO（来自「加载音频」节点），"
                                f"现在接的是 {type(audio).__name__}。")
    waveform = audio["waveform"]
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().cpu().numpy()
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 3:
        if waveform.shape[0] > 1:
            log(f"{label}一次接了 {waveform.shape[0]} 条音轨，只用第 1 条")
        waveform = waveform[0]
    if waveform.ndim == 1:
        waveform = waveform[None, :]
    if waveform.ndim != 2 or waveform.shape[0] == 0 or waveform.shape[1] == 0:
        raise backend.TelaError(f"{label}的波形形状不对：{tuple(waveform.shape)}")
    try:
        sample_rate = int(audio.get("sample_rate") or 44100)
    except (TypeError, ValueError):
        sample_rate = 44100
    if sample_rate <= 0:
        sample_rate = 44100
    if waveform.shape[0] > 2:
        waveform = waveform[:2]                    # 超过立体声只留前两个声道
    if waveform.shape[0] == 1:
        waveform = np.repeat(waveform, 2, axis=0)
    samples = (np.clip(waveform, -1.0, 1.0).T * 32767.0).astype("<i2")   # 交错成 [T, 2]

    target = work / f"{stem}.wav"
    with wav_io.open(str(target), "wb") as sink:
        sink.setnchannels(2)
        sink.setsampwidth(2)
        sink.setframerate(sample_rate)
        sink.writeframes(samples.tobytes())
    return target


def _reference_file(value, text, work: Path, stem: str, label: str, converter):
    """参考视频/音频 → 本地文件。优先用连线的 VIDEO/AUDIO；旧版填的路径仍然认（已弃用）。
    两个都给了就报错，别猜用户想用哪个。"""
    text = (text or "").strip().strip('"')
    if isinstance(value, str):
        # 老 API 提示词里，路径字符串还挂在原来的输入名上
        legacy = value.strip().strip('"')
        if text and text != legacy:
            raise backend.TelaError(f"{label}同时接了输入又填了「{label}路径」，请只保留一个。")
        text, value = legacy, None
    if value is not None and text:
        raise backend.TelaError(f"{label}同时接了输入又填了「{label}路径」，请只保留一个"
                                "（清空路径，或断开连线）。")
    if value is not None:
        return converter(value, work, stem, label)
    if not text:
        return None
    path = Path(text)
    if not path.is_file():
        raise backend.TelaError(f"{label} not found: {path}")
    return _ascii_safe(path, work, label, stem)


def _comfy_progress():
    try:
        from comfy.utils import ProgressBar
        return ProgressBar(100)
    except Exception:
        return None


class DsaiH3TelaRuntime:
    """检查/安装 tela 引擎。点一下就知道装没装、是哪一版。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "操作": (["检查", "安装或更新"], {
                    "tooltip": "检查=只看引擎装没装、是哪一版；安装或更新=重新下载官方最新版。"}),
            },
            "optional": {},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("状态",)
    OUTPUT_TOOLTIPS = ("引擎的状态文字：装没装、版本号、exe 路径。",)
    FUNCTION = "execute"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True
    DESCRIPTION = "检查或安装 tela 引擎。鼠标停在参数上 0.5 秒会显示中文说明。"

    def execute(self, 操作="检查"):
        before = runtime_info()
        if 操作 == "安装或更新" or not before["ok"]:
            # 下载 600 MB 级的引擎，不显示进度就像卡死：接到 ComfyUI 的进度条上
            bar = _runtime_progress_bar()

            def on_progress(received, total):
                if bar is not None and total:
                    bar.update(min(99, int(received * 100 / total)))

            executable = ensure_runtime(force_update=(操作 == "安装或更新"),
                                        progress=on_progress if bar is not None else None)
            if bar is not None:
                bar.update(100)
            after = runtime_info()
            log(f"运行时：{after['message']}　{after['exe']}")
            return (f"{after['message']}　{after['exe']}",)
        log(f"运行时：{before['message']}　{before['exe']}")
        return (f"{before['message']}　{before['exe']}",)


class DsaiH3TelaLoraLoader:
    """一次挂一个 LoRA，输出标准 LoRA 栈：可以一个接一个串起来（加速 + 人物 + 风格…），
    也可以直接接给别的认 LoRA 栈的节点。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "LoRA": ([LORA_NONE] + backend.list_lora_names(), {
                    "tooltip": "要挂的 LoRA 文件（models/loras 里的）。"
                               "选「不挂 LoRA」就只把上游的栈原样传下去。"}),
                "强度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                 "tooltip": "这个 LoRA 的强度。0 = 不生效，1 = 原样，越大效果越重。"}),
            },
            "optional": {
                "LoRA栈": ("LORA_STACK", {
                    "tooltip": "上一个加载器的「LoRA栈」接这里，多个 LoRA 就会串成一条。"}),
            },
        }

    RETURN_TYPES = ("LORA_STACK",)
    RETURN_NAMES = ("LoRA栈",)
    OUTPUT_TOOLTIPS = ("LoRA 栈：接给「dsai H3 Tela 采样器」的 LoRA栈。",)
    FUNCTION = "execute"
    CATEGORY = CATEGORY
    DESCRIPTION = "一次挂一个 LoRA，串成 LoRA 栈。鼠标停在参数上 0.5 秒会显示中文说明。"

    def execute(self, LoRA=LORA_NONE, 强度=1.0, LoRA栈=None):
        stack = backend.lora_stack_items(LoRA栈)
        if LoRA and LoRA != LORA_NONE:
            backend.resolve_lora(LoRA)        # 选了就先确认文件在不在，错了在这个节点报
            # 标准三元组（名字, 模型强度, CLIP 强度）：Comfyroll 之类的节点也能直接接
            stack.append((str(LoRA), float(强度), float(强度)))
            log(f"LoRA 加载器：{LoRA} ×{float(强度):g}（栈里共 {len(stack)} 个）")
        return (stack,)


class DsaiH3TelaSampler:
    """文生视频 / 首尾帧 / 多模态参考 三合一：写提示词就能出带声音的视频。"""

    @classmethod
    def INPUT_TYPES(cls):
        checkpoints = backend.list_models("diffusion_models", ("h3", "minimax"))
        # 这个节点只出视频：image checkpoint 会在加载 19 GB 权重后才报
        # 「image-only checkpoint has no audio stream」，所以直接从下拉里拿掉
        video_checkpoints = [n for n in checkpoints if "image" not in n.lower()]
        if video_checkpoints:
            checkpoints = video_checkpoints
        text_encoders = backend.list_models("text_encoders", ("qwen3vl", "minimax"))
        video_vaes = backend.list_models("vae", ("video_vae",))
        if not video_vaes:
            video_vaes = backend.list_models("vae", ("minimax_h3",))
        # tela 0.5.x（ABI 4）的解码器要 INT8 权重，把这类排前面，免得新人一上手就踩 dtype 报错
        video_vaes = sorted(video_vaes, key=lambda n: (0 if "int8" in n.lower() else 1, n))
        audio_vaes = backend.list_models("vae", ("audio_vae",))
        loras = [LORA_NONE] + backend.list_lora_names()
        try:
            controlnet_names = [n for n in backend.list_models("controlnet", ())
                                if "controlnet" in n.lower() or "h3" in n.lower()]
        except Exception:
            controlnet_names = []
        controlnets = [CONTROLNET_NONE] + controlnet_names

        # 控件顺序不能动：老工作流按位置存值，动了就会全部错位。
        # 每个输入都带一句中文 tooltip：鼠标停在参数上 0.5 秒后由 ComfyUI 原生提示显示。
        required = {
            "模式": (list(MODES), {
                "tooltip": "生成方式：文生视频=只写提示词；首尾帧=要接「首帧」（可选「尾帧」）；"
                           "多模态参考=接参考图/视频/音频。"}),
            "提示词": ("STRING", {"multiline": True, "default": "", "tooltip":
                                 "画面和声音的文字描述。多模态参考时用 <Picture 1>、<Video 1>、"
                                 "<Audio 1> 指代接进来的参考。"}),
            "宽": ("INT", {"default": 832, "min": 64, "max": 4096, "step": 32, "tooltip":
                          "成片宽度（像素），自动按 32 对齐。显存不够先降分辨率。"}),
            "高": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32, "tooltip":
                          "成片高度（像素），自动按 32 对齐。"}),
            "时长秒": ("FLOAT", {"default": 0.92, "min": 0.5, "step": 0.04, "tooltip":
                                "成片时长（秒），自动按 17k+5 帧对齐；不设上限（超长视频靠分窗，"
                                "单窗帧数由「分段数量」控制）。「视频总帧数」>0 或接了线时本项被覆盖。"}),
            "步数": ("INT", {"default": 5, "min": 1, "max": 50, "tooltip":
                            "去噪步数：越多越细也越慢。快速 lcm 配 4~5 步，标准 euler 约 12 步。"}),
            "采样器": (list(SAMPLERS), {
                "tooltip": "快速 lcm：配 4~5 步加速 LoRA 最快；标准 euler：慢但稳；"
                           "流式 piflow：配 pi-H3 专用权重。"}),
            "CFG": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip":
                             "提示词引导强度。分窗时必须是 1.0，一般保持 1.0~3。"}),
            "显存预算": (list(VRAM_BUDGETS), {
                "tooltip": "自动=总显存的 85%（8G 卡峰值≤7G、16G 卡约 13.5G），并留 1GB 给桌面；"
                           "手动选档按档跑，16GB 档会吃满显存。"}),
            "内存上限MB": ("INT", {"default": 0, "min": 0, "max": 262144, "step": 1024, "tooltip":
                                  "引擎最多用多少内存（MB）。0=自动按本机留余量；机器小就填小，比如 12288。"}),
            "声音": (list(AUDIO_MODES), {
                "tooltip": "生成声音=引擎配音；不要声音=无音轨；"
                           "沿用参考原声 forced=锁定唯一一路输入音频（口型按它对齐）："
                           "只要 1 段参考视频或 1 路参考音频，不能同时接。"}),
            "模型": (checkpoints or [""], {
                "tooltip": "H3 视频 checkpoint（models/diffusion_models 里带 ref2va / fl2va 的）。"}),
            "文本编码器": (text_encoders or [""], {
                "tooltip": "文本编码器权重（models/text_encoders），一般是 qwen3vl 32b int8。"}),
            "视频VAE": (video_vaes or [""], {
                "tooltip": "视频解码器权重（models/vae）。tela 0.5.x 要选 int8_convrot 那个。"}),
            "音频VAE": (audio_vaes or [""], {
                "tooltip": "音频解码器权重（models/vae），一般是 fp32 那个。"}),
        }
        # 旧的 LoRA 槽（已弃用，留着是为了老工作流还能跑）。新做法：LoRA 加载器 → LoRA栈。
        for index in (1, 2, 3, 4):
            required.update(_lora_slot(index, loras))
        # 长视频分窗：填「分段数量」，每段多少帧由插件按总帧数自动算（0 = 交给引擎）
        required["分段数量"] = ("INT", {"default": 1, "min": 0, "step": 1, "tooltip":
                                      "把视频分成几段生成：0/1=不分段（交给引擎按显存自动分窗）；"
                                      "2 起=每段帧数按总帧数÷段数算（17k+5 对齐），重叠自动均摊。不设上限。"})
        required["重叠帧数"] = ("INT", {"default": 0, "min": 0, "max": 500, "step": 1, "tooltip":
                                       "相邻两段重叠多少帧；0=自动（每段帧数的 1/4）。必须小于每段帧数。"})
        required["窗口混合"] = (list(WINDOW_BLENDS), {
            "tooltip": "重叠区怎么融合：自动 / 平均 / 固定上一窗 / 热身步进。"})
        required["窗口锚点"] = (list(WINDOW_ROPES), {
            "tooltip": "每窗的位置坐标：本窗坐标快；全局坐标更连贯但更慢。"})
        # 种子放最后：有的前端会额外塞一个“生成后控制”值，放最后才能保证前面参数不错位
        required["种子"] = ("INT", {"default": -1, "min": -1, "max": 2147483647, "tooltip":
                                   "-1 = 每次随机；填固定数字可复现同一个结果。"})

        optional = {
            "首帧": ("IMAGE", {"tooltip": "首尾帧模式用：视频第一帧的画面（接「加载图像」）。"}),
            "尾帧": ("IMAGE", {"tooltip": "首尾帧模式用：视频最后一帧的画面，可不接。"}),
            "参考图1": _image_ref(1),
            "参考图2": _image_ref(2),
            "参考图3": _image_ref(3),
            "参考图4": _image_ref(4),
            "参考图5": _image_ref(5),
            "参考图6": _image_ref(6),
            "参考图7": _image_ref(7),
            "参考图8": _image_ref(8),
            "参考图9": _image_ref(9),
            # 参考视频/音频和参考图一样：接一个连一个（前端脚本按需展开）
            "参考视频1": _video_ref(1),
            "参考视频2": _video_ref(2),
            "参考视频3": _video_ref(3),
            "参考音频1": _audio_ref(1),
            "参考音频2": _audio_ref(2),
            "参考音频3": _audio_ref(3),
            # LoRA 栈：接「dsai H3 Tela LoRA 加载器」，或 Easy-Use / Comfyroll 之类的 LoRA 栈节点
            "LoRA栈": ("LORA_STACK", {
                "tooltip": "接「dsai H3 Tela LoRA 加载器」的 LoRA栈（可串多个），也认别的 LoRA 栈节点。"}),
            # 旧版填路径的框（已弃用，留着是为了老工作流还能跑）
            "参考视频1路径": _video_path(1),
            "参考视频2路径": _video_path(2),
            "参考视频3路径": _video_path(3),
            "参考音频1路径": _audio_path(1),
            "参考音频2路径": _audio_path(2),
            "参考音频3路径": _audio_path(3),
            "模型路径": ("STRING", {"default": "", "tooltip":
                                   "模型不在 ComfyUI 的 models 目录时填绝对路径；填了就优先用它。"}),
            "文本编码器路径": ("STRING", {"default": "", "tooltip":
                                        "文本编码器不在 models 目录时填绝对路径；填了就优先用它。"}),
            "视频VAE路径": ("STRING", {"default": "", "tooltip":
                                      "视频VAE 不在 models 目录时填绝对路径；填了就优先用它。"}),
            "音频VAE路径": ("STRING", {"default": "", "tooltip":
                                      "音频VAE 不在 models 目录时填绝对路径；填了就优先用它。"}),
            # 新控件一律追加在最后，老工作流的 widgets_values 位置才不会错
            "LoRA模式": (list(LORA_MODES), {
                "tooltip": "LoRA栈里所有 LoRA 共用的挂法：分支 branch（推荐）；"
                           "融合 fold 只有 INT8/BF16 基底能用。"}),
            "回读帧数上限": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1, "tooltip":
                                    "读回 ComfyUI 的画面最多多少帧。0 = 全部读回；内存紧时填小，"
                                    "成片 mp4 仍完整保存。"}),
            "加速模式": (list(SPEED_MODES), {
                "tooltip": "标准=静态图（要权重全常驻才生效，流式时 tela 会自己关掉）；激进=再加稀疏注意力；都关=兼容优先。"}),
            "参考剪枝": (list(REF_TOKENS), {
                "tooltip": "参考图/视频的 token 剪枝：codec 用 H.264 丢冗余（要 CodecOPSD LoRA），pcrg 免训练；长参考视频更快。"}),
            "潜空间降噪": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip":
                                    "接了「H3 Latent」才生效：越小越保留原 latent 的画面，越大越重新生成（0.3~0.6 常见）。"}),
            # 新控件一律追加在最后：老工作流的 widgets_values 位置才不会错
            "重制引导": ("BOOLEAN", {"default": False, "tooltip":
                                    "打开后把「参考视频1」当动作硬引导（--remake）：要 viggle_remake 模型、恰好 1 段视频、至少 1 张参考图。"}),
            "视频总帧数": ("INT", {"default": 0, "min": 0, "step": 1, "tooltip":
                                  "接了线或填 >0 就覆盖「时长秒」：成片按这个帧数出（向下取到 17k+5，"
                                  "不超过它）；0=用「时长秒」。"}),
            "钉帧": ("STRING", {"default": "", "tooltip":
                               "每张参考图钉到第几帧，逗号分隔，顺序对应参考图1…N：f0=钉到第0帧，none=不钉。"}),
            "关键帧截止": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip":
                                    "关键帧管到去噪进度的哪个比例（0~1）。0=不传；>0 时不能分窗。"}),
            # ControlNet 通道：模型 + 控制素材（视频或图，二选一）+ 强度/起止
            "ControlNet模型": (controlnets, {"tooltip":
                                            "MiniMax-H3 Fun ControlNet-Union 权重（models/controlnet）。选「不用 ControlNet」就不生效。"}),
            "ControlNet模型路径": ("STRING", {"default": "", "tooltip":
                                             "ControlNet 权重不在 models/controlnet 时填绝对路径；填了就优先用它。"}),
            "ControlNet控制视频": ("VIDEO", {"tooltip": "结构控制用的视频（比如白模/姿态视频），和「ControlNet控制图」二选一。"}),
            "ControlNet控制图": ("IMAGE", {"tooltip": "结构控制用的单张图，和「ControlNet控制视频」二选一。"}),
            "ControlNet强度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "tooltip":
                                        "ControlNet 的控制强度，0 = 不控制，越大越贴控制素材。"}),
            "ControlNet起始": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip":
                                        "从去噪进度的哪个比例开始施加控制（0~1），要 ≤ 结束。"}),
            "ControlNet结束": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip":
                                        "控制到去噪进度的哪个比例为止（0~1），要 ≥ 起始。"}),
            # 参考修饰符 / 参考模块
            "参考图修饰": ("STRING", {"default": "", "tooltip":
                                     "加在每张参考图后面：<尺寸> 或 match 或 max，再加 w<范围>、prompt，用冒号连。"}),
            "参考视频修饰": ("STRING", {"default": "", "tooltip":
                                       "加在每段参考视频后面：<尺寸>、w<范围>、prompt，用冒号连（match/max 只对图有效）。"}),
            "参考模块": ("STRING", {"multiline": True, "default": "", "tooltip":
                                   "每行一个参考模块 <名字或路径>[:强度[:份数]]（引擎 --refmod）。"}),
            # CFG>1 时引擎强制要求负面提示词非空；留空就自动填默认的
            "负面提示词": ("STRING", {"multiline": True, "default": "", "tooltip":
                                     "CFG>1 时引擎要求非空；留空自动填默认负面提示词。"}),
        }
        # 接力输入：接上一个节点出的 H3 潜空间，做二采/续画（引擎给了 --canvas 才用得上）
        optional["H3 Latent"] = ("LATENT", {
            "tooltip": "接 H3 视频潜空间，在它上面继续采样（要 tela 新版引擎支持 latent 画布）："
                       "尺寸和帧数按 latent 走。"})
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "LATENT")
    RETURN_NAMES = ("images", "audio", "mp4", "video_latent")
    OUTPUT_TOOLTIPS = (
        "成片画面：24 帧/秒的 IMAGE 批次，可接预览或 Create Video。",
        "成片声音：AUDIO。",
        "成片 mp4 的完整保存路径。",
        "成片潜空间：H3 视频 latent [1,24,T,H,W]，可接去放大或第二阶段采样。",
    )
    FUNCTION = "execute"
    CATEGORY = CATEGORY
    DESCRIPTION = "文生视频 / 首尾帧 / 多模态参考 三合一：写提示词就能出带声音的视频。鼠标停在参数上 0.5 秒会显示中文说明。"

    def execute(self, 模式, 提示词, 宽, 高, 时长秒, 步数, 采样器, CFG, 种子,
                显存预算, 内存上限MB, 声音, 模型, 文本编码器, 视频VAE, 音频VAE,
                LoRA1=LORA_NONE, LoRA1强度=1.0, LoRA1模式="分支 branch（推荐）",
                LoRA2=LORA_NONE, LoRA2强度=1.0, LoRA2模式="分支 branch（推荐）",
                LoRA3=LORA_NONE, LoRA3强度=1.0, LoRA3模式="分支 branch（推荐）",
                LoRA4=LORA_NONE, LoRA4强度=1.0, LoRA4模式="分支 branch（推荐）",
                分段数量=1, 重叠帧数=0, 窗口混合="自动", 窗口锚点="本窗坐标 local",
                首帧=None, 尾帧=None,
                参考图1=None, 参考图2=None, 参考图3=None,
                参考图4=None, 参考图5=None, 参考图6=None,
                参考图7=None, 参考图8=None, 参考图9=None,
                参考视频1=None, 参考视频2=None, 参考视频3=None,
                参考音频1=None, 参考音频2=None, 参考音频3=None,
                LoRA栈=None,
                参考视频1路径="", 参考视频2路径="", 参考视频3路径="",
                参考音频1路径="", 参考音频2路径="", 参考音频3路径="",
                模型路径="", 文本编码器路径="", 视频VAE路径="", 音频VAE路径="",
                LoRA模式="分支 branch（推荐）", 回读帧数上限=0, 加速模式="标准（静态图，推荐）", 参考剪枝="不剪（默认）",
                潜空间降噪=0.5, H3Latent=None, 重制引导=False, 视频总帧数=0,
                钉帧="", 关键帧截止=0.0,
                ControlNet模型=CONTROLNET_NONE, ControlNet模型路径="",
                ControlNet控制视频=None, ControlNet控制图=None,
                ControlNet强度=1.0, ControlNet起始=0.0, ControlNet结束=1.0,
                参考图修饰="", 参考视频修饰="", 参考模块="", 负面提示词="", **kwargs):
        # 输入口叫「H3 Latent」（带空格），Python 形参不能带空格；ComfyUI 按输入名传关键字参数，
        # 所以用 **kwargs 接住再映射到 H3Latent，否则一接线就 TypeError。
        if H3Latent is None and kwargs.get("H3 Latent") is not None:
            H3Latent = kwargs["H3 Latent"]
        unknown = sorted(key for key in kwargs if key != "H3 Latent")
        if unknown:
            log(f"收到没认出来的参数（已忽略）：{'、'.join(unknown)}")
        work = Path(tempfile.mkdtemp(prefix="dsai_h3_tela_", dir=str(_temp_root())))
        progress = _comfy_progress()
        try:
            # 第一次跑时引擎可能还要下 600 MB：接到同一个进度条上，别让人以为卡死
            executable = ensure_runtime(progress=_download_progress(progress))
            info = read_identity(executable)
            log(f"tela {info[0] if info else '?'}：{executable}")

            short = MODES.get(模式, 模式)
            sampler_name = SAMPLERS.get(采样器, 采样器)
            vram_choice = VRAM_BUDGETS.get(显存预算, 显存预算)
            audio_arg = AUDIO_MODES.get(声音, "generate")
            remake = _as_bool(重制引导)

            width = backend.align_dimension(宽)
            height = backend.align_dimension(高)
            frames = backend.frames_for_seconds(时长秒)

            # 「视频总帧数」：接了（>0）就按它出片，向下取到 17k+5，不超过输入视频的长度
            total_frames = 0
            if 视频总帧数 is not None and str(视频总帧数).strip().lower() not in ("", "none", "null"):
                try:
                    total_frames = int(视频总帧数)
                except (TypeError, ValueError):
                    raise backend.TelaError(f"「视频总帧数」的值看不懂：{视频总帧数!r}（要整数帧数）。")
            if total_frames > 0:
                frames = backend.frames_from_total(total_frames)
                log(f"按「视频总帧数」{total_frames} 帧出片 → 实际 {frames} 帧"
                    f"（{backend.seconds_for_frames(frames):.2f} 秒，引擎只认 17k+5 帧）；"
                    f"「时长秒」{时长秒} 被它覆盖，不生效。")

            # 接了 H3 Latent：尺寸/帧数一律按 latent 走，用 --canvas 在它上面继续采样
            latent_canvas = None
            if H3Latent is not None:
                if not backend.supports_latent_canvas(executable):
                    raise backend.TelaError(
                        "接了 H3 Latent，但这条 tela 引擎还不支持「用潜空间当画布」"
                        "（0.5.18 及更早的正式版都还不支持，要等上游 tela 发布带 read_latent_canvas 的版本）。"
                        "本插件的这段代码已经就绪：引擎更新后同一个节点直接可用，不用改工作流。"
                        "现在想继续画就用「首帧 / 参考图」接画面，或者等引擎更新。")
                latent_canvas = _write_latent_canvas(H3Latent, work, float(潜空间降噪))
                width, height, frames = latent_canvas["width"], latent_canvas["height"], latent_canvas["frames"]
                if (width, height, frames) != (backend.align_dimension(宽), backend.align_dimension(高),
                                               backend.frames_for_seconds(时长秒)):
                    log(f"接了 H3 Latent：按 latent 的 {width}x{height}、{frames} 帧继续采样"
                        f"（宽/高/时长按 latent 走，降噪 {latent_canvas['denoise']:.2f}）")
            if latent_canvas is not None and total_frames > 0:
                log("同时接了「视频总帧数」和「H3 Latent」：帧数按 H3 Latent 走，「视频总帧数」不生效。")

            pictures = []
            for index, image in enumerate(
                    (参考图1, 参考图2, 参考图3, 参考图4, 参考图5,
                     参考图6, 参考图7, 参考图8, 参考图9), start=1):
                if image is None:
                    continue
                pictures.append(_save_image(image, work / f"picture_{index}.png", f"参考图{index}"))
            first = _save_image(首帧, work / "first.png", "首帧") if 首帧 is not None else None
            last = _save_image(尾帧, work / "last.png", "尾帧") if 尾帧 is not None else None

            guides = []
            for index, (video, text) in enumerate(
                    ((参考视频1, 参考视频1路径), (参考视频2, 参考视频2路径), (参考视频3, 参考视频3路径)),
                    start=1):
                path = _reference_file(video, text, work, f"video_{index}", f"参考视频{index}",
                                       _video_to_file)
                if path is not None:
                    guides.append(path)

            ref_audios = []
            for index, (audio, text) in enumerate(
                    ((参考音频1, 参考音频1路径), (参考音频2, 参考音频2路径), (参考音频3, 参考音频3路径)),
                    start=1):
                path = _reference_file(audio, text, work, f"audio_{index}", f"参考音频{index}",
                                       _audio_to_file)
                if path is not None:
                    ref_audios.append(path)

            # 组合错了先在这里说清楚，别等 tela 报一句难懂的 inputs: ...
            backend.validate_mode_inputs(short, pictures=pictures, guides=guides, ref_audios=ref_audios,
                                         first_frame=first, last_frame=last)
            if audio_arg == "forced":
                backend.validate_forced_audio(guides, ref_audios)
            if short == "Ref2VA" and not (pictures or guides or ref_audios):
                log("多模态参考没接任何参考 → 按文生视频（T2VA）跑")

            # 重制引导：引擎能力、模式、画布互斥先在本地说清楚（模型/素材组合等权重解析完再校验）
            if remake:
                if not backend.supports_remake(executable):
                    raise backend.TelaError(
                        "这条 tela 引擎不支持「重制引导」（render 帮助里没有 --remake，0.6.1 起才有）。"
                        "先用「dsai H3 Tela 引擎检测」把引擎装/更新到 0.6.1 或更新，或关掉「重制引导」。")
                if short != "Ref2VA":
                    raise backend.TelaError(
                        f"重制引导要把「模式」选成「多模态参考（Ref2VA）」，现在是「{模式}」。")
                if latent_canvas is not None:
                    raise backend.TelaError(
                        "重制引导不能和「H3 Latent」画布一起用（引擎会直接拒）：把 H3 Latent 的线拔掉。")

            # 参考修饰符 / 参考模块：先解析出来，后面的校验和拼命令都要用
            picture_mods = ""
            guide_mods = ""
            refmods = []
            if (参考图修饰 or "").strip() or (参考视频修饰 or "").strip():
                if not backend.supports_ref_modifiers(executable):
                    raise backend.TelaError(
                        "这条 tela 引擎不支持参考修饰符（render 帮助里没有 :prompt / :match 这类写法，0.6.1 起才有）。"
                        "先更新引擎，或清空「参考图修饰 / 参考视频修饰」。")
                if pictures:
                    picture_mods = backend.normalize_ref_modifiers(参考图修饰 or "", kind="image")
                elif (参考图修饰 or "").strip():
                    log("填了「参考图修饰」但没接参考图：不生效。")
                if guides:
                    guide_mods = backend.normalize_ref_modifiers(参考视频修饰 or "", kind="video")
                elif (参考视频修饰 or "").strip():
                    log("填了「参考视频修饰」但没接参考视频：不生效。")
            if (参考模块 or "").strip():
                if not backend.supports_refmod(executable):
                    raise backend.TelaError(
                        "这条 tela 引擎不支持参考模块（render 帮助里没有 --refmod，0.6.1 起才有）。"
                        "先更新引擎，或清空「参考模块」。")
                refmods = backend.parse_refmods(参考模块)
                if short != "Ref2VA":
                    log(f"「参考模块」接在「{模式}」下：引擎没明说能不能用，"
                        "报参考相关的错就改成「多模态参考（Ref2VA）」。")

            # 上次没退干净的 tela 会占着十几 GB 显存和内存：先提醒，再看还剩多少
            leftovers = backend.other_tela_processes()
            if leftovers:
                log(f"检测到 {len(leftovers)} 个已经在跑的 tela 进程（{'、'.join(leftovers)}）："
                    "多半是上次没退干净的任务，会占着显存和内存。"
                    "如果这次报显存或内存不足，先在任务管理器里把它结束掉。")
            # 先看这台机器还有多少显存/内存，按预算跑，别把电脑拖死
            backend.free_comfy_memory()
            time.sleep(0.5)                  # 卸载模型要一点时间，等显存数字落定再读
            plan = backend.plan_memory(vram_choice, 内存上限MB)
            log("资源预算：" + backend.describe_plan(plan))
            if plan["gpu_free_mb"] and plan["gpu_free_mb"] < 6144:
                raise backend.TelaError(
                    f"空闲显存只有 {plan['gpu_free_mb'] / 1024:.1f} GB，tela 最低也要 6GB 左右，"
                    "现在开跑大概率显存不足。"
                    + ("上面那些残留的 tela 进程很可能就是它占的。" if leftovers else "")
                    + "请先关掉占显卡的程序（浏览器、游戏、其他生成工具），或等上一个任务结束。")

            # 重制引导（--remake，或老引擎的 --guide）的输出不能比引导视频短；
            # 0.5.x 的参考视频走 --ref，只是参考，不再缩短输出
            hard_guide = remake or backend.uses_guide(executable, guides)
            if guides and hard_guide:
                guide_frames = min(backend.video_frames(g) for g in guides)
                if guide_frames > 0 and frames > guide_frames:
                    fixed = backend.frames_at_most(guide_frames)
                    if fixed <= 0:
                        raise backend.TelaError(
                            f"Guide video has only {guide_frames} frames; tela needs at least 22."
                            + ("（重制引导的引导视频至少要 22 帧，换一段更长的）" if remake else ""))
                    log(f"参考视频只有 {guide_frames} 帧 → 时长自动改成 {fixed} 帧"
                        f"（{backend.seconds_for_frames(fixed):.2f} 秒）")
                    frames = fixed

            # 分段数量 → 每段帧数/重叠帧数（要等 frames 定下来才算，参考视频可能改写 frames）
            window_frames, window_overlap, window_blend, window_rope = backend.window_plan(
                frames, int(分段数量), int(重叠帧数),
                WINDOW_BLENDS.get(窗口混合, "auto"), WINDOW_ROPES.get(窗口锚点, "local"))
            backend.validate_window(float(CFG), window_frames, window_overlap)
            ref_mode = REF_TOKENS.get(参考剪枝, "full")
            if ref_mode == "codec" and window_frames > 0:
                raise backend.TelaError(
                    "参考剪枝 codec 不能和分窗一起用（tela 会直接拒）：把「分段数量」改成 1 再跑，"
                        "或把参考剪枝改成 pcrg（免训练）或「不剪」。")
            # ControlNet 和参考剪枝互斥（引擎会直接拒）：放在找 CodecOPSD LoRA 之前先说清楚，
            # 免得先让人去下载 LoRA、装好以后才撞上「ControlNet 不支持 codec」
            cn_selected = (ControlNet模型 not in (None, "", CONTROLNET_NONE)) \
                or bool((ControlNet模型路径 or "").strip())
            if cn_selected and ref_mode in ("pcrg", "codec"):
                raise backend.TelaError(
                    f"ControlNet 不支持参考剪枝 {ref_mode}（引擎会直接拒）："
                    "把「参考剪枝」改回「不剪（默认）」，或把「ControlNet模型」改成「不用 ControlNet」。")

            weights = dict(
                checkpoint=backend.resolve_weight("diffusion_models", 模型, 模型路径),
                text_encoder=backend.resolve_weight("text_encoders", 文本编码器, 文本编码器路径),
                video_vae=backend.resolve_weight("vae", 视频VAE, 视频VAE路径),
                audio_vae=backend.resolve_weight("vae", 音频VAE, 音频VAE路径),
            )
            backend.validate_checkpoint_for_video(weights["checkpoint"], short)
            if remake:
                backend.validate_remake(weights["checkpoint"], pictures=pictures, guides=guides,
                                         frames=frames, refmods=refmods)

            # LoRA：旧槽位（已弃用，老工作流还在用）+ 别的加载节点接进来的 LoRA 栈，一起挂
            requested = []
            for slot, name, strength, mode_choice in (
                    ("LoRA1", LoRA1, LoRA1强度, LoRA1模式),
                    ("LoRA2", LoRA2, LoRA2强度, LoRA2模式),
                    ("LoRA3", LoRA3, LoRA3强度, LoRA3模式),
                    ("LoRA4", LoRA4, LoRA4强度, LoRA4模式)):
                if not name or name == LORA_NONE:
                    continue
                kind = LORA_MODES.get(mode_choice)
                if kind is None:
                    raise backend.TelaError(
                        f"{slot} 的模式「{mode_choice}」这个插件不支持"
                        "（ref 需要 CodecOPSD LoRA 和 --ref-tokens codec），请改成「分支 branch」。")
                requested.append((backend.resolve_weight("loras", name, ""), float(strength), kind))
            requested.extend(backend.lora_stack_entries(LoRA栈, LORA_MODES.get(LoRA模式, "branch")))
            if ref_mode == "codec":
                codec_lora = backend.find_codecopsd_lora()
                if codec_lora is None:
                    raise backend.TelaError(
                        "选了 codec 参考剪枝，但 models/loras 里没有 CodecOPSD 的 LoRA。"
                        "下载 codecopsd_minimax_h3_ref2va.safetensors 放到 models/loras 再来："
                        "https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA")
                # 用户可能已经把这个 LoRA 放在普通 LoRA 槽里（fold/branch）。同一个文件只能挂一次，
                # 而去重是先到先得：留着槽里那条，插件补的 :ref 会被顶掉，引擎就报「缺 :ref LoRA」。
                # 所以把它从槽里摘出来，改成 :ref 挂法（强度沿用用户填的）。
                same = [entry for entry in requested if Path(entry[0]) == codec_lora]
                if same:
                    requested = [entry for entry in requested if Path(entry[0]) != codec_lora]
                    strength = same[0][1]
                    log(f"参考剪枝 codec：{codec_lora.name} 原来在 LoRA 槽里按「{same[0][2]}」挂，"
                        f"现在改成 :ref（强度 {strength:g}）；这个 LoRA 不用再单独放槽里。")
                else:
                    strength = 1.0
                requested.append((codec_lora, float(strength), "ref"))
                log("参考剪枝：codec（挂 " + codec_lora.name + " :ref）")
            elif ref_mode == "pcrg":
                if len(guides) >= 2:
                    raise backend.TelaError(
                        "pcrg 参考剪枝最多只能配 1 段参考视频（tela 对 >=2 段会拒）；"
                        "改「不剪」或 codec。")
                if not guides and not pictures:
                    log("参考剪枝 pcrg：这次没有参考图/参考视频，等于不生效")
            loras = backend.merge_loras(requested)
            dropped = len(requested) - len(loras)
            if dropped > 0:
                log(f"LoRA 有 {dropped} 个是重复文件或强度 0，已跳过")
            backend.validate_loras(weights["checkpoint"], loras, ref_mode)
            if loras:
                log(f"LoRA 共 {len(loras)} 个：" + "，".join(
                    f"{path.name} ×{strength:g}（{kind}）" for path, strength, kind in loras))

            # 读回画面要占内存：开跑前算一遍，超了就别等渲染完才失败
            read_limit = max(0, int(回读帧数上限))
            read_frames = min(frames, read_limit) if read_limit else frames
            need_mb = backend.readback_memory_mb(width, height, read_frames)
            budget_mb = backend.readback_budget_mb(plan)
            if need_mb > budget_mb:
                raise backend.TelaError(
                    f"把成片读回 ComfyUI 需要约 {need_mb / 1024:.1f} GB 内存"
                    f"（{read_frames} 帧 {width}x{height}），超过了本机留给这一步的 {budget_mb / 1024:.1f} GB。"
                    "请缩短「时长秒」、降低分辨率，或在「回读帧数上限」里填一个较小的帧数"
                    "（成片 mp4 仍会完整保存，只是不把全部画面读进内存）。")
            if need_mb >= 1024:
                log(f"读回成片预计占 {need_mb / 1024:.1f} GB 内存（{read_frames} 帧）")

            # 加速：cuda-graph 静态图（bit-exact）；spark 稀疏注意力（0.5.x 接受但 help 里不列）
            speed_mode = SPEED_MODES.get(加速模式, "graph")
            speed_flags = backend.accel_flags(speed_mode, backend.cached_help(executable))
            if speed_flags:
                log("加速参数：" + " ".join(speed_flags))

            output = work / "tela_render.mp4"
            # Windows 命令行是 ANSI 编码（中文系统是 CP936），tela 却按 UTF-8 读 argv：
            # 中文提示词直接放命令行会被读成乱码（实测「苹果和叉子」变成了别的画面）。
            # 写成 UTF-8 文件用 --prompt @文件 传，tela 从文件读的是原始字节。
            prompt_arg = 提示词
            prompt_file = work / "prompt.txt"
            try:
                prompt_file.write_text(提示词, encoding="utf-8", newline="\n")
                if str(prompt_file).isascii():
                    prompt_arg = "@" + str(prompt_file)
                else:
                    log("临时目录不是纯英文路径，提示词只能直接放命令行；tela 读不了中文提示词时，"
                        "把系统临时目录指到纯英文路径。")
            except OSError as error:
                log(f"写提示词文件失败（{error}），改走命令行传提示词。")
            # CFG>1 时引擎强制要求非空的负面提示词（--cfg > 1.0 requires a non-empty --prompt-neg）
            prompt_neg = str(负面提示词 or "").strip()
            if float(CFG) > 1.0 and not prompt_neg:
                prompt_neg = DEFAULT_NEGATIVE_PROMPT
                log("CFG>1 时引擎要求非空的负面提示词：已自动填默认负面提示词，"
                    "想自己控制就填「负面提示词」。")
            # 负面提示词同理：中文不能直接放命令行（tela 按 UTF-8 读 argv），也写成 @文件 传。
            # 引擎帮助原文：--prompt-neg <text|@file>
            prompt_neg_arg = prompt_neg
            if prompt_neg:
                neg_file = work / "prompt_neg.txt"
                try:
                    neg_file.write_text(prompt_neg, encoding="utf-8", newline="\n")
                    if str(neg_file).isascii():
                        prompt_neg_arg = "@" + str(neg_file)
                    else:
                        log("临时目录不是纯英文路径，负面提示词只能直接放命令行；tela 读不了中文时，"
                            "把系统临时目录指到纯英文路径。")
                except OSError as error:
                    log(f"写负面提示词文件失败（{error}），改走命令行传负面提示词。")
            if remake:
                # 引擎没有明说这些能不能和 --remake 一起用：插件不拦，只提醒，出错时知道先关哪个
                if audio_arg == "forced":
                    log("重制引导 + 沿用参考原声：引擎只保证引导视频自带音轨时能用，"
                        "报声音相关的错就把「声音」改成「生成声音」。")
                if ref_mode != "full":
                    log(f"重制引导 + 参考剪枝 {ref_mode}：引擎没明说能不能一起用，报参考相关的错就改回「不剪」。")
                if loras:
                    log("重制引导用的是 viggle_remake 基底：LoRA 是给 ref2va/fl2va 做的，"
                        "引擎没明说能不能挂，出图不对就先摘掉 LoRA。")
                if window_frames > 0:
                    log("重制引导 + 分窗：引擎没明说能不能一起用，报窗口相关的错就把「分段数量」改成 1。")
            # 钉帧：每张参考图钉到成片某一帧（引擎 --pins），配「关键帧截止」（--keyframe-until）
            pins_text = ""
            if 钉帧 is not None and str(钉帧).strip():
                if not backend.supports_pins(executable):
                    raise backend.TelaError(
                        "这条 tela 引擎不支持「钉帧」（render 帮助里没有 --pins，0.6.1 起才有）。"
                        "先用「dsai H3 Tela 引擎检测」把引擎装/更新到 0.6.1 或更新，或清空「钉帧」。")
                pins = backend.parse_pins(钉帧, len(pictures), first_frame=first)
                if pins is not None:
                    beyond = [p for p in pins if p is not None and p >= frames]
                    if beyond:
                        # 引擎是硬错误（pin N must be in [0, 帧数)），等权重加载完才报不如现在就拦下；
                        # 提示按帧数真正的来源给：视频总帧数 / 引导视频长度 / 时长秒
                        source = ("「视频总帧数」" if total_frames > 0 else
                                  "引导视频的长度" if hard_guide and guides else "「时长秒」")
                        raise backend.TelaError(
                            f"钉帧帧号 {beyond} 不小于成片帧数 {frames}（引擎会直接拒：pin N must be in [0, {frames})）："
                            f"把帧号改小，或把{source}调大。")
                    pins_text = backend.format_pins(pins)
            keyframe_until = 0.0
            if 关键帧截止 is not None and str(关键帧截止).strip().lower() not in ("", "none", "null"):
                keyframe_until = backend.validate_keyframe_until(关键帧截止)
                if keyframe_until > 0:
                    if not backend.supports_keyframe_until(executable):
                        raise backend.TelaError(
                            "这条 tela 引擎不支持「关键帧截止」（render 帮助里没有 --keyframe-until）。")
                    if window_frames > 0:
                        raise backend.TelaError(
                            "「关键帧截止」>0 不能和分窗一起用（引擎会直接拒）："
                            "把「分段数量」改成 1，或把「关键帧截止」改回 0。")
                    if not pins_text:
                        log("「关键帧截止」>0 但没填「钉帧」：没有关键帧时它不生效。")
            if remake and pins_text:
                # 不管有没有填「关键帧截止」：钉帧和重制引导同时开时，引擎没明说能不能一起用
                log("钉帧 + 重制引导：引擎没明说两者能不能一起用，报关键帧相关的错就先把「钉帧」清空。")
            # ControlNet 通道：--controlnet <file[:strength[:start[:end]]]> + --control <image|video>
            controlnet_arg = ""
            control_arg = ""
            cn_chosen = "" if ControlNet模型 in (None, "", CONTROLNET_NONE) else str(ControlNet模型)
            cn_override = (ControlNet模型路径 or "").strip()
            if cn_chosen or cn_override:
                cn_path = backend.resolve_weight("controlnet", cn_chosen, cn_override)
                controlnet_arg = backend.format_controlnet(cn_path, ControlNet强度, ControlNet起始, ControlNet结束)
            if ControlNet控制视频 is not None and ControlNet控制图 is not None:
                raise backend.TelaError(
                    "ControlNet 的控制素材只能给一个：「ControlNet控制视频」和「ControlNet控制图」不能同时接。")
            control_file = None
            if ControlNet控制视频 is not None:
                control_file = _video_to_file(ControlNet控制视频, work, "control_video", "ControlNet控制视频")
            elif ControlNet控制图 is not None:
                control_file = _save_image(ControlNet控制图, work / "control_image.png", "ControlNet控制图")
            if controlnet_arg or control_file is not None:
                if not backend.supports_controlnet(executable):
                    raise backend.TelaError(
                        "这条 tela 引擎不支持 ControlNet（render 帮助里没有 --controlnet / --control）。"
                        "先用「dsai H3 Tela 引擎检测」把引擎装/更新到 0.6.1 或更新，或关掉 ControlNet。")
                if not controlnet_arg:
                    raise backend.TelaError(
                        "接了 ControlNet 的控制素材，但没选 ControlNet 模型（引擎：--control needs --controlnet <file>）。")
                if control_file is None:
                    raise backend.TelaError(
                        "选了 ControlNet 模型，但没接控制素材：把白模/姿态视频接到「ControlNet控制视频」，"
                        "或接一张图到「ControlNet控制图」。")
                if latent_canvas is not None:
                    raise backend.TelaError(
                        "ControlNet 不能和「H3 Latent」画布一起用（引擎会直接拒）：把 H3 Latent 的线拔掉。")
                if window_frames > 0:
                    raise backend.TelaError(
                        "ControlNet 不支持分窗（引擎会直接拒）：把「分段数量」改成 1；"
                        "引擎自己判定需要分窗时也会拒，那时降低分辨率或时长、或调高显存预算。")
                if ref_mode == "pcrg":
                    raise backend.TelaError(
                        "ControlNet 不支持参考剪枝 pcrg（引擎会直接拒）：把「参考剪枝」改回「不剪（默认）」。")
                if ref_mode == "codec":
                    raise backend.TelaError(
                        "ControlNet 不支持 CodecOPSD 的 :ref LoRA（引擎会直接拒）：把「参考剪枝」改回「不剪（默认）」。")
                backend.validate_controlnet_checkpoint(weights["checkpoint"])
                if "pruned" not in weights["checkpoint"].name.lower():
                    log(f"引擎要求 ControlNet 配 pruned 的 H3 模型（adaln_t_table 要对得上），"
                        f"现在选的 {weights['checkpoint'].name} 名字里没有 pruned，出错就换模型。")
                if "controlnet" not in cn_path.name.lower():
                    log(f"ControlNet 权重 {cn_path.name} 名字里没有 controlnet：引擎只认 MiniMax-H3 Fun ControlNet-Union 的 pruned 文件。")
                if remake or pins_text:
                    log("ControlNet + 重制引导/钉帧：引擎没明说能不能一起用，报控制相关的错就先关掉其中一个。")
                if backend.native_available(executable) and not _force_cli():
                    log("引擎的原生接口结构里没有 control 输入，ControlNet 可能只能走命令行；"
                        "报错就设环境变量 H3_TELA_CLI=1 再跑。")
                control_arg = str(control_file)
            # 带 prompt 修饰（只进提示词编码器、跳过 VAE latent）的参考，和几个模式的冲突
            picture_prompt = "prompt" in picture_mods.split(":")
            guide_prompt = "prompt" in guide_mods.split(":")
            if picture_prompt or guide_prompt:
                if remake:
                    raise backend.TelaError(
                        "重制引导要求每张参考都有 VAE latent：带 prompt 修饰的参考会被引擎拒。"
                        "把「参考图修饰 / 参考视频修饰」里的 prompt 去掉，或关掉「重制引导」。")
                if guide_prompt and ref_mode == "pcrg":
                    raise backend.TelaError(
                        "参考剪枝 pcrg 要读第一段引导视频的 VAE latent：这段视频不能带 prompt 修饰。"
                        "去掉「参考视频修饰」里的 prompt，或把「参考剪枝」改回「不剪（默认）」。")
                if guide_prompt and audio_arg == "forced" and guides:
                    raise backend.TelaError(
                        "沿用参考原声需要引导视频带声音：带 prompt 修饰的引导视频没有 VAE 音轨，引擎会拒。"
                        "去掉「参考视频修饰」里的 prompt，或把「声音」改成「生成声音」。")
                if picture_prompt and pins_text:
                    log("带 prompt 修饰的参考图被钉帧时，引擎会把它当成 VAE 关键帧（不再是「只进提示词」）。")
            args = backend.build_command(
                executable=executable, prompt=prompt_arg, mode=short,
                width=width, height=height, frames=frames, steps=int(步数),
                seed=int(种子), sampler=sampler_name, cfg=float(CFG),
                audio=audio_arg, vram_budget=plan["vram"], output=output, lora=loras,
                pictures=pictures, guides=guides, ref_audios=ref_audios,
                first_frame=first, last_frame=last,
                window_frames=window_frames, window_overlap=window_overlap,
                window_blend=window_blend, window_rope=window_rope, speed_flags=speed_flags,
                ref_tokens=ref_mode, remake=remake,
                pins=pins_text, keyframe_until=keyframe_until,
                controlnet=controlnet_arg, control=control_arg,
                picture_mods=picture_mods, guide_mods=guide_mods, refmods=refmods,
                prompt_neg=prompt_neg_arg, **weights,
            )
            if latent_canvas is not None:
                args.extend(["--canvas", str(latent_canvas["path"]),
                             "--denoise", f"{latent_canvas['denoise']:g}"])
            if window_frames > 0:
                count = backend.segment_count(frames, window_frames, window_overlap)
                log(f"长视频分窗：分成约 {count} 段，每段 {window_frames} 帧、重叠 {window_overlap} 帧，"
                    f"混合 {window_blend}，锚点 {window_rope}")
            log("命令：" + " ".join(f'"{a}"' if " " in a else a for a in args))
            state = {"pct": 0, "ticks": 0}
            latent_result = None
            use_native = backend.native_available(executable) and not _force_cli()
            if use_native and (picture_mods or guide_mods):
                log("参考修饰符（:match / :max / :w… / :prompt）只有命令行模式能传给引擎："
                    "这次走命令行，video_latent 会是空的。")
                use_native = False
            if use_native:
                probe_ok, probe_why = backend.native_probe(executable, env=plan["env"])
                if not probe_ok:
                    log(f"原生接口用不了（{probe_why}），改走命令行模式：这次的 video_latent 会是空的。")
                    use_native = False
            engine_abi = info[1] if info else 0
            if use_native and engine_abi < 5 and len(ref_audios) > 1:
                # abi v4 的输入结构只有一轨音频，多段参考音频只能交给 CLI（这次的潜空间就拿不到）
                log("引擎原生接口是 abi v4，多段参考音频只能走命令行模式；"
                    "这次的 video_latent 会是空的，更新引擎（abi v5）后两者都能用。")
                use_native = False

            def tick():
                backend.raise_if_interrupted()      # 用户点取消就抛异常，run_tela 会杀掉 tela
                state["ticks"] += 1
                if progress is not None and state["ticks"] % 4 == 0 and state["pct"] < 90:
                    state["pct"] += 1
                    progress.update(state["pct"])

            def tick_native(info: dict):
                """原生接口会报真实阶段/步数，进度条比按时间估的准。"""
                backend.raise_if_interrupted()
                if progress is not None:
                    steps = int(info.get("steps") or 0)
                    step = int(info.get("step") or 0)
                    stage = info.get("stage")
                    if steps > 0 and stage in ("sample", "step", "block"):
                        pct = 5 + int(85 * min(step + 1, steps) / steps)
                    elif stage == "decode":
                        pct = 92
                    else:
                        pct = max(3, state["pct"])
                    if pct > state["pct"]:
                        state["pct"] = pct
                        progress.update(pct)

            if use_native:
                try:
                    result = backend.render_via_abi(
                        executable=executable, args=args, prompt=提示词,
                        width=width, height=height, frames=frames, seed=int(种子), cfg=float(CFG),
                        output=output, log_path=work / "tela.log", env=plan["env"],
                        progress=tick_native, read_limit=read_limit, work=work,
                        prompt_neg=prompt_neg)
                except BaseException as error:
                    kept = None
                    try:
                        kept = _keep_render(output)
                        if kept:
                            log(f"渲染中途出错，但成片已保存：{kept}")
                    except Exception:
                        pass
                    if kept and isinstance(error, backend.TelaError):
                        raise backend.TelaError(f"{error}（成片已经保存：{kept}）") from error
                    raise
                import numpy as _np
                import torch as _torch
                images = _torch.from_numpy(_np.ascontiguousarray(result["images"]))
                sound = result["audio"]
                audio = {"waveform": _torch.from_numpy(_np.ascontiguousarray(sound["waveform"])),
                         "sample_rate": int(sound["sample_rate"])}
                if result.get("latent") is not None:
                    latent_result = {"samples": _torch.from_numpy(
                        _np.ascontiguousarray(result["latent"])).unsqueeze(0).float()}
                if progress:
                    progress.update(95)
            else:
                backend.run_tela(args, work / "tela.log", progress=tick, env=plan["env"])
                if progress:
                    progress.update(95)

                def read_tick():
                    backend.raise_if_interrupted()      # 读回也要能取消
                    if progress is not None and state["pct"] < 99:
                        state["pct"] += 1
                        progress.update(state["pct"])

                try:
                    images, audio = backend.read_mp4(output, max_frames=read_limit, progress=read_tick)
                except BaseException as error:
                    # 渲染已经跑完了，读回失败/被取消也别把成片弄丢
                    kept = None
                    try:
                        kept = _keep_render(output)
                        if kept:
                            log(f"读回成片失败，但成片已保存：{kept}")
                    except Exception:
                        pass
                    if kept and isinstance(error, backend.TelaError):
                        raise backend.TelaError(f"{error}（成片已经保存：{kept}）") from error
                    raise
                log("这条引擎走的是命令行模式，拿不到潜空间输出（video_latent 为空）")
            if progress:
                progress.update(99)
            saved = _keep_render(output)
            log(f"成片：{saved}")
            return (images, audio, str(saved), latent_result)
        finally:
            shutil.rmtree(work, ignore_errors=True)


NODE_CLASS_MAPPINGS = {
    "DsaiH3TelaRuntime": DsaiH3TelaRuntime,
    "DsaiH3TelaLoraLoader": DsaiH3TelaLoraLoader,
    "DsaiH3TelaSampler": DsaiH3TelaSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DsaiH3TelaRuntime": "dsai H3 Tela 引擎检测 🐒",
    "DsaiH3TelaLoraLoader": "dsai H3 Tela LoRA 加载器 🐒",
    "DsaiH3TelaSampler": "dsai H3 Tela 采样器 🐒",
}


# ---------------------------------------------------------------------------
# 空值兜底
# 批处理工具（lumi batcher 之类）会把「没填的参数」写成空字符串再提交，ComfyUI 校验时
# 发现空字符串不在下拉选项里（Value not in list），就把整张工作流拒掉。
# 这里在校验之前，只把本插件三个节点的「空值」补成默认值：
#   · 下拉框 / 数字框：None、空串、纯空白、批处理写的 none/null/undefined → 默认值
#   · 单行文本框（路径）：同上 → 默认值；多行提示词：只有 None 才补
#   · 连线型输入（图片/视频/音频/LoRA栈）：空值直接删掉，按没接线处理
# 非空的非法值、别的节点、连线的值一律不动，让 ComfyUI 照常报清楚的错。
# ---------------------------------------------------------------------------
_EMPTY_WORDS = {"", "none", "null", "undefined", "nan"}


def _is_blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _EMPTY_WORDS
    return False


def _default_of(options: dict):
    return options.get("default") if isinstance(options, dict) else None


def sanitize_node_inputs(inputs: dict, spec: dict) -> list[str]:
    """把 inputs 里的空值补成 spec（INPUT_TYPES 的结果）里的默认值。
    原地修改 inputs，返回每处改动的说明（给日志用）。"""
    changes = []
    for section in ("required", "optional"):
        for name, info in (spec.get(section) or {}).items():
            if name not in inputs:
                continue                      # 没传的键不补：参考输入本来就不该出现
            value = inputs[name]
            if isinstance(value, list):
                continue                      # 连线输入：[节点号, 输出序号]
            kind = info[0] if isinstance(info, (list, tuple)) and info else None
            options = info[1] if isinstance(info, (list, tuple)) and len(info) > 1 else {}
            if not isinstance(options, dict):
                options = {}

            if isinstance(kind, (list, tuple)):              # 下拉框
                if not kind or not _is_blank(value):
                    continue
                replacement = _default_of(options)
                if replacement not in kind:
                    replacement = kind[0]
                if replacement == value:
                    continue                  # 下拉框里本来就有空选项（模型列表为空时）
                inputs[name] = replacement
                changes.append(f"「{name}」是空值 → 用默认「{replacement}」")
            elif kind in ("INT", "FLOAT"):
                if not _is_blank(value):
                    continue
                replacement = _default_of(options)
                if replacement is None:
                    continue
                inputs[name] = replacement
                changes.append(f"「{name}」是空值 → 用默认 {replacement}")
            elif kind == "STRING":
                blank = value is None or (not options.get("multiline") and _is_blank(value))
                if not blank:
                    continue
                replacement = _default_of(options)
                inputs[name] = "" if replacement is None else replacement
                changes.append(f"「{name}」是空值 → 用默认「{inputs[name]}」")
            elif kind == "BOOLEAN":
                # 开关：批处理工具会写成字符串（"true"/"false"/"0"），空值按默认
                if isinstance(value, str):
                    text = value.strip().lower()
                    if text in ("true", "1", "yes", "on", "是", "开"):
                        inputs[name] = True
                        changes.append(f"「{name}」是字符串 {value!r} → 按开处理")
                    elif _is_blank(value) or text in ("false", "0", "no", "off", "否", "关"):
                        inputs[name] = False
                        changes.append(f"「{name}」是字符串 {value!r} → 按关处理")
                elif _is_blank(value):
                    inputs[name] = bool(_default_of(options))
                    changes.append(f"「{name}」是空值 → 用默认 {inputs[name]}")
            elif _is_blank(value):                           # 连线型输入的空值
                del inputs[name]
                changes.append(f"「{name}」是空值 → 按没接线处理")
    return changes


def sanitize_prompt(json_data):
    """on_prompt 钩子：校验前把本插件节点的空值补成默认值。必须原样返回 json_data。"""
    try:
        prompt = json_data.get("prompt") if isinstance(json_data, dict) else None
        if not isinstance(prompt, dict):
            return json_data
        for node_id, node in prompt.items():
            if not isinstance(node, dict):
                continue
            node_class = node.get("class_type")
            if node_class not in NODE_CLASS_MAPPINGS:
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                continue
            for message in sanitize_node_inputs(inputs, NODE_CLASS_MAPPINGS[node_class].INPUT_TYPES()):
                log(f"节点 {node_id}（{node_class}）：{message}")
    except Exception as error:                # 兜底本身不能把提交搞崩
        log(f"空值兜底没生效（不影响原来的报错）：{error}")
    return json_data


def _register_prompt_sanitizer() -> None:
    """注册 on_prompt 钩子。任何一步失败都只记日志：绝不能因为兜底功能让节点加载不出来。"""
    try:
        from server import PromptServer
        instance = getattr(PromptServer, "instance", None)
        if instance is None:
            return                           # 没有 ComfyUI 服务器（单测、单独导入）：跳过
        handlers = getattr(instance, "on_prompt_handlers", None)
        if handlers is None:
            return
        for handler in handlers:             # 模块被重新加载时函数是新的，按名字去重
            if (getattr(handler, "__name__", "") == "sanitize_prompt"
                    and getattr(handler, "__module__", "") == __name__):
                return
        instance.add_on_prompt_handler(sanitize_prompt)
    except Exception as error:
        log(f"空值兜底没能注册（不影响节点本身）：{error}")


_register_prompt_sanitizer()
