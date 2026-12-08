"""ComfyUI nodes for the comfyui-h3-Tela plugin（界面参数全部中文）。"""

from __future__ import annotations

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
LORA_NONE = "不挂 LoRA"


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


def _ascii_safe(path: Path, work: Path, label: str) -> Path:
    """参考视频/音频路径含中文时复制成 ASCII 临时文件，原文件不动。"""
    if path is None or str(path).isascii():
        return path
    target = work / ("input_" + re.sub(r"[^0-9A-Za-z._-]", "_", path.name))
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
        return _ascii_safe(Path(source), work, label)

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
    return _ascii_safe(path, work, label)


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
                "操作": (["检查", "安装或更新"],),
            },
            "optional": {},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("状态",)
    FUNCTION = "execute"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def execute(self, 操作="检查"):
        before = runtime_info()
        if 操作 == "安装或更新" or not before["ok"]:
            executable = ensure_runtime(force_update=(操作 == "安装或更新"))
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
                "LoRA": ([LORA_NONE] + backend.list_lora_names(),),
                "强度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "LoRA栈": ("LORA_STACK",),
            },
        }

    RETURN_TYPES = ("LORA_STACK",)
    RETURN_NAMES = ("LoRA栈",)
    FUNCTION = "execute"
    CATEGORY = CATEGORY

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

        return {
            "required": {
                "模式": (list(MODES),),
                "提示词": ("STRING", {"multiline": True, "default": ""}),
                "宽": ("INT", {"default": 832, "min": 64, "max": 4096, "step": 32}),
                "高": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32}),
                "时长秒": ("FLOAT", {"default": 0.92, "min": 0.5, "max": 60.0, "step": 0.04}),
                "步数": ("INT", {"default": 5, "min": 1, "max": 50}),
                "采样器": (list(SAMPLERS),),
                "CFG": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "显存预算": (list(VRAM_BUDGETS),),
                "内存上限MB": ("INT", {"default": 0, "min": 0, "max": 262144, "step": 1024}),
                "声音": (list(AUDIO_MODES),),
                "模型": (checkpoints or [""],),
                "文本编码器": (text_encoders or [""],),
                "视频VAE": (video_vaes or [""],),
                "音频VAE": (audio_vaes or [""],),
                # 旧的 LoRA 槽（已弃用，留着是为了老工作流还能跑）。新做法：LoRA 加载器 → LoRA栈。
                # 控件顺序不能动：老工作流按位置存值，动了就会全部错位。
                "LoRA1": (loras,),
                "LoRA1强度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "LoRA1模式": (list(LORA_MODES),),
                "LoRA2": (loras,),
                "LoRA2强度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "LoRA2模式": (list(LORA_MODES),),
                "LoRA3": (loras,),
                "LoRA3强度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "LoRA3模式": (list(LORA_MODES),),
                "LoRA4": (loras,),
                "LoRA4强度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "LoRA4模式": (list(LORA_MODES),),
                # 长视频分窗：0 = 交给 tela 自动（显存不够才分窗）
                "窗口帧数": ("INT", {"default": 0, "min": 0, "max": 1000, "step": 1}),
                "重叠帧数": ("INT", {"default": 0, "min": 0, "max": 500, "step": 1}),
                "窗口混合": (list(WINDOW_BLENDS),),
                "窗口锚点": (list(WINDOW_ROPES),),
                # 种子放最后：有的前端会额外塞一个“生成后控制”值，放最后才能保证前面参数不错位
                "种子": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
            },
            "optional": {
                "首帧": ("IMAGE",),
                "尾帧": ("IMAGE",),
                "参考图1": ("IMAGE",),
                "参考图2": ("IMAGE",),
                "参考图3": ("IMAGE",),
                "参考图4": ("IMAGE",),
                "参考图5": ("IMAGE",),
                "参考图6": ("IMAGE",),
                "参考图7": ("IMAGE",),
                "参考图8": ("IMAGE",),
                "参考图9": ("IMAGE",),
                # 参考视频/音频和参考图一样：接一个连一个（前端脚本按需展开）
                "参考视频1": ("VIDEO",),
                "参考视频2": ("VIDEO",),
                "参考视频3": ("VIDEO",),
                "参考音频1": ("AUDIO",),
                "参考音频2": ("AUDIO",),
                "参考音频3": ("AUDIO",),
                # LoRA 栈：接「dsai H3 Tela LoRA 加载器」，或 Easy-Use / Comfyroll 之类的 LoRA 栈节点
                "LoRA栈": ("LORA_STACK",),
                # 旧版填路径的框（已弃用，留着是为了老工作流还能跑）
                "参考视频1路径": ("STRING", {"default": ""}),
                "参考视频2路径": ("STRING", {"default": ""}),
                "参考视频3路径": ("STRING", {"default": ""}),
                "参考音频1路径": ("STRING", {"default": ""}),
                "参考音频2路径": ("STRING", {"default": ""}),
                "参考音频3路径": ("STRING", {"default": ""}),
                "模型路径": ("STRING", {"default": ""}),
                "文本编码器路径": ("STRING", {"default": ""}),
                "视频VAE路径": ("STRING", {"default": ""}),
                "音频VAE路径": ("STRING", {"default": ""}),
                # 新控件一律追加在最后，老工作流的 widgets_values 位置才不会错
                "LoRA模式": (list(LORA_MODES),),
                "回读帧数上限": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "mp4")
    FUNCTION = "execute"
    CATEGORY = CATEGORY

    def execute(self, 模式, 提示词, 宽, 高, 时长秒, 步数, 采样器, CFG, 种子,
                显存预算, 内存上限MB, 声音, 模型, 文本编码器, 视频VAE, 音频VAE,
                LoRA1=LORA_NONE, LoRA1强度=1.0, LoRA1模式="分支 branch（推荐）",
                LoRA2=LORA_NONE, LoRA2强度=1.0, LoRA2模式="分支 branch（推荐）",
                LoRA3=LORA_NONE, LoRA3强度=1.0, LoRA3模式="分支 branch（推荐）",
                LoRA4=LORA_NONE, LoRA4强度=1.0, LoRA4模式="分支 branch（推荐）",
                窗口帧数=0, 重叠帧数=0, 窗口混合="自动", 窗口锚点="本窗坐标 local",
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
                LoRA模式="分支 branch（推荐）", 回读帧数上限=0):
        work = Path(tempfile.mkdtemp(prefix="dsai_h3_tela_", dir=str(_temp_root())))
        progress = _comfy_progress()
        try:
            executable = ensure_runtime()
            info = read_identity(executable)
            log(f"tela {info[0] if info else '?'}：{executable}")

            short = MODES.get(模式, 模式)
            sampler_name = SAMPLERS.get(采样器, 采样器)
            vram_choice = VRAM_BUDGETS.get(显存预算, 显存预算)
            audio_arg = AUDIO_MODES.get(声音, "generate")
            window_frames = int(窗口帧数)
            window_overlap = int(重叠帧数)
            window_blend = WINDOW_BLENDS.get(窗口混合, "auto")
            window_rope = WINDOW_ROPES.get(窗口锚点, "local")
            backend.validate_window(float(CFG), window_frames, window_overlap)

            width = backend.align_dimension(宽)
            height = backend.align_dimension(高)
            frames = backend.frames_for_seconds(时长秒)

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

            # 老引擎的「重制引导」输出不能比引导视频短；0.5.x 的参考视频走 --ref，只是参考，不再缩短输出
            if guides and backend.uses_guide(executable, guides):
                guide_frames = min(backend.video_frames(g) for g in guides)
                if guide_frames > 0 and frames > guide_frames:
                    fixed = backend.frames_at_most(guide_frames)
                    if fixed <= 0:
                        raise backend.TelaError(
                            f"Guide video has only {guide_frames} frames; tela needs at least 22.")
                    log(f"参考视频只有 {guide_frames} 帧 → 时长自动改成 {fixed} 帧"
                        f"（{backend.seconds_for_frames(fixed):.2f} 秒）")
                    frames = fixed

            weights = dict(
                checkpoint=backend.resolve_weight("diffusion_models", 模型, 模型路径),
                text_encoder=backend.resolve_weight("text_encoders", 文本编码器, 文本编码器路径),
                video_vae=backend.resolve_weight("vae", 视频VAE, 视频VAE路径),
                audio_vae=backend.resolve_weight("vae", 音频VAE, 音频VAE路径),
            )
            backend.validate_checkpoint_for_video(weights["checkpoint"], short)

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
            loras = backend.merge_loras(requested)
            dropped = len(requested) - len(loras)
            if dropped > 0:
                log(f"LoRA 有 {dropped} 个是重复文件或强度 0，已跳过")
            backend.validate_loras(weights["checkpoint"], loras)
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

            output = work / "tela_render.mp4"
            args = backend.build_command(
                executable=executable, prompt=提示词, mode=short,
                width=width, height=height, frames=frames, steps=int(步数),
                seed=int(种子), sampler=sampler_name, cfg=float(CFG),
                audio=audio_arg, vram_budget=plan["vram"], output=output, lora=loras,
                pictures=pictures, guides=guides, ref_audios=ref_audios,
                first_frame=first, last_frame=last,
                window_frames=window_frames, window_overlap=window_overlap,
                window_blend=window_blend, window_rope=window_rope, **weights,
            )
            if window_frames > 0:
                log(f"长视频分窗：每窗 {window_frames} 帧，重叠 {window_overlap} 帧，"
                    f"混合 {window_blend}，锚点 {window_rope}")
            log("命令：" + " ".join(f'"{a}"' if " " in a else a for a in args))
            # tela CLI 不吐百分比，这里只能按「时间 + 阶段」估算：
            # 每 2 秒挪 1 格到 90，跑完跳到 95，读回画面时慢慢走到 99。别指望它和真实进度一致。
            state = {"pct": 0, "ticks": 0}

            def tick():
                backend.raise_if_interrupted()      # 用户点取消就抛异常，run_tela 会杀掉 tela
                state["ticks"] += 1
                if progress is not None and state["ticks"] % 4 == 0 and state["pct"] < 90:
                    state["pct"] += 1
                    progress.update(state["pct"])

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
            if progress:
                progress.update(99)
            saved = _keep_render(output)
            log(f"成片：{saved}")
            return (images, audio, str(saved))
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
