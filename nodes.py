"""ComfyUI nodes for the comfyui-h3-Tela plugin（界面参数全部中文）。"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from . import backend
from .runtime import ensure_runtime, find_executable, log, read_identity, runtime_info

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
}
LORA_MODES = {
    "分支 branch（推荐）": "branch",
    "融合 fold（INT8/BF16 基底）": "fold",
    "参考 ref": "ref",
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
    for base in candidates:
        try:
            root = base / TEMP_PREFIX.strip("_")
            root.mkdir(parents=True, exist_ok=True)
            if str(root).isascii():
                return root
        except OSError:
            continue
    return Path(tempfile.mkdtemp(prefix=TEMP_PREFIX))


def _output_root() -> Path:
    """成片 mp4 存到 ComfyUI 的 output 目录（拿不到就退回临时目录）。"""
    try:
        import folder_paths
        root = Path(folder_paths.get_output_directory())
    except Exception:
        root = _temp_root()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _ascii_safe(path: Path, work: Path, label: str) -> Path:
    """参考视频/音频路径含中文时复制成 ASCII 临时文件，原文件不动。"""
    if path is None or str(path).isascii():
        return path
    target = work / ("input_" + re.sub(r"[^0-9A-Za-z._-]", "_", path.name))
    shutil.copy2(path, target)
    log(f"{label}路径含非 ASCII 字符，已复制成临时文件：{target.name}")
    return target


def _save_image(image, path: Path) -> Path:
    """tensor [H,W,C] or [1,H,W,C] -> PNG."""
    import numpy as np
    from PIL import Image

    array = image
    if hasattr(array, "detach"):
        array = array.detach().cpu().numpy()
    while array.ndim > 3:
        array = array[0]
    if array.dtype != np.uint8:
        array = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(array).save(path)
    return path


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
        loras = [LORA_NONE] + backend.list_models("loras", ("h3", "minimax", "pika", "taomate"))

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
                # LoRA 可以叠着挂（加速 + 人物 + 风格…）：tela 的 --lora 支持重复传
                # 只有 LoRA1 默认显示，选了才长出下一个（前端脚本按需展开）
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
                "参考视频1": ("STRING", {"default": ""}),
                "参考视频2": ("STRING", {"default": ""}),
                "参考视频3": ("STRING", {"default": ""}),
                "参考音频1": ("STRING", {"default": ""}),
                "参考音频2": ("STRING", {"default": ""}),
                "参考音频3": ("STRING", {"default": ""}),
                "模型路径": ("STRING", {"default": ""}),
                "文本编码器路径": ("STRING", {"default": ""}),
                "视频VAE路径": ("STRING", {"default": ""}),
                "音频VAE路径": ("STRING", {"default": ""}),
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
                参考视频1="", 参考视频2="", 参考视频3="",
                参考音频1="", 参考音频2="", 参考音频3="",
                模型路径="", 文本编码器路径="", 视频VAE路径="", 音频VAE路径=""):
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
                pictures.append(_save_image(image, work / f"picture_{index}.png"))
            first = _save_image(首帧, work / "first.png") if 首帧 is not None else None
            last = _save_image(尾帧, work / "last.png") if 尾帧 is not None else None

            guides = []
            for index, text in enumerate((参考视频1, 参考视频2, 参考视频3), start=1):
                text = (text or "").strip().strip('"')
                if not text:
                    continue
                path = Path(text)
                if not path.is_file():
                    raise backend.TelaError(f"参考视频{index} not found: {path}")
                guides.append(_ascii_safe(path, work, f"参考视频{index}"))

            ref_audios = []
            for index, text in enumerate((参考音频1, 参考音频2, 参考音频3), start=1):
                text = (text or "").strip().strip('"')
                if not text:
                    continue
                path = Path(text)
                if not path.is_file():
                    raise backend.TelaError(f"参考音频{index} not found: {path}")
                ref_audios.append(_ascii_safe(path, work, f"参考音频{index}"))

            # 组合错了先在这里说清楚，别等 tela 报一句难懂的 inputs: ...
            backend.validate_mode_inputs(short, pictures=pictures, guides=guides, ref_audios=ref_audios,
                                         first_frame=first, last_frame=last)
            if short == "Ref2VA" and not (pictures or guides or ref_audios):
                log("多模态参考没接任何参考 → 按文生视频（T2VA）跑")

            # 先看这台机器还有多少显存/内存，按预算跑，别把电脑拖死
            backend.free_comfy_memory()
            plan = backend.plan_memory(vram_choice, 内存上限MB)
            log("资源预算：" + backend.describe_plan(plan))

            # 参考视频比请求时长短时，输出帧数会被 tela 拒绝（按最短的那段算）
            guide = guides[0] if guides else None
            if guide is not None:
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
            # 多个 LoRA 叠加：加速 + 人物 + 风格…各自有自己的强度和模式
            slots = (("LoRA1", LoRA1, LoRA1强度, LoRA1模式),
                     ("LoRA2", LoRA2, LoRA2强度, LoRA2模式),
                     ("LoRA3", LoRA3, LoRA3强度, LoRA3模式),
                     ("LoRA4", LoRA4, LoRA4强度, LoRA4模式))
            requested = []
            for slot, name, strength, mode_choice in slots:
                if not name or name == LORA_NONE:
                    continue
                requested.append((backend.resolve_weight("loras", name, ""),
                                  float(strength), LORA_MODES.get(mode_choice, "branch")))
            loras = backend.merge_loras(requested)
            dropped = len(requested) - len(loras)
            if dropped > 0:
                log(f"LoRA 有 {dropped} 个是重复文件或强度 0，已跳过")
            backend.validate_loras(weights["checkpoint"], loras)
            if loras:
                log(f"LoRA 共 {len(loras)} 个：" + "，".join(
                    f"{path.name} ×{strength:g}（{kind}）" for path, strength, kind in loras))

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
            # 每 2 秒挪 1 格到 90，跑完跳到 95，读回画面后 99。别指望它和真实进度一致。
            state = {"pct": 0, "ticks": 0}

            def tick():
                backend.raise_if_interrupted()      # 用户点取消就抛异常，run_tela 会杀掉 tela
                state["ticks"] += 1
                if progress is None or state["ticks"] % 4 or state["pct"] >= 90:
                    return
                state["pct"] += 1
                progress.update(state["pct"])

            backend.run_tela(args, work / "tela.log", progress=tick, env=plan["env"])
            if progress:
                progress.update(95)

            images, audio = backend.read_mp4(output)
            if progress:
                progress.update(99)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            out_root = _output_root()
            saved = out_root / f"h3_tela_{stamp}.mp4"
            index = 2
            while saved.exists():                     # 同一秒跑两次也不要覆盖
                saved = out_root / f"h3_tela_{stamp}_{index}.mp4"
                index += 1
            try:
                shutil.move(str(output), str(saved))
            except OSError as error:
                raise backend.TelaError(f"Could not save the mp4 into {out_root}: {error}") from error
            log(f"成片：{saved}")
            return (images, audio, str(saved))
        finally:
            shutil.rmtree(work, ignore_errors=True)


NODE_CLASS_MAPPINGS = {
    "DsaiH3TelaRuntime": DsaiH3TelaRuntime,
    "DsaiH3TelaSampler": DsaiH3TelaSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DsaiH3TelaRuntime": "dsai H3 Tela 引擎检测 🐒",
    "DsaiH3TelaSampler": "dsai H3 Tela 采样器 🐒",
}
