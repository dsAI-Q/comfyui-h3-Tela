"""ComfyUI nodes for the dsai-h3-Tela plugin."""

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


def _ascii_safe(path: Path, work: Path, label: str) -> Path:
    """参考视频/音频路径含中文时复制成 ASCII 临时文件，原文件不动。"""
    if path is None or str(path).isascii():
        return path
    target = work / ("input_" + re.sub(r"[^0-9A-Za-z._-]", "_", path.name))
    shutil.copy2(path, target)
    log(f"{label}路径含非 ASCII 字符，已复制成临时文件：{target.name}")
    return target


def _output_root() -> Path:
    try:
        import folder_paths
        return Path(folder_paths.get_output_directory())
    except Exception:
        return _temp_root()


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
                "action": (["check", "install_or_update"],),
            },
            "optional": {},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "execute"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def execute(self, action="check"):
        before = runtime_info()
        if action == "install_or_update" or not before["ok"]:
            executable = ensure_runtime(force_update=(action == "install_or_update"))
            after = runtime_info()
            log(f"运行时：{after['message']}　{after['exe']}")
            return (f"{after['message']}　{after['exe']}",)
        log(f"运行时：{before['message']}　{before['exe']}")
        return (f"{before['message']}　{before['exe']}",)


class DsaiH3TelaSampler:
    """T2VA / FL2VA / Ref2VA 三合一：写提示词就能出带声音的视频。"""

    @classmethod
    def INPUT_TYPES(cls):
        modes = ["T2VA 文生视频", "FL2VA 首尾帧", "Ref2VA 多模态参考"]
        samplers = ["euler", "lcm", "piflow"]
        budgets = ["auto", "8gb", "12gb", "16gb", "24gb"]
        checkpoints = backend.list_models("diffusion_models", ("h3", "minimax"))
        text_encoders = backend.list_models("text_encoders", ("qwen3vl", "minimax"))
        video_vaes = backend.list_models("vae", ("video_vae",))
        if not video_vaes:
            video_vaes = backend.list_models("vae", ("minimax_h3",))
        # tela 0.5.x（ABI 4）的解码器要 INT8 权重，把这类排前面，免得新人一上手就踩 dtype 报错
        video_vaes = sorted(video_vaes, key=lambda n: (0 if "int8" in n.lower() else 1, n))
        audio_vaes = backend.list_models("vae", ("audio_vae",))
        loras = ["none"] + backend.list_models("loras", ("h3", "minimax", "pika", "taomate"))
        optional = {
            "first_frame": ("IMAGE",),
            "last_frame": ("IMAGE",),
            "picture_1": ("IMAGE",),
            "picture_2": ("IMAGE",),
            "picture_3": ("IMAGE",),
            "guide_video_path": ("STRING", {"default": ""}),
            "reference_audio_path": ("STRING", {"default": ""}),
            "checkpoint_path": ("STRING", {"default": ""}),
            "text_encoder_path": ("STRING", {"default": ""}),
            "video_vae_path": ("STRING", {"default": ""}),
            "audio_vae_path": ("STRING", {"default": ""}),
        }
        return {
            "required": {
                "mode": (modes,),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 832, "min": 64, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32}),
                "seconds": ("FLOAT", {"default": 0.92, "min": 0.5, "max": 60.0, "step": 0.04}),
                "steps": ("INT", {"default": 5, "min": 1, "max": 50}),
                "sampler": (samplers,),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "vram_budget": (budgets,),
                "ram_limit_mb": ("INT", {"default": 0, "min": 0, "max": 262144, "step": 1024}),
                "audio_mode": (["generate", "none"],),
                "checkpoint": (checkpoints or [""],),
                "text_encoder": (text_encoders or [""],),
                "video_vae": (video_vaes or [""],),
                "audio_vae": (audio_vaes or [""],),
                "lora": (loras,),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "lora_mode": (["branch", "fold", "ref"],),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "mp4")
    FUNCTION = "execute"
    CATEGORY = CATEGORY

    def execute(self, mode, prompt, width, height, seconds, steps, sampler, cfg, seed,
                vram_budget, ram_limit_mb, audio_mode, checkpoint, text_encoder, video_vae, audio_vae, lora,
                lora_strength, lora_mode, first_frame=None, last_frame=None,
                picture_1=None, picture_2=None, picture_3=None,
                guide_video_path="", reference_audio_path="", checkpoint_path="",
                text_encoder_path="", video_vae_path="", audio_vae_path=""):
        work = Path(tempfile.mkdtemp(prefix="dsai_h3_tela_", dir=str(_temp_root())))
        progress = _comfy_progress()
        try:
            executable = ensure_runtime()
            info = read_identity(executable)
            log(f"tela {info[0] if info else '?'}：{executable}")

            short = mode.split()[0]
            width = backend.align_dimension(width)
            height = backend.align_dimension(height)
            frames = backend.frames_for_seconds(seconds)

            pictures = []
            for index, image in enumerate((picture_1, picture_2, picture_3), start=1):
                if image is None:
                    continue
                path = _save_image(image, work / f"picture_{index}.png")
                pictures.append(path)
            first = _save_image(first_frame, work / "first.png") if first_frame is not None else None
            last = _save_image(last_frame, work / "last.png") if last_frame is not None else None

            guide = Path(guide_video_path.strip().strip('"')) if guide_video_path.strip() else None
            ref_audio = Path(reference_audio_path.strip().strip('"')) if reference_audio_path.strip() else None
            for label, path in (("参考视频", guide), ("参考音频", ref_audio)):
                if path is not None and not path.is_file():
                    raise backend.TelaError(f"{label}不存在：{path}")
            guide = _ascii_safe(guide, work, "参考视频")
            ref_audio = _ascii_safe(ref_audio, work, "参考音频")

            # 组合错了先在这里说清楚，别等 tela 报一句难懂的 inputs: ...
            backend.validate_mode_inputs(short, pictures=pictures, guide=guide, ref_audio=ref_audio,
                                         first_frame=first, last_frame=last)
            if short == "Ref2VA" and not (pictures or guide or ref_audio):
                log("Ref2VA 没接任何参考 → 按文生视频（T2VA）跑")

            # 先看这台机器还有多少显存/内存，按预算跑，别把电脑拖死
            backend.free_comfy_memory()
            plan = backend.plan_memory(vram_budget, ram_limit_mb)
            log("资源预算：" + backend.describe_plan(plan))

            # Viggle/Ref2VA 的视频引导：输出帧数不能超过引导视频帧数（tela: remake guide has N frames）
            if guide is not None:
                guide_frames = backend.video_frames(guide)
                if guide_frames > 0 and frames > guide_frames:
                    fixed = backend.frames_at_most(guide_frames)
                    if fixed <= 0:
                        raise backend.TelaError(
                            f"参考视频只有 {guide_frames} 帧，太短（tela 最少 22 帧 / 约 0.92 秒）。")
                    log(f"参考视频只有 {guide_frames} 帧 → 时长自动改成 {fixed} 帧"
                        f"（{backend.seconds_for_frames(fixed):.2f} 秒）")
                    frames = fixed

            weights = dict(
                checkpoint=backend.resolve_weight("diffusion_models", checkpoint, checkpoint_path),
                text_encoder=backend.resolve_weight("text_encoders", text_encoder, text_encoder_path),
                video_vae=backend.resolve_weight("vae", video_vae, video_vae_path),
                audio_vae=backend.resolve_weight("vae", audio_vae, audio_vae_path),
            )
            loras = []
            if lora and lora != "none":
                loras.append((backend.resolve_weight("loras", lora, ""), float(lora_strength), lora_mode))

            output = work / "tela_render.mp4"
            args = backend.build_command(
                executable=executable, prompt=prompt, mode=short,
                width=width, height=height, frames=frames, steps=int(steps),
                seed=int(seed), sampler=sampler, cfg=float(cfg),
                audio=("none" if audio_mode == "none" else "generate"),
                vram_budget=plan["vram"], output=output, lora=loras,
                pictures=pictures, guide=guide, ref_audio=ref_audio,
                first_frame=first, last_frame=last, **weights,
            )
            log("命令：" + " ".join(f'"{a}"' if " " in a else a for a in args))
            # ComfyUI 的进度条按「百分比」走，不知道 tela 内部进度，就每隔 0.5 秒挪一格，到 99 停
            state = {"pct": 0}

            def tick():
                backend.raise_if_interrupted()      # 用户点取消就抛异常，run_tela 会杀掉 tela
                if progress is None or state["pct"] >= 99:
                    return
                state["pct"] += 1
                progress.update(state["pct"])

            backend.run_tela(args, work / "tela.log", progress=tick, env=plan["env"])

            images, audio = backend.read_mp4(output)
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
                raise backend.TelaError(f"成片写不进输出目录 {out_root}：{error}") from error
            log(f"成片：{saved}")
            return (images, audio, str(saved))
        finally:
            shutil.rmtree(work, ignore_errors=True)


NODE_CLASS_MAPPINGS = {
    "DsaiH3TelaRuntime": DsaiH3TelaRuntime,
    "DsaiH3TelaSampler": DsaiH3TelaSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DsaiH3TelaRuntime": "dsai H3 Tela Runtime 🐒",
    "DsaiH3TelaSampler": "dsai H3 Tela Sampler 🐒",
}
