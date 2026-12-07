"""Run the tela CLI and turn its MP4 into ComfyUI IMAGE / AUDIO values."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .runtime import cli_help, find_executable, log

H3_FPS = 24
MAX_REFERENCE_IMAGES = 9
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

VRAM_TIERS = ((24, "24gb"), (16, "16gb"), (12, "12gb"), (8, "8gb"), (6, "6gb"))
MB = 1024 * 1024


class TelaError(RuntimeError):
    pass


# ------------------------------------------------------------- small helpers

def align_dimension(value: int, minimum: int = 32, maximum: int = 4096) -> int:
    value = int(value)
    value = max(minimum, min(maximum, value))
    return max(minimum, value - value % 32)


def align_frames(value: int, minimum: int = 22) -> int:
    value = max(minimum, int(value))
    if value <= 22:
        return 22
    k = (value - 5 + 16) // 17
    return 17 * k + 5


def frames_at_most(value: int) -> int:
    """不超过 value 的最大 17k+5 帧；不足 22 帧返回 0（Viggle 的输出不能比引导视频长）。"""
    if value < 22:
        return 0
    return 17 * ((value - 5) // 17) + 5


def frames_for_seconds(seconds: float) -> int:
    return align_frames(int(round(float(seconds) * H3_FPS)))


def seconds_for_frames(frames: int) -> float:
    return frames / H3_FPS


def _ffmpeg() -> str:
    for name in ("ffmpeg.exe", "ffmpeg"):
        found = shutil.which(name)
        if found:
            return found
    raise TelaError("ffmpeg not found: put ffmpeg on ComfyUI PATH (the node uses it to read the video back).")


def _ffprobe() -> str:
    for name in ("ffprobe.exe", "ffprobe"):
        found = shutil.which(name)
        if found:
            return found
    raise TelaError("ffprobe not found: put ffprobe on ComfyUI PATH.")


def video_frames(path: Path) -> int:
    result = subprocess.run(
        [_ffprobe(), "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=120,
        creationflags=CREATE_NO_WINDOW,
    )
    try:
        return int((result.stdout or "").strip().split(",")[0])
    except ValueError:
        return 0


# ------------------------------------------------------------- hardware budget

def system_memory_mb() -> tuple[int, int]:
    """(总内存, 可用内存)，MB。读不到返回 (0, 0)。"""
    try:
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return int(status.ullTotalPhys // MB), int(status.ullAvailPhys // MB)
    except Exception:
        pass
    try:
        import os
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // MB
        avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") // MB
        return int(total), int(avail)
    except Exception:
        return 0, 0


def gpu_memory_mb() -> tuple[int, int]:
    """(总显存, 空闲显存)，MB。优先 nvidia-smi，其次 pynvml。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, encoding="utf-8", errors="replace", timeout=15,
            creationflags=CREATE_NO_WINDOW,
        )
        total, free = (int(v.strip()) for v in (result.stdout or "").strip().splitlines()[0].split(","))
        return total, free
    except Exception:
        pass
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return int(info.total // MB), int(info.free // MB)
    except Exception:
        return 0, 0


def free_comfy_memory() -> None:
    """先让 ComfyUI 把自己占的显存交出来，再起 tela，避免两边抢。"""
    try:
        import comfy.model_management as model_management
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        log("已让 ComfyUI 卸载自己的模型、释放显存缓存")
    except Exception:
        pass


def plan_memory(vram_choice: str = "auto", ram_limit_mb: int = 0,
                reserve_vram_mb: int = 2048, reserve_ram_mb: int = 0) -> dict:
    """按本机硬件算显存预算与内存上限。

    vram_choice 传 auto 时：空闲显存 − 预留(2 GB)，取能装下的最高档（6/8/12/16/24 GB）。
    ram_limit_mb 传 0 时：可用内存 − 预留（总内存的 15%，夹在 4~8 GB），下限 4 GB。
    结果写进 H3_HOST_PIN_LIMIT_MB，tela 的常驻内存就压在这个值以内。
    """
    total_ram, avail_ram = system_memory_mb()
    gpu_total, gpu_free = gpu_memory_mb()

    if vram_choice and vram_choice != "auto":
        vram_arg = vram_choice
    else:
        usable = max(0, gpu_free - reserve_vram_mb) if gpu_free else 0
        vram_arg = "6gb"
        for size, label in VRAM_TIERS:
            if usable >= size * 1024:
                vram_arg = label
                break

    if not reserve_ram_mb:
        reserve_ram_mb = int(min(8192, max(4096, total_ram * 0.15))) if total_ram else 4096

    if ram_limit_mb and ram_limit_mb > 0:
        ram_cap = int(ram_limit_mb)
    else:
        ram_cap = max(4096, avail_ram - reserve_ram_mb) if avail_ram else 0

    return {
        "vram": vram_arg,
        "ram_cap_mb": ram_cap,
        "gpu_total_mb": gpu_total,
        "gpu_free_mb": gpu_free,
        "ram_total_mb": total_ram,
        "ram_avail_mb": avail_ram,
        # H3_HOST_RAM_MB 才是「总内存上限」，实测能压住 mmap 的 25 GB 文本编码器；
        # 只设 PIN_LIMIT 时可用内存仍会掉到 7 GB 左右（2026-12-07 对照实验）。
        "env": ({"H3_HOST_RAM_MB": str(ram_cap),
                 "H3_HOST_PIN_LIMIT_MB": str(ram_cap)} if ram_cap else {}),
    }


def describe_plan(plan: dict) -> str:
    return (f"显存预算 {plan['vram']}（空闲 {plan['gpu_free_mb'] / 1024:.1f} / "
            f"{plan['gpu_total_mb'] / 1024:.1f} GB），常驻内存上限 {plan['ram_cap_mb'] / 1024:.1f} GB"
            f"（可用 {plan['ram_avail_mb'] / 1024:.1f} / {plan['ram_total_mb'] / 1024:.1f} GB）")


def validate_window(cfg: float, window_frames: int, window_overlap: int) -> None:
    """tela 的分窗（MultiDiffusion）有自己的限制，先在本地挡掉。"""
    if window_frames <= 0:
        return
    if cfg > 1.0:
        raise TelaError("Windowed rendering (窗口帧数 > 0) does not support CFG > 1.0; "
                        "set 窗口帧数=0 or CFG=1.0.")
    if window_overlap < 0:
        raise TelaError("重叠帧数 must be >= 0.")
    if window_overlap >= window_frames:
        raise TelaError(f"重叠帧数 ({window_overlap}) must be smaller than 窗口帧数 ({window_frames}).")


def validate_checkpoint_for_video(checkpoint: Path, mode: str) -> None:
    """image checkpoint 只能出静图（tela: image-only checkpoint has no audio stream），
    拿来跑视频会在加载完权重后才失败，白等几十秒。挡在本地。"""
    name = checkpoint.name.lower()
    if "image" in name and "video" not in name:
        raise TelaError(
            f"This checkpoint is image-only ({checkpoint.name}) and cannot render video. "
            "Pick a ref2va/fl2va model in the 模型 dropdown, e.g. "
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors.")


# ------------------------------------------------------------- weights

def list_models(folder: str, patterns: tuple[str, ...] = ()) -> list[str]:
    try:
        import folder_paths
        names = folder_paths.get_filename_list(folder)
    except Exception:
        names = []
    if not patterns:
        return list(names)
    lowered = [n for n in names if any(p in n.lower() for p in patterns)]
    return lowered or list(names)


def pick_default(folder: str, patterns: tuple[str, ...]) -> str:
    names = list_models(folder, patterns)
    return names[0] if names else ""


def resolve_weight(folder: str, chosen: str, override: str) -> Path:
    """chosen 是下拉框里的文件名；override 是用户填的绝对路径（优先）。"""
    if override and override.strip():
        path = Path(override.strip().strip('"'))
        if not path.is_file():
            raise TelaError(f"Weight file not found: {path}")
        return path
    if not chosen:
        raise TelaError(f"No model selected ({folder}); you can also set the corresponding *_path input.")
    try:
        import folder_paths
        return Path(folder_paths.get_full_path(folder, chosen))
    except Exception as error:
        raise TelaError(f"Model {chosen} not found in {folder}: {error}")


# ------------------------------------------------------------- mode rules

def validate_mode_inputs(mode: str, *, pictures=(), guides=(), ref_audios=(),
                         first_frame=None, last_frame=None) -> None:
    """把 tela 会报得很难懂的组合，在本地先挡下来并说清楚。"""
    pictures = list(pictures)
    guides = list(guides)
    ref_audios = list(ref_audios)
    if mode == "T2VA":
        if pictures or guides or ref_audios or first_frame or last_frame:
            raise TelaError("T2VA takes text only: disconnect reference images/video/audio and first/last frame.")
        return
    if mode == "FL2VA":
        if not first_frame:
            raise TelaError("FL2VA needs a first frame (首帧). A last frame alone is not supported by tela.")
        if pictures or guides or ref_audios:
            raise TelaError("FL2VA accepts only first/last frames. Use Ref2VA for reference images/video/audio.")
        return
    if mode == "Ref2VA":
        if first_frame or last_frame:
            raise TelaError("Ref2VA does not accept first/last frames; switch to FL2VA for keyframes.")
        if ref_audios and not (pictures or guides):
            raise TelaError("Reference audio needs a reference image or guide video.")



# ------------------------------------------------------------- lora stack

def merge_loras(entries) -> list[tuple[Path, float, str]]:
    """同一个文件只挂一次；强度 0 当作没挂（省显存也省一次加载）。"""
    merged: list[tuple[Path, float, str]] = []
    for path, strength, kind in entries:
        if float(strength) <= 0:
            continue
        path = Path(path)
        if any(existing == path for existing, _, _ in merged):
            continue
        merged.append((path, float(strength), kind))
    return merged


def validate_loras(checkpoint: Path, loras) -> None:
    """tela 的 :fold 只能融进 INT8/BF16 基底，:ref 要配 --ref-tokens codec。
    这两种在本地先挡下来，说清楚该怎么办，别等 tela 报一句难懂的参数错。"""
    name = Path(checkpoint).name.lower()
    quantized = any(token in name for token in ("int4", "nvfp4", "w4a4"))
    for path, _strength, kind in loras:
        if kind == "fold" and quantized:
            raise TelaError(
                f"{Path(path).name}: fold cannot be applied to an already quantized checkpoint "
                f"({Path(checkpoint).name}); pick branch, or switch to an INT8/BF16 base model.")
        if kind == "ref":
            raise TelaError(
                f"{Path(path).name}: ref mode is for the CodecOPSD reference-row LoRA together with "
                f"--ref-tokens codec, which this plugin does not enable; pick branch.")


def build_command(
    *, executable: Path, prompt: str, mode: str, width: int, height: int, frames: int,
    steps: int, seed: int, sampler: str, cfg: float, audio: str, vram_budget: str,
    checkpoint: Path, text_encoder: Path, video_vae: Path, audio_vae: Path,
    output: Path, lora: list[tuple[Path, float, str]] = (),
    pictures: list[Path] = (), guides: list[Path] = (), ref_audios: list[Path] = (),
    first_frame: Path | None = None, last_frame: Path | None = None,
    window_frames: int = 0, window_overlap: int = 0,
    window_blend: str = "auto", window_rope: str = "local",
) -> list[str]:
    helpers = cli_help(executable)
    if "--checkpoint" not in helpers:
        raise TelaError(
            "This tela is too old (render has no --checkpoint). The plugin needs 0.5.x: "
            "run the 引擎检测 node with 操作=安装或更新, or delete the plugin .runtime folder.")
    has_guide = "--guide" in helpers

    args = [
        str(executable), "render",
        "--checkpoint", str(checkpoint),
        "--text-encoder", str(text_encoder),
        "--video-vae", str(video_vae),
        "--video-vae-decode", str(video_vae),
        "--audio-vae", str(audio_vae),
        "--prompt", prompt,
        "--width", str(width), "--height", str(height), "--frames", str(frames),
        "--steps", str(steps), "--seed", str(seed), "--sampler", sampler,
        "--cfg", str(cfg), "--audio", audio,
        "--vram-budget", vram_budget, "--preview", "off",
        "-o", str(output),
    ]
    if lora:
        for path, strength, kind in lora:
            args.extend(["--lora", f"{path}:{strength:g}:{kind}"])
    else:
        args.extend(["--lora", "none"])

    for picture in pictures:
        args.extend(["--ref", str(picture)])
    for index, guide in enumerate(guides):
        # 只有一个视频且引擎支持 --guide 时按重制引导传，多个视频走 --ref
        if index == 0 and len(guides) == 1 and has_guide:
            args.extend(["--guide", str(guide)])
        else:
            args.extend(["--ref", str(guide)])
    for ref_audio in ref_audios:
        args.extend(["--ref", str(ref_audio)])
    if first_frame is not None:
        args.extend(["--first-frame", str(first_frame)])
    if last_frame is not None:
        args.extend(["--last-frame", str(last_frame)])
    # 长视频分窗：窗口帧数 0 = 让 tela 自己决定（显存不够时才自动分窗）
    if window_frames > 0:
        args.extend(["--window-frames", str(window_frames),
                     "--window-overlap", str(window_overlap),
                     "--window-blend", window_blend,
                     "--window-rope", window_rope])
    return args


def _tail(text: str, limit: int = 1600) -> str:
    return text[-limit:] if len(text) > limit else text


def raise_if_interrupted() -> None:
    """ComfyUI 点取消时，让正在跑的 tela 也停下来（不然它会继续吃显卡和内存）。"""
    try:
        import comfy.model_management as model_management
    except Exception:
        return
    model_management.throw_exception_if_processing_interrupted()


def run_tela(args: list[str], log_path: Path, progress=None, env: dict | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    child_env = {**os.environ, **env} if env else None
    with log_path.open("wb") as sink:
        try:
            process = subprocess.Popen(
                args, stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT,
                creationflags=CREATE_NO_WINDOW, env=child_env,
            )
        except OSError as error:
            raise TelaError(f"Could not start tela: {error} (path: {args[0]})") from error
        try:
            while process.poll() is None:
                time.sleep(0.5)
                if progress:
                    progress()
        except BaseException:                   # 取消 / 异常都要先把子进程收掉
            process.kill()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
            raise
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if process.returncode != 0:
        raise TelaError(f"tela exited with code {process.returncode}:\n{_tail(text)}")
    log(f"tela 完成，用时 {time.time() - started:.1f} 秒；日志：{log_path}")
    for line in text.splitlines():
        if line.startswith(("[tela:perf]", "dit_load ", "decode ")):
            log("  " + line)


# ------------------------------------------------------------- read back

def read_mp4(path: Path):
    import numpy as np

    probe = subprocess.run(
        [_ffprobe(), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=60,
        creationflags=CREATE_NO_WINDOW,
    )
    try:
        width, height = (int(v) for v in (probe.stdout or "").strip().split("x")[:2])
    except ValueError as error:
        raise TelaError(f"Could not read output size: {path} ({probe.stderr[:200]})") from error

    frame_bytes = width * height * 3
    frames = []
    error_log = tempfile.TemporaryFile()
    # 逐帧读，别把整段原始像素一次性读进内存（124 帧 1080p 会到几个 GB）
    process = subprocess.Popen(
        [_ffmpeg(), "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=error_log, creationflags=CREATE_NO_WINDOW,
    )
    try:
        while True:
            chunk = process.stdout.read(frame_bytes)
            if not chunk or len(chunk) < frame_bytes:
                break
            frames.append(np.frombuffer(chunk, dtype=np.uint8)
                          .reshape(height, width, 3).astype(np.float32) / 255.0)
        process.wait(timeout=600)
    finally:
        if process.poll() is None:
            process.kill()
        error_log.seek(0)
        detail = error_log.read().decode("utf-8", "replace")[:400]
        error_log.close()
    if process.returncode != 0:
        raise TelaError(f"Frame extraction failed: {detail}")
    if not frames:
        raise TelaError("The rendered file has no frames.")
    frames = np.stack(frames)

    audio = subprocess.run(
        [_ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", "44100",
         "-f", "f32le", "-"],
        capture_output=True, timeout=600, creationflags=CREATE_NO_WINDOW,
    )
    samples = audio.stdout if audio.returncode == 0 else b""
    wave = None
    if samples:
        wav = np.frombuffer(samples, dtype=np.float32).copy()
        if wav.size >= 2:
            wav = wav[: (wav.size // 2) * 2].reshape(-1, 2).T
            wave = wav
    if wave is None:
        wave = np.zeros((2, int(44100 * len(frames) / H3_FPS)), dtype=np.float32)

    import torch
    return torch.from_numpy(frames), {"waveform": torch.from_numpy(wave).unsqueeze(0), "sample_rate": 44100}
