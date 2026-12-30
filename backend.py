"""Run the tela CLI and turn its MP4 into ComfyUI IMAGE / AUDIO values."""

from __future__ import annotations

import hashlib
import json
import math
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

# 自动显存预算：峰值按总显存的 85% 算（8 GB 卡 ≈ 6.96 GB，16 GB 卡 ≈ 13.9 GB），
# 其中 512 MB 是 CUDA 上下文/分配器的固定开销，剩下的额度才交给引擎。
AUTO_VRAM_SHARE = 0.85
ENGINE_OVERHEAD_MB = 512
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


def frames_from_total(value: int) -> int:
    """「视频总帧数」→ 引擎认的帧数：向下取到 17k+5，绝不超过输入值。

    输入视频有多少帧就出多少（引擎只能 17k+5），所以向下取；0 表示没接，按「时长秒」算。
    """
    value = int(value)
    if value <= 0:
        return 0
    frames = frames_at_most(value)
    if frames <= 0:
        raise TelaError(f"视频总帧数只有 {value} 帧，引擎至少要 22 帧（17k+5 对齐）。")
    return frames


def frames_for_seconds(seconds: float) -> int:
    return align_frames(int(round(float(seconds) * H3_FPS)))


def window_from_segments(frames: int, segments: int) -> tuple[int, int]:
    """按「总帧数 + 分段数量」算每段的窗口帧数和重叠帧数。

    每段大约 frames / segments 帧，向上取到 17k+5（tela 只认这个步长），最少 22 帧；
    重叠由「段数 × 每段帧数 − 总帧数」均摊到各段接缝上，再夹在 8..每段帧数-1，
    这样实际跑的段数就约等于填的分段数量。
    segments < 2 时返回 (0, 0)，表示交给引擎自己决定分窗。
    """
    frames = max(0, int(frames))
    segments = max(0, int(segments))
    if segments < 2 or frames <= 0:
        return 0, 0
    per = -(-frames // segments)                # 向上取整
    window = align_frames(max(22, per))
    window = max(22, min(window, frames))
    if window >= frames:
        return frames, 0
    overlap = (segments * window - frames) // max(1, segments - 1)
    overlap = max(8, min(overlap, window - 1))
    overlap = min(overlap, max(0, frames - 22))
    return window, max(0, overlap)


def accel_flags(mode: str, help_text: str) -> list[str]:
    """加速模式 → tela 参数。

    graph：--cuda-graph auto（DiT 静态图，官方称与 eager 完全一致）。
    graph+spark：再加 --spark on（0.5.x 接受，但 help 里不一定列出，所以按 --cuda-graph 判断引擎够新）。
    off：不加任何参数。
    老引擎（help 里没有 --cuda-graph）一律不加，免得直接报 unknown flag。
    """
    text = help_text or ""
    flags: list[str] = []
    mode = (mode or "graph").lower()
    if mode in ("graph", "graph+spark") and "--cuda-graph" in text:
        flags += ["--cuda-graph", "auto"]
    if mode == "graph+spark" and ("--spark" in text or "--cuda-graph" in text):
        flags += ["--spark", "on"]
    return flags


def window_plan(frames: int, segments: int, overlap: int,
                blend: str = "auto", rope: str = "local") -> tuple[int, int, str, str]:
    """把「分段数量」翻译成 tela 的分窗参数。

    segments < 2：返回 (0, 0, ...)，插件不传 --window-*，由引擎按显存自己决定。
    否则按总帧数算每段帧数；重叠填了就用填的（夹在 0..每段帧数-1），没填用自动值。
    """
    frames = max(0, int(frames))
    segments = max(0, int(segments))
    if segments < 2:
        return 0, 0, blend, rope
    window, auto_overlap = window_from_segments(frames, segments)
    value = int(overlap) if overlap else 0
    value = value if value > 0 else auto_overlap
    value = max(0, min(value, window - 1))
    return window, value, blend, rope


def segment_count(frames: int, window: int, overlap: int) -> int:
    """按窗口帧数/重叠帧数算实际会跑几段（日志用）。"""
    frames, window, overlap = max(0, int(frames)), max(1, int(window)), max(0, int(overlap))
    if window >= frames:
        return 1
    stride = max(1, window - overlap)
    return 1 + -(-(frames - window) // stride)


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


def video_has_audio(path: Path) -> bool:
    """这段视频有没有音轨（--audio forced 只能沿用有声音的参考视频）。"""
    result = subprocess.run(
        [_ffprobe(), "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=60,
        creationflags=CREATE_NO_WINDOW,
    )
    return bool((result.stdout or "").strip())


def other_tela_processes() -> list[str]:
    """已经在跑的 tela 进程（上次没退干净的残留会占着十几 GB 显存和内存）。只读不杀。"""
    try:
        if sys.platform == "win32":
            result = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq tela.exe", "/FO", "CSV", "/NH"],
                capture_output=True, encoding="utf-8", errors="replace", timeout=20,
                creationflags=CREATE_NO_WINDOW,
            )
            return [line.split('","')[1] for line in (result.stdout or "").splitlines()
                    if line.startswith('"') and len(line.split('","')) > 1]
        result = subprocess.run(["pgrep", "-a", "tela"], capture_output=True,
                                encoding="utf-8", errors="replace", timeout=20)
        return [line.split()[0] for line in (result.stdout or "").splitlines() if line.strip()]
    except Exception:
        return []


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
                reserve_vram_mb: int = 1024, reserve_ram_mb: int = 0) -> dict:
    """按本机硬件算显存预算与内存上限。

    vram_choice 传 auto 时：总显存的 85%（16 GB 卡约 13.5 GB），再夹在「空闲 − 1 GB」以内，
    并按 256 MB 向下取整。85% 是给引擎留够算力的量；最后 1 GB 留给桌面/ComfyUI，
    不至于把显存吃到 15.3 GB 让整机卡。
    ram_limit_mb 传 0 时：可用内存 − 预留（总内存的 15%，夹在 4~8 GB），下限 4 GB。
    结果写进 H3_HOST_PIN_LIMIT_MB，tela 的常驻内存就压在这个值以内。
    """
    total_ram, avail_ram = system_memory_mb()
    gpu_total, gpu_free = gpu_memory_mb()

    if not total_ram or not avail_ram:
        log("读不到系统内存信息：这次没法给 tela 设内存上限，它会按物理内存自己算（留意内存占用）。")
    if not gpu_total:
        log("读不到显卡信息（nvidia-smi 不可用）：显存预算按 6GB 兜底。")

    if vram_choice and vram_choice != "auto":
        vram_arg = vram_choice
    else:
        # 峰值目标：总显存 × 85%（8 GB 卡 ≈ 6.96 GB、16 GB 卡 ≈ 13.9 GB），
        # 先扣掉 512 MB 的 CUDA 上下文开销，剩下的才是引擎预算。
        budget = max(0, int(gpu_total * AUTO_VRAM_SHARE) - ENGINE_OVERHEAD_MB) if gpu_total else 0
        if gpu_free:
            usable = max(0, gpu_free - reserve_vram_mb)   # 留 1 GB 给桌面
            budget = min(budget, usable) if budget else usable
        if budget >= 6 * 1024:
            vram_arg = "%dmb" % int(budget // 256 * 256)
        else:
            vram_arg = "6gb"

    if not reserve_ram_mb:
        reserve_ram_mb = int(min(8192, max(4096, total_ram * 0.15))) if total_ram else 4096

    if ram_limit_mb and ram_limit_mb > 0:
        ram_cap = int(ram_limit_mb)
        if total_ram and ram_cap > total_ram:
            # 上限写得比物理内存还大，tela 会以为内存很多而拼命占，反而容易把电脑拖死
            log(f"内存上限MB（{ram_cap}）比总内存（{total_ram}）还大，按总内存算。")
            ram_cap = total_ram
    else:
        ram_cap = max(4096, avail_ram - reserve_ram_mb) if avail_ram else 0
    if ram_cap and avail_ram and avail_ram < 8192:
        log(f"可用内存只剩 {avail_ram / 1024:.1f} GB：tela 的内存上限被压到 {ram_cap / 1024:.1f} GB，"
            "可能会报内存不足；先关掉占内存的程序再跑更稳。")
    if gpu_free and gpu_free < 6144:
        log(f"空闲显存只有 {gpu_free / 1024:.1f} GB，tela 最低也要 6GB 左右，可能会显存不足。")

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


def readback_memory_mb(width: int, height: int, frames: int) -> int:
    """把成片读回成 ComfyUI 画面（float32 RGB）要占多少 MB 内存。"""
    return int(max(0, int(frames)) * int(width) * int(height) * 3 * 4 // MB)


def readback_budget_mb(plan: dict) -> int:
    """读回画面允许占的内存：总内存的 45%（读不到总内存时按 12 GB 保守算）。"""
    total = int(plan.get("ram_total_mb") or 0)
    return int(total * 0.45) if total else 12288


def describe_plan(plan: dict) -> str:
    text = (f"显存预算 {plan['vram']}（空闲 {plan['gpu_free_mb'] / 1024:.1f} / "
            f"{plan['gpu_total_mb'] / 1024:.1f} GB），常驻内存上限 {plan['ram_cap_mb'] / 1024:.1f} GB"
            f"（可用 {plan['ram_avail_mb'] / 1024:.1f} / {plan['ram_total_mb'] / 1024:.1f} GB）")
    if str(plan.get("vram", "")).endswith("mb") and plan.get("gpu_total_mb"):
        peak = min(int(plan["gpu_total_mb"] * AUTO_VRAM_SHARE), plan["gpu_free_mb"] or 0)
        text += f"；峰值约 {peak / 1024:.1f} GB（总显存的 {AUTO_VRAM_SHARE:.0%}，留 512 MB 给 CUDA 上下文）"
    return text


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


def list_lora_names() -> list[str]:
    """LoRA 加载器节点的下拉：全部 LoRA，H3 相关的排前面（不藏用户自己的文件）。"""
    hints = ("h3", "minimax", "pika", "taomate", "anyflow", "pi_h3", "codecopsd")
    names = list_models("loras")
    return sorted(names, key=lambda n: (0 if any(h in n.lower() for h in hints) else 1, n.lower()))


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
        full = folder_paths.get_full_path(folder, chosen)
    except Exception as error:
        raise TelaError(f"Model {chosen} not found in {folder}: {error}") from error
    # get_full_path 找不到时返回 None（不是抛异常），Path(None) 会变成难懂的 TypeError
    if not full or not Path(full).is_file():
        raise TelaError(f"Model {chosen} not found in models/{folder}. "
                        "Pick another one in the dropdown, or fill the corresponding *_path input.")
    return Path(full)


def resolve_lora(name: str) -> Path:
    """LoRA 栈里的名字 → 真实文件。名字一般是相对 models/loras 的路径（可带子目录），
    也接受绝对路径。"""
    text = str(name).strip().strip('"')
    if not text:
        raise TelaError("The LoRA stack contains an empty LoRA name.")
    path = Path(text)
    if path.is_absolute():
        if not path.is_file():
            raise TelaError(f"LoRA file not found: {path}")
        return path
    try:
        import folder_paths
        full = folder_paths.get_full_path("loras", text)
    except Exception:
        full = None
    if full and Path(full).is_file():
        return Path(full)
    if path.is_file():
        return path.resolve()
    raise TelaError(f"LoRA {text} not found in models/loras. Check the LoRA loader node's dropdown.")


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


def validate_forced_audio(guides=(), ref_audios=()) -> None:
    """--audio forced 只能原样沿用「一路」干净的声音：恰好一段参考视频的原声，
    或恰好一条独立音频。别的组合 tela 会在加载权重后才拒绝，先在本地说清楚。"""
    guides = list(guides)
    ref_audios = list(ref_audios)
    if ref_audios and guides:
        raise TelaError("沿用参考原声（forced）只能有一路声音：参考音频和参考视频的原声不能同时用，"
                        "请改成「生成声音」。")
    if ref_audios:
        if len(ref_audios) != 1:
            raise TelaError(f"沿用参考原声（forced）只能接 1 路参考音频（现在 {len(ref_audios)} 路）；"
                            "请只保留 1 路参考音频，或改成「生成声音」。")
        return
    if len(guides) != 1:
        raise TelaError(f"沿用参考原声（forced）需要恰好接 1 段带音轨的参考视频，或恰好 1 路参考音频"
                        f"（现在参考视频 {len(guides)} 段、参考音频 0 路）；"
                        "没有视频时可以直接接 1 路参考音频，多路请用「生成声音」。")
    if not video_has_audio(guides[0]):
        raise TelaError(f"参考视频 {Path(guides[0]).name} 没有音轨，没法沿用原声；"
                        "请用「生成声音」，或改接 1 路参考音频。")


def validate_remake(checkpoint: Path, pictures=(), guides=(), frames: int = 0, refmods=()) -> None:
    """重制引导（--remake）的组合校验。

    引擎的原文报错（remake mode requires ...）要等加载完 19 GB 权重才抛出来，
    这里先在本地挡掉，并用中文说清楚该改哪个控件。
    """
    pictures = list(pictures)
    guides = list(guides)
    name = Path(checkpoint).name.lower()
    if "viggle_remake" not in name:
        raise TelaError(
            f"重制引导要用 viggle_remake_* 的模型，现在选的是 {Path(checkpoint).name}。"
            "把「模型」换成 viggle_remake_swap_pruned_int8_convrot（换人）"
            "或 viggle_remake_edit_pruned_int8_convrot。")
    if len(guides) != 1:
        raise TelaError(
            f"重制引导必须恰好接 1 段参考视频当引导（现在 {len(guides)} 段）："
            "把白模/动作视频接到「参考视频1」，其余参考视频先拔掉。")
    if not pictures and not list(refmods):
        raise TelaError("重制引导至少要接 1 张参考图（或 1 个参考模块），决定成片里的人物和画面。")
    if int(frames) < 5:
        raise TelaError("重制引导只能出视频（引擎要求至少 5 帧）。")


# ------------------------------------------------------------- lora stack

LORA_SKIP_NAMES = {"", "none", "null", "不挂 lora"}


def _lora_item(item):
    """一条 LoRA 栈记录 → (名字, 强度)；认不出来的返回 (None, 0)。"""
    if item is None:
        return None, 0.0
    if isinstance(item, dict):
        name = item.get("lora", item.get("lora_name", item.get("name")))
        strength = item.get("strength_model", item.get("strength", 1.0))
    elif isinstance(item, (list, tuple)):
        if len(item) < 2:
            return None, 0.0
        name, strength = item[0], item[1]
    elif isinstance(item, (str, Path)):
        name, strength = item, 1.0
    else:
        raise TelaError(f"Unsupported LoRA stack entry: {item!r}")
    if name is None or str(name).strip().strip('"').lower() in LORA_SKIP_NAMES:
        return None, 0.0
    try:
        strength = 1.0 if strength is None else float(strength)
    except (TypeError, ValueError) as error:
        raise TelaError(f"LoRA {name}: strength must be a number, got {strength!r}") from error
    return str(name), strength


def _is_number(value) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, str):
        try:
            float(value)
            return True
        except ValueError:
            return False
    return False


def _stack_records(stack):
    """各家 LoRA 栈的外形不一样，先统一成「一条一条的记录」。"""
    if stack is None:
        return []
    if isinstance(stack, dict):
        return [stack]                           # 单条字典记录，没套列表
    if not isinstance(stack, (list, tuple)):
        raise TelaError(f"LoRA栈 expects a LoRA stack from a LoRA loader node, got {type(stack).__name__}.")
    if not stack:
        return []
    if all(isinstance(x, (str, Path)) for x in stack):
        return list(stack)                       # 一串名字：每个强度按 1.0 算
    if isinstance(stack[0], (str, Path)) and len(stack) > 1 and _is_number(stack[1]):
        return [stack]                           # 单条 (name, strength[, clip])，没套列表
    return list(stack)


def lora_stack_items(stack) -> list[tuple[str, float, float]]:
    """LoRA 栈 → 标准 [(名字, 模型强度, CLIP 强度)]。不解析路径，原样传给别的节点也能用。

    各家栈的格式不统一，这里都认：
      * [(lora_name, model_strength, clip_strength), ...]   Easy-Use / Comfyroll / art-venture
      * [{"lora": name, "strength": s, "clip_strength": c}, ...]  Efficiency 之类
      * 单条记录（没套列表）、一串名字
    """
    items = []
    for item in _stack_records(stack):
        name, strength = _lora_item(item)
        if name is None:
            continue
        clip = strength
        if isinstance(item, (list, tuple)) and len(item) > 2 and _is_number(item[2]):
            clip = float(item[2])
        elif isinstance(item, dict):
            for key in ("clip_strength", "strength_clip"):
                if _is_number(item.get(key)):
                    clip = float(item[key])
                    break
        items.append((name, strength, clip))
    return items


def lora_stack_entries(stack, mode: str = "branch") -> list[tuple[Path, float, str]]:
    """别的 LoRA 加载节点输出的 LoRA 栈 → 本插件的 [(路径, 强度, 模式)]。
    clip 强度对 tela 没意义（它没有 CLIP），只看模型强度。"""
    return [(resolve_lora(name), strength, mode)
            for name, strength, _clip in lora_stack_items(stack)]


def find_codecopsd_lora() -> Path | None:
    """在 models/loras 里找 CodecOPSD 的参考行 LoRA（文件名含 codecopsd）。"""
    try:
        import folder_paths
        names = folder_paths.get_filename_list("loras")
    except Exception:
        return None
    for name in names:
        if "codecopsd" in Path(name).name.lower():
            try:
                full = folder_paths.get_full_path("loras", name)
            except Exception:
                full = None
            if full and Path(full).is_file():
                return Path(full)
    return None


def merge_loras(entries) -> list[tuple[Path, float, str]]:
    """同一个文件只挂一次；强度 0 当作没挂（省显存也省一次加载）。

    重复时 :ref 优先：codec 参考剪枝要求这个 LoRA 必须是 :ref 挂法，
    要是被前面那条 fold/branch 顶掉，引擎会直接报「缺 :ref LoRA」。
    """
    merged: list[tuple[Path, float, str]] = []
    for path, strength, kind in entries:
        if float(strength) <= 0:
            continue
        path = Path(path)
        for index, (existing, _strength, existing_kind) in enumerate(merged):
            if existing != path:
                continue
            if kind == "ref" and existing_kind != "ref":
                merged[index] = (path, float(strength), kind)
            break
        else:
            merged.append((path, float(strength), kind))
    return merged


def validate_loras(checkpoint: Path, loras, ref_tokens: str = "full") -> None:
    """tela 的 :fold 只能融进 INT8/BF16 基底，:ref 只能配 --ref-tokens codec。
    这两种在本地先挡下来，说清楚该怎么办，别等 tela 报一句难懂的参数错。"""
    name = Path(checkpoint).name.lower()
    quantized = any(token in name for token in ("int4", "nvfp4", "w4a4"))
    for path, _strength, kind in loras:
        if kind == "fold" and quantized:
            raise TelaError(
                f"{Path(path).name}: fold cannot be applied to an already quantized checkpoint "
                f"({Path(checkpoint).name}); pick branch, or switch to an INT8/BF16 base model.")
        if kind == "ref" and ref_tokens != "codec":
            raise TelaError(
                f"{Path(path).name}: ref 只用于 CodecOPSD 参考行 LoRA，且必须配合「参考剪枝 = codec」；"
                f"请把它改成 branch，或打开 codec 剪枝。")


_HELP_CACHE: dict[tuple[str, float, int], str] = {}


def cached_help(executable: Path) -> str:
    """`tela render --help` 每次都要起一个进程；同一个引擎文件只问一次。"""
    try:
        stat = Path(executable).stat()
        key = (str(executable), stat.st_mtime, stat.st_size)
    except OSError:
        return cli_help(executable)
    if key not in _HELP_CACHE:
        _HELP_CACHE[key] = cli_help(executable)
    return _HELP_CACHE[key]


def uses_guide(executable: Path, guides) -> bool:
    """这段参考视频会不会被当成「重制引导」（--guide）传：只有引擎支持 --guide 且只接了一段视频时才是。
    0.5.x 没有 --guide，参考视频一律走 --ref。"""
    return len(list(guides)) == 1 and "--guide" in cached_help(executable)


def supports_remake(executable: Path) -> bool:
    """引擎是否支持「重制引导」（--remake）。

    0.6.1 把旧的 --guide 换成了 --remake：引导视频仍然走 --ref，靠 --remake on 打开重制模式。
    """
    return "--remake" in (cached_help(executable) or "")


def supports_pins(executable: Path) -> bool:
    """引擎是否支持「钉帧」（--pins，0.6.1 起）。"""
    return "--pins" in (cached_help(executable) or "")


def supports_keyframe_until(executable: Path) -> bool:
    """引擎是否支持「关键帧截止」（--keyframe-until，0.6.1 起）。"""
    return "--keyframe-until" in (cached_help(executable) or "")


def supports_controlnet(executable: Path) -> bool:
    """引擎是否支持 ControlNet（--controlnet + --control）。

    注意 --controlnet 这个词本身就含 --control，必须按独立参数名匹配，否则会把
    「只有 --controlnet、没有 --control」误判成支持。
    """
    text = cached_help(executable) or ""
    return "--controlnet" in text and re.search(r"--control(?!net)", text) is not None


def format_controlnet(path: Path, strength: float = 1.0, start: float = 0.0, end: float = 1.0) -> str:
    """ControlNet 参数串：<file>[:strength[:start[:end]]]。

    引擎要求：strength 有限且 >= 0；0 <= start <= end <= 1。整段（0~1）时不传 start/end。
    """
    strength = float(strength)
    if not math.isfinite(strength) or strength < 0:
        raise TelaError(f"ControlNet 强度必须是不小于 0 的数，现在是 {strength!r}。")
    start, end = float(start), float(end)
    if not (0.0 <= start <= end <= 1.0):
        raise TelaError(f"ControlNet 的起始/结束必须在 0~1 且起始 ≤ 结束，现在是 {start:g} ~ {end:g}。")
    text = f"{path}:{strength:g}"
    if start != 0.0 or end != 1.0:
        text += f":{start:g}:{end:g}"
    return text


def supports_ref_modifiers(executable: Path) -> bool:
    """引擎是否支持参考修饰符（--ref <path>[:<size>|:match|:max][:w<range>][:prompt]）。"""
    return ":prompt" in (cached_help(executable) or "")


def supports_refmod(executable: Path) -> bool:
    """引擎是否支持参考模块（--refmod <name|path>[:strength[:copies]]）。"""
    return "--refmod" in (cached_help(executable) or "")


_MOD_WINDOW = re.compile(r"^w\d+(?:-\d+|,\d+)?$", re.IGNORECASE)


def normalize_ref_modifiers(text: str, kind: str = "image") -> str:
    """把「参考修饰」文本整理成引擎要的 <size>[:w<range>][:prompt]（不带开头的冒号）。

    kind=image/video：:match 和 :max 只对图片有效（引擎原文：image-only）。
    顺序按引擎语法重排：尺寸/模式 → 窗口 → prompt。
    """
    raw = [token.strip() for token in str(text).replace("：", ":").split(":") if token.strip()]
    if not raw:
        return ""
    size = window = ""
    prompt = False
    for token in raw:
        low = token.lower()
        if low == "prompt":
            if prompt:
                raise TelaError("参考修饰里写了两次 prompt。")
            prompt = True
            continue
        if _MOD_WINDOW.match(low):
            if window:
                raise TelaError(f"参考修饰里写了两个窗口范围（{window} 和 {token}）。")
            window = low
            continue
        if low in ("match", "max") and kind != "image":
            raise TelaError(f":{low} 只对参考图有效（引擎原文：image-only），参考视频不能加。")
        if size:
            raise TelaError(f"参考修饰里写了两个尺寸/模式（{size} 和 {token}）：尺寸、match、max 只能选一个。")
        if any(ch in token for ch in " \t\\/") or len(token) > 32:
            raise TelaError(f"参考修饰条目「{token}」看不懂：写 <尺寸>、match、max、w<范围> 或 prompt。")
        size = low
    return ":".join(part for part in (size, window, "prompt" if prompt else "") if part)


def strip_ref_modifiers(text: str) -> str:
    """从 --ref 的参数里把尾部修饰符切掉，只留路径（原生接口按扩展名分类时用）。"""
    value = str(text)
    match = re.match(
        r"^(.*?\.(?:png|jpe?g|webp|bmp|mp4|mov|mkv|webm|avi|wav|mp3|flac|ogg|m4a|aac))(?::.*)?$",
        value, re.IGNORECASE)
    return match.group(1) if match else value


_REFMOD = re.compile(r"^(.*?)(?::(-?\d+(?:\.\d+)?))?(?::(\d+))?$")


def parse_refmods(text: str) -> list[str]:
    """「参考模块」文本 → 引擎的 --refmod 条目（每行一个 <name|path>[:strength[:copies]]）。"""
    entries: list[str] = []
    for line in str(text).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _REFMOD.match(line)
        head = (match.group(1) or "").strip() if match else line
        if not head:
            raise TelaError(f"参考模块条目「{line}」看不懂：写 <名字或路径>[:强度[:份数]]。")
        strength = match.group(2) if match else None
        copies = match.group(3) if match else None
        if copies is not None and strength is None:
            raise TelaError(f"参考模块条目「{line}」：份数前面必须先写强度。")
        if re.match(r"^[A-Za-z]:[\\/]", head) or "\\" in head or "/" in head:
            if not Path(head).is_file():
                raise TelaError(f"参考模块的权重文件找不到：{head}")
        entry = head
        if strength is not None:
            entry += f":{float(strength):g}"
        if copies is not None:
            entry += f":{int(copies)}"
        entries.append(entry)
    return entries


def validate_controlnet_checkpoint(checkpoint: Path) -> None:
    """ControlNet 的控制块只跑 dit=int8 / bf16；INT4 / NVFP4 基底引擎会直接拒。"""
    name = Path(checkpoint).name.lower()
    if any(token in name for token in ("int4", "nvfp4", "w4a4", "w4a8")):
        raise TelaError(
            f"ControlNet 的控制块只支持 INT8 / BF16 的 DiT，现在选的模型是 {Path(checkpoint).name}（INT4/NVFP4 系）。"
            "换成一个 int8 的 pruned 模型，比如 minimax_h3_ref2va_pruned_int8_convrot.safetensors。")


def parse_pins(text: str, picture_count: int, first_frame=None) -> list[int | None] | None:
    """把「钉帧」文本解析成每张参考图一个帧号（None = 这张不钉）。

    引擎格式：--pins <""|f0,none,...>，条目数必须等于参考图数量。
    返回 None 表示不用传 --pins（没填，或全是 none）。
    """
    raw = [token.strip() for token in str(text).replace("，", ",").replace(" ", ",").split(",")
           if token.strip()]
    if not raw:
        return None
    if len(raw) != int(picture_count):
        raise TelaError(
            f"钉帧要每张参考图写一个条目：现在 {len(raw)} 个条目、{picture_count} 张参考图。"
            "顺序对应参考图1…N，写 f<帧号>（比如 f0、f12）或 none。")
    pins: list[int | None] = []
    for token in raw:
        low = token.lower()
        if low == "none":
            pins.append(None)
            continue
        number = low[1:] if low.startswith("f") else low
        try:
            index = int(number)
        except ValueError:
            raise TelaError(f"钉帧条目「{token}」看不懂：写 f<帧号>（比如 f0、f12）或 none。") from None
        if index < 0:
            raise TelaError(f"钉帧帧号不能是负数：「{token}」。")
        if index == 0 and first_frame is not None:
            raise TelaError("钉帧 f0 会和「首帧」冲突：把首帧拔掉，或改成别的帧号。")
        pins.append(index)
    used = [p for p in pins if p is not None]
    if len(set(used)) != len(used):
        raise TelaError(f"钉帧帧号重复了：{used}。每张参考图要钉不同的帧。")
    if not used:
        return None                       # 引擎：全 none 就别传 --pins
    return pins


def format_pins(pins: list[int | None]) -> str:
    """解析好的钉帧 → 引擎要的文本（f0,none,f12）。"""
    return ",".join("none" if p is None else f"f{p}" for p in pins)


def validate_keyframe_until(value) -> float:
    """「关键帧截止」必须在 0~1 之间。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise TelaError(f"「关键帧截止」的值看不懂：{value!r}（要 0~1 的小数）。") from None
    if not 0.0 <= number <= 1.0:
        raise TelaError(f"「关键帧截止」必须在 0~1 之间，现在是 {number:g}。")
    return number


def build_command(
    *, executable: Path, prompt: str, mode: str, width: int, height: int, frames: int,
    steps: int, seed: int, sampler: str, cfg: float, audio: str, vram_budget: str,
    checkpoint: Path, text_encoder: Path, video_vae: Path, audio_vae: Path,
    output: Path, lora: list[tuple[Path, float, str]] = (),
    pictures: list[Path] = (), guides: list[Path] = (), ref_audios: list[Path] = (),
    first_frame: Path | None = None, last_frame: Path | None = None,
    window_frames: int = 0, window_overlap: int = 0,
    window_blend: str = "auto", window_rope: str = "local",
    speed_flags: list[str] = (),
    ref_tokens: str = "full",
    remake: bool = False,
    pins: str = "",
    keyframe_until: float = 0.0,
    controlnet: str = "",
    control: str = "",
    picture_mods: str = "",
    guide_mods: str = "",
    refmods: list[str] = (),
    prompt_neg: str = "",
) -> list[str]:
    helpers = cached_help(executable)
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
    if prompt_neg:
        if "--prompt-neg" not in helpers:
            raise TelaError(
                "这条 tela 引擎不支持负面提示词（render 帮助里没有 --prompt-neg）："
                "把 CFG 调回 1.0，或用「引擎检测」更新引擎。")
        args.extend(["--prompt-neg", prompt_neg])
    if lora:
        for path, strength, kind in lora:
            args.extend(["--lora", f"{path}:{strength:g}:{kind}"])
    else:
        args.extend(["--lora", "none"])

    for picture in pictures:
        args.extend(["--ref", str(picture) + (f":{picture_mods}" if picture_mods else "")])
    for index, guide in enumerate(guides):
        # 只有一个视频且引擎支持 --guide 时按重制引导传，多个视频走 --ref。
        # 0.6.1 的重制引导（--remake）要求引导视频仍然走 --ref，所以 remake 时不走 --guide。
        if index == 0 and len(guides) == 1 and has_guide and not remake:
            args.extend(["--guide", str(guide)])          # 老引擎的 --guide 不吃修饰符
        else:
            args.extend(["--ref", str(guide) + (f":{guide_mods}" if guide_mods else "")])
    for ref_audio in ref_audios:
        args.extend(["--ref", str(ref_audio)])
    for entry in refmods:
        args.extend(["--refmod", entry])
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
    args.extend(speed_flags)
    if ref_tokens and ref_tokens != "full":
        args.extend(["--ref-tokens", ref_tokens])
    if remake:
        args.extend(["--remake", "on"])
    if pins:
        args.extend(["--pins", pins])
    if keyframe_until and float(keyframe_until) > 0:
        args.extend(["--keyframe-until", f"{float(keyframe_until):g}"])
    if controlnet:
        args.extend(["--controlnet", controlnet])
    if control:
        args.extend(["--control", control])
    return args


def _tail(text: str, limit: int = 1600) -> str:
    return text[-limit:] if len(text) > limit else text


# ------------------------------------------------- 原生接口（拿潜空间用）
# CLI 只能把成片存成 mp4/png，潜空间拿不出来；h3.dll 的 h3_outputs.latent
# 会返回最终视频潜空间 [24, t, h/16, w/16]。同时省掉「写 mp4 再解码回来」。

def native_library(executable: Path) -> Path | None:
    """tela 运行时 bin 目录里的原生库；没有就返回 None（说明这份引擎是 CLI-only）。

    0.5.4 及更早叫 h3.dll / libh3.so（符号 h3_*）；0.5.23 起改叫 tela.dll / libtela.so（符号 tela_*）。
    两代都在时优先 h3.dll（0.5.4 的 h3.dll 已实测可用）。
    """
    bin_dir = Path(executable).parent
    names = ("h3.dll", "tela.dll") if os.name == "nt" else ("libh3.so", "libtela.so")
    for name in names:
        candidate = bin_dir / name
        if candidate.is_file():
            return candidate
    return None


def native_available(executable: Path) -> bool:
    return native_library(executable) is not None


_NATIVE_PROBE_CACHE: dict[tuple[str, float, int], tuple[bool, str]] = {}


def native_probe(executable: Path, env: dict | None = None) -> tuple[bool, str]:
    """真的把原生库加载起来，问 abi 版本和结构体尺寸；对不上就返回 (False, 原因)。

    只加载库、不渲染、不吃显存（一两秒）；结果按「库文件 + 修改时间 + 大小」缓存。
    插件用它在开跑前决定走原生接口还是命令行，免得渲染到一半才发现库对不上。
    """
    library = native_library(executable)
    if library is None:
        return False, "bin 目录里没有原生库"
    try:
        stat = library.stat()
    except OSError as error:
        return False, f"读不到原生库：{error}"
    key = (str(library), stat.st_mtime, stat.st_size)
    if key in _NATIVE_PROBE_CACHE:
        return _NATIVE_PROBE_CACHE[key]
    worker = Path(__file__).with_name("abi_worker.py")
    try:
        process = subprocess.run(
            [sys.executable, str(worker), "--probe", str(Path(executable).parent), library.name],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
            creationflags=CREATE_NO_WINDOW, env={**os.environ, **env} if env else None)
        text = (process.stdout or "") + (process.stderr or "")
        ok = process.returncode == 0
        result = (ok, "" if ok else _tail(text, 400).strip())
    except (OSError, subprocess.TimeoutExpired) as error:
        result = (False, f"探测原生库失败：{error}")
    _NATIVE_PROBE_CACHE[key] = result
    return result


_LATENT_CANVAS_CACHE: dict[tuple[str, float, int], bool] = {}
_LATENT_CANVAS_MARKER = b"latent --canvas"


def _binary_has_marker(path: Path) -> bool:
    """在引擎二进制里找特征字符串（一次 8 MB 读，找到就停）。"""
    try:
        with Path(path).open("rb") as handle:
            while True:
                block = handle.read(8 * 1024 * 1024)
                if not block:
                    return False
                if _LATENT_CANVAS_MARKER in block:
                    return True
    except OSError:
        return False


def supports_latent_canvas(executable: Path) -> bool:
    """引擎是否支持把 H3 潜空间当画布（--canvas x.safetensors）。

    0.5.18 及更早的正式版都只认图片/视频（传 latent 会被丢给 ffmpeg 报
    「Invalid data found」），main 分支才加了 read_latent_canvas。
    这里先看 help 有没有写 latent.safetensors，再直接查二进制的特征字符串；
    结果按「文件 + 修改时间 + 大小」缓存，不会每次都翻一遍几百 MB。
    """
    if "latent.safetensors>" in cached_help(executable).replace(" ", ""):
        return True
    library = native_library(executable) or (Path(executable).parent / "h3.dll")
    parts = []
    for path in (Path(executable), library):
        try:
            stat = path.stat()
            parts.append((str(path), stat.st_mtime, stat.st_size))
        except OSError:
            parts.append((str(path), 0.0, 0))
    key = tuple(parts)
    if key not in _LATENT_CANVAS_CACHE:
        _LATENT_CANVAS_CACHE[key] = _binary_has_marker(Path(executable)) or _binary_has_marker(library)
    return _LATENT_CANVAS_CACHE[key]


def cli_to_engine_options(args: list[str]) -> tuple[list[str], list[str]]:
    """把 build_command() 拼好的 argv 翻成原生接口的 key=value。

    prompt / 尺寸 / 帧数 / 种子 / cfg 和 -o 走 h3_inputs，不进 options；
    --ref / --guide 单独返回，由调用方按扩展名分成参考图、参考视频、参考音频。
    """
    options: list[str] = []
    refs: list[str] = []
    skip_with_value = {"--prompt", "--prompt-neg", "--width", "--height", "--frames", "--seed", "--cfg"}
    i = 0
    while i < len(args):
        token = args[i]
        if token in ("-o", "--output"):
            i += 2
            continue
        if token in skip_with_value:
            i += 2
            continue
        if token in ("--ref", "--guide", "--sheet"):
            if i + 1 < len(args):
                refs.append(args[i + 1])
            i += 2
            continue
        if token == "render":
            i += 1
            continue
        if token.startswith("--"):
            key = token[2:]
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                options.append(f"{key}={args[i + 1]}")
                i += 2
            else:
                options.append(f"{key}=on")
                i += 1
            continue
        i += 1                                    # 可执行文件路径之类的杂项
    return options, refs


_PICTURE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_GUIDE_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
_AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}


def split_refs(refs: list[str]) -> tuple[list[str], list[str], list[str]]:
    """按扩展名把 --ref 拆成 参考图 / 参考视频 / 参考音频（和 tela CLI 的判法一致）。"""
    pictures, guides, audios = [], [], []
    for item in refs:
        item = strip_ref_modifiers(item)
        suffix = Path(item).suffix.lower()
        if suffix in _PICTURE_EXT:
            pictures.append(item)
        elif suffix in _GUIDE_EXT:
            guides.append(item)
        elif suffix in _AUDIO_EXT:
            audios.append(item)
        else:
            raise TelaError(f"参考素材的扩展名不认识：{item}")
    return pictures, guides, audios


def _probe_video(path: Path) -> dict:
    result = subprocess.run(
        [_ffprobe(), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames", "-of", "json", str(path)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=60,
        creationflags=CREATE_NO_WINDOW,
    )
    try:
        stream = json.loads(result.stdout or "{}")["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise TelaError(f"读不出参考视频的尺寸：{path}（{result.stderr[:200]}）") from error
    fps = 0.0
    # tela 自己优先用 avg_frame_rate，其次 r_frame_rate；这里照抄，挑帧才挑得一样
    for field in ("avg_frame_rate", "r_frame_rate"):
        raw_rate = str(stream.get(field) or "")
        if "/" in raw_rate:
            try:
                num, den = raw_rate.split("/", 1)
                if float(den) > 0 and float(num) > 0:
                    fps = float(num) / float(den)
                    break
            except (ValueError, ZeroDivisionError):
                continue
    return {"width": width, "height": height, "fps": fps if fps > 0 else float(H3_FPS)}


def _probe_audio_rate(path: Path) -> int:
    result = subprocess.run(
        [_ffprobe(), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
         "-of", "csv=p=0", str(path)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=60,
        creationflags=CREATE_NO_WINDOW,
    )
    try:
        rate = int((result.stdout or "").strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0
    return rate if rate > 0 else 0


def pick_guide_frames(source_frames: int, source_fps: float, target_fps: float = H3_FPS) -> list[int]:
    """照 tela 的 pick_frames()：按时间等距取样，把 source_fps 的帧挑成 target_fps。

    参考视频 30/25 fps 时引擎要求 guide fps 必须是出片 fps，所以必须先挑帧再喂。
    这个算法和引擎逐行一致，挑出来的帧才和 CLI 相同。
    """
    if source_frames <= 0 or source_fps <= 0 or target_fps <= 0:
        return []
    base = 1.0 / source_fps
    step = 1.0 / target_fps
    picked: list[int] = []
    current = 0
    clock = step
    while True:
        if clock < step:
            current += 1
            if current >= source_frames:
                break
            clock += base
        if clock < step:
            continue
        clock -= step
        picked.append(current)
    return picked


def _decode_video_rgb(path: Path, target: Path, max_frames: int) -> dict:
    """参考视频 → raw RGB24（原生接口要的是像素，不是文件路径）。

    和 CLI 的 read_clip 一致：先按原始帧率解码前 max_frames×（原 fps/24）+2 帧，
    再按 24 fps 等距挑帧；不这么做，动作片段的取法与 CLI 不同，画面会对不上。
    """
    info = _probe_video(path)
    source_fps = info["fps"]
    source_limit = int(math.ceil(max_frames * source_fps / H3_FPS)) + 2 if max_frames > 0 else 0
    raw = target.with_suffix(".source.rgb")
    arguments = [_ffmpeg(), "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24"]
    if source_limit > 0:
        arguments += ["-frames:v", str(source_limit)]
    arguments += ["-y", str(raw)]
    result = subprocess.run(arguments, capture_output=True, timeout=1800, creationflags=CREATE_NO_WINDOW)
    if result.returncode != 0 or not raw.is_file():
        raise TelaError(f"参考视频解码失败：{path}（{result.stderr.decode('utf-8', 'replace')[:300]}）")
    frame_bytes = info["width"] * info["height"] * 3
    source_frames = raw.stat().st_size // frame_bytes
    if source_frames <= 0:
        raw.unlink(missing_ok=True)
        raise TelaError(f"参考视频里没有解出画面：{path}")
    picked = pick_guide_frames(source_frames, source_fps, H3_FPS)
    if max_frames > 0 and len(picked) > max_frames:
        picked = picked[:max_frames]
    if not picked:
        raw.unlink(missing_ok=True)
        raise TelaError(f"参考视频挑不出 24 fps 的帧：{path}")
    try:
        with raw.open("rb") as source, target.open("wb") as sink:
            for index in picked:
                source.seek(index * frame_bytes)
                chunk = source.read(frame_bytes)
                if len(chunk) != frame_bytes:
                    raise TelaError(f"参考视频第 {index} 帧读不全：{path}")
                sink.write(chunk)
    finally:
        raw.unlink(missing_ok=True)
    info["frames"] = len(picked)
    info["fps"] = float(H3_FPS)
    info["rgb"] = str(target)
    return info


def _decode_audio_f32(path: Path, target: Path, rate: int = 0) -> dict | None:
    """音轨 → raw float32 交错立体声；没有音轨返回 None。

    采样率用源文件的（tela 的 read_pcm 也这么做），不做二次重采样。
    """
    source_rate = rate or _probe_audio_rate(path)
    if source_rate <= 0:
        return None
    result = subprocess.run(
        [_ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(source_rate),
         "-f", "f32le", "-y", str(target)],
        capture_output=True, timeout=1800, creationflags=CREATE_NO_WINDOW,
    )
    if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        return None
    return {"pcm": str(target), "rate": source_rate, "channels": 2}


def _write_mp4(frames_bin: Path, width: int, height: int, frames: int, fps: float,
               audio: dict | None, output: Path) -> None:
    """原生接口只给原始像素，mp4 自己封（和 tela 一样 libx264 / crf 16 / yuv420p）。"""
    arguments = [
        _ffmpeg(), "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:g}",
        "-i", str(frames_bin),
    ]
    if audio:
        arguments += ["-f", "f32le", "-ar", str(audio["rate"]), "-ac", "2", "-i", audio["path"]]
    arguments += ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]
    if audio:
        # 音轨比画面短是常事；用 -t 卡时长，绝不能用 -shortest（会按音频长度砍掉最后一帧）
        arguments += ["-c:a", "aac", "-b:a", "192k", "-t", f"{frames / max(1e-6, fps):.6f}"]
    arguments += [str(output)]
    result = subprocess.run(arguments, capture_output=True, timeout=3600, creationflags=CREATE_NO_WINDOW)
    if result.returncode != 0 or not output.is_file():
        raise TelaError("把画面封装成 mp4 失败：" + result.stderr.decode("utf-8", "replace")[:400])


_PATH_OPTION_KEYS = ("checkpoint", "text-encoder", "video-vae", "video-vae-decode", "audio-vae",
                     "canvas", "first-frame", "last-frame", "dwd-adapter", "mask", "preset", "lora")
_LORA_KINDS = ("fold", "branch", "ref")


def _split_lora_option(value: str) -> tuple[str, str]:
    """把 `路径:强度:挂法` 拆成 (路径, 后缀)；路径里的盘符冒号不受影响（从右往左拆）。"""
    parts = value.rsplit(":", 2)
    if len(parts) == 3 and parts[2] in _LORA_KINDS:
        try:
            float(parts[1])
        except ValueError:
            return value, ""
        return parts[0], f":{parts[1]}:{parts[2]}"
    return value, ""


def _ascii_asset_dir(work: Path) -> Path:
    """英文别名的落脚目录：必须整条路径都是 ASCII，否则引擎照样读不到。"""
    candidates = [work / "ascii_assets", Path(tempfile.gettempdir()) / "dsai_h3_tela_ascii"]
    system_root = os.environ.get("SystemRoot") or os.environ.get("windir")
    if system_root:
        candidates.append(Path(system_root) / "Temp" / "dsai_h3_tela_ascii")
    for candidate in candidates:
        if not str(candidate.resolve() if candidate.exists() else candidate).isascii():
            continue
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            continue
    raise TelaError(
        "模型/临时目录路径里有中文，原生接口读不了，又找不到纯英文的临时目录。"
        "请把 ComfyUI 装到英文目录，或设环境变量 H3_TELA_CLI=1 改用命令行模式。")


def _ascii_alias(path: Path, work: Path) -> Path:
    """给非 ASCII 路径做一个纯英文别名。

    原生接口（h3.dll）内部按 ANSI 打开文件，中文目录（比如 `loras\\H3\\加速`）会变成乱码 → `LoRA not found`。
    同盘用硬链接（瞬时、不占空间），跨盘才真复制。别名放在临时目录里，跑完随工作目录一起删。
    """
    alias_dir = _ascii_asset_dir(work)
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
    alias = alias_dir / f"asset_{digest}{path.suffix.lower()}"
    if alias.is_file() and alias.stat().st_size == path.stat().st_size:
        return alias
    try:
        os.link(path, alias)                      # 同盘硬链接：不复制数据
    except OSError:
        try:
            os.link(path, alias)
        except OSError:
            shutil.copy2(path, alias)             # 跨盘只能复制
            log(f"路径含中文且不在同一个盘，已复制一份临时副本：{path.name}")
    return alias


def _ascii_option_paths(options: list[str], work: Path) -> list[str]:
    """把引擎参数里的非 ASCII 文件路径换成纯英文别名（原生接口读不了中文路径）。"""
    result: list[str] = []
    for option in options:
        key, sep, value = option.partition("=")
        if not sep or key not in _PATH_OPTION_KEYS or not value:
            result.append(option)
            continue
        if key == "lora":
            raw, suffix = _split_lora_option(value)
        else:
            raw, suffix = value, ""
        path = Path(raw)
        if str(path).isascii() or not path.is_file():
            result.append(option)
            continue
        alias = _ascii_alias(path, work)
        log(f"路径含中文，已给引擎一个英文别名：{path.name} → {alias.name}")
        result.append(f"{key}={alias}{suffix}")
    return result


def render_via_abi(*, executable: Path, args: list[str], prompt: str, width: int, height: int,
                   frames: int, seed: int, cfg: float, output: Path, log_path: Path,
                   env: dict | None = None, progress=None, read_limit: int = 0,
                   work: Path | None = None, extra_options: list[str] = (),
                   prompt_neg: str = "") -> dict:
    """用原生接口跑一次渲染，返回画面 / 声音 / 潜空间。

    返回 dict: images(IMAGEnp) audio(dict) latent(numpy [24,t,h,w]) frames/width/height/timings
    """
    import numpy as np

    work = Path(work or output.parent)
    work.mkdir(parents=True, exist_ok=True)
    options, refs = cli_to_engine_options(args)
    if any(strip_ref_modifiers(ref) != ref for ref in refs):
        log("原生接口不支持参考修饰符（:match / :w… / :prompt），已忽略；"
            "需要修饰符就设环境变量 H3_TELA_CLI=1 走命令行。")
    pictures, guides, audios = split_refs(refs)
    runtime_root = Path(executable).parent.parent
    tokenizer = runtime_root / "assets" / "qwen2-tokenizer"
    if tokenizer.is_dir():
        options.append("tokenizer=" + str(tokenizer))
    options.extend(extra_options)
    # 原生接口按 ANSI 打开文件：中文目录（loras\H3\加速）会读不到，先换成英文别名
    options = _ascii_option_paths(options, work)

    library = native_library(executable)
    config = {
        "bin": str(Path(executable).parent),
        "library": library.name if library else None,
        "options": options,
        "prompt": prompt, "prompt_neg": prompt_neg,
        "width": int(width), "height": int(height), "frames": int(frames),
        "seed": int(seed), "cfg": float(cfg), "steps": 0,
        "pictures": [{"path": str(pictures_item)} for pictures_item in pictures],
        "guides": [], "audio_refs": [],
        "progress": str(work / "abi_progress.json"),
        "out": str(work / "abi_out"),
    }
    for index, picture in enumerate(config["pictures"]):
        if not Path(picture["path"]).is_file():
            raise TelaError(f"参考图不见了：{picture['path']}")
    max_clip_frames = int(frames) + 32 if frames else 0
    for index, guide in enumerate(guides, start=1):
        info = _decode_video_rgb(Path(guide), work / f"guide_{index}.rgb", max_clip_frames)
        sound = _decode_audio_f32(Path(guide), work / f"guide_{index}.f32")
        config["guides"].append({
            "rgb": info["rgb"], "width": info["width"], "height": info["height"],
            "frames": info["frames"], "fps": info["fps"], "megapixels": 0.0,
            "audio": sound["pcm"] if sound else None,
            "audio_rate": sound["rate"] if sound else 32000,
            "audio_channels": sound["channels"] if sound else 2,
        })
    for index, audio in enumerate(audios, start=1):
        sound = _decode_audio_f32(Path(audio), work / f"ref_audio_{index}.f32")
        if sound is None:
            raise TelaError(f"参考音频里没有声音：{audio}")
        config["audio_refs"].append(sound)

    config_path = work / "abi_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    worker = Path(__file__).with_name("abi_worker.py")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    child_env = {**os.environ, **env} if env else None
    started = time.time()
    progress_path = work / "abi_progress.json"
    with log_path.open("wb") as sink:
        try:
            process = subprocess.Popen(
                [sys.executable, str(worker), str(config_path)],
                stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT,
                creationflags=CREATE_NO_WINDOW, env=child_env,
            )
        except OSError as error:
            raise TelaError(f"启动原生渲染失败：{error}") from error
        try:
            while process.poll() is None:
                time.sleep(0.5)
                if progress:
                    progress(_read_progress(progress_path))
        except BaseException:
            process.kill()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
            raise
    text = log_path.read_text(encoding="utf-8", errors="replace")
    report_path = work / "abi_out" / "report.json"
    report = {}
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}
    if process.returncode != 0 or not report.get("ok"):
        detail = report.get("error") or _tail(text)
        raise TelaError(f"tela 原生渲染失败：{detail}\n{_tail(text, 800)}")
    log(f"tela 原生接口完成，用时 {time.time() - started:.1f} 秒；日志：{log_path}")
    for line in text.splitlines():
        if line.startswith(("[tela:perf]", "dit_load ", "decode ")):
            log("  " + line)

    shapes = report.get("frames") or {}
    if not shapes:
        raise TelaError("原生接口没有返回画面。")
    frame_count = int(shapes["count"])
    frame_width, frame_height = int(shapes["width"]), int(shapes["height"])
    raw = np.fromfile(shapes["path"], dtype=np.uint8)
    if raw.size < frame_count * frame_width * frame_height * 3:
        raise TelaError("原生接口回传的画面数据不完整。")
    pixels = raw[: frame_count * frame_width * frame_height * 3].reshape(
        frame_count, frame_height, frame_width, 3)
    limit = int(read_limit or 0)
    if limit and frame_count > limit:
        pixels = pixels[:limit]
        frame_count = limit
    images = pixels.astype(np.float32) / 255.0

    audio_block = report.get("audio")
    seconds = frame_count / float(report.get("fps") or H3_FPS)
    if audio_block:
        samples = int(audio_block["samples"])
        wave = np.fromfile(audio_block["path"], dtype="<f4")
        wave = wave[: samples * 2].reshape(-1, 2).T
        rate = int(audio_block["rate"])
        if limit and frame_count < int(shapes["count"]):
            wave = wave[:, : int(rate * seconds)]
        audio_value = {"waveform": wave[None, ...], "sample_rate": rate}
    else:
        audio_value = {"waveform": np.zeros((1, 2, int(32000 * seconds)), dtype=np.float32),
                       "sample_rate": 32000}

    latent_value = None
    latent_block = report.get("latent")
    if latent_block:
        latent_value = np.load(latent_block["path"])
    elif report.get("latent_error"):
        log("潜空间取不回来：" + report["latent_error"])

    audio_files = None
    if audio_block:
        audio_files = {"path": audio_block["path"], "rate": int(audio_block["rate"])}
    _write_mp4(Path(shapes["path"]), frame_width, frame_height, int(shapes["count"]),
               float(report.get("fps") or H3_FPS), audio_files, output)

    return {"images": images, "audio": audio_value, "latent": latent_value,
            "width": frame_width, "height": frame_height, "frames": int(shapes["count"]),
            "timings": report.get("timings") or {}}


def _read_progress(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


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

def read_mp4(path: Path, max_frames: int = 0, progress=None):
    """把成片读回成 IMAGE 批次 + AUDIO。

    缓冲按 ffprobe 报的帧数一次分配（以前是先攒一串帧再 np.stack，峰值内存翻倍）。
    max_frames>0 时只读前 max_frames 帧（提前收掉 ffmpeg，不算失败）；
    progress 每 8 帧回调一次，用来响应 ComfyUI 的取消。
    """
    import numpy as np

    path = Path(path)
    if not path.is_file():
        raise TelaError(f"渲染结果文件不存在：{path}")

    probe = subprocess.run(
        [_ffprobe(), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,nb_frames", "-of", "json", str(path)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=60,
        creationflags=CREATE_NO_WINDOW,
    )
    try:
        stream = json.loads(probe.stdout or "{}")["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise TelaError(f"Could not read output size: {path} ({probe.stderr[:200]})") from error
    reported = str(stream.get("nb_frames") or "")
    total = int(reported) if reported.isdigit() else 0
    limit = max(0, int(max_frames or 0))
    if limit and total:
        total = min(total, limit)

    frame_bytes = width * height * 3
    blocks: list = []

    def new_block(count: int):
        try:
            block = np.empty((count, height, width, 3), dtype=np.float32)
        except (MemoryError, ValueError) as error:
            need = readback_memory_mb(width, height, max(count, filled + 1))
            raise TelaError(
                f"内存不够读回成片：需要约 {need} MB（{count} 帧 {width}x{height}）。"
                "请缩短时长、降低分辨率，或在「回读帧数上限」里填一个较小的帧数。"
            ) from error
        blocks.append(block)
        return block

    filled = 0
    truncated = False
    error_log = tempfile.TemporaryFile()
    # 逐帧读，别把整段原始像素一次性读进内存（124 帧 1080p 会到几个 GB）
    process = subprocess.Popen(
        [_ffmpeg(), "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=error_log, creationflags=CREATE_NO_WINDOW,
    )
    try:
        block = new_block(total) if total else None
        while True:
            if limit and filled >= limit:
                truncated = True
                break
            chunk = process.stdout.read(frame_bytes)
            if not chunk or len(chunk) < frame_bytes:
                break
            frame = np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, 3)
            if block is None or filled >= sum(b.shape[0] for b in blocks):
                # ffprobe 没报帧数，或实际帧数比它报的多：再开一块接着放
                block = new_block(max(16, filled // 2))
            offset = filled - sum(b.shape[0] for b in blocks[:-1])
            block[offset] = frame
            block[offset] *= 1.0 / 255.0
            filled += 1
            if progress and filled % 8 == 0:
                progress()
        if not truncated:
            process.wait(timeout=600)
    finally:
        if process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
        if process.stdout:
            process.stdout.close()
        error_log.seek(0)
        detail = error_log.read().decode("utf-8", "replace")[:400]
        error_log.close()
    if not truncated and process.returncode != 0:
        raise TelaError(f"Frame extraction failed: {detail}")
    if not filled:
        raise TelaError("The rendered file has no frames.")
    if len(blocks) == 1:
        frames = blocks[0]
        if filled < frames.shape[0]:
            frames.resize((filled, height, width, 3), refcheck=False)
    else:
        used = sum(b.shape[0] for b in blocks[:-1])
        frames = np.concatenate(blocks[:-1] + [blocks[-1][: filled - used]])
    if truncated:
        log(f"读回成片：只读前 {filled} 帧（回读帧数上限），后面的帧没有读进内存")

    kept_seconds = filled / H3_FPS
    audio = subprocess.run(
        [_ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", "44100",
         "-f", "f32le", "-"],
        capture_output=True, timeout=600, creationflags=CREATE_NO_WINDOW,
    )
    samples = audio.stdout if audio.returncode == 0 else b""
    if truncated and samples:
        samples = samples[: int(44100 * kept_seconds) * 2 * 4]
    wave = None
    if samples:
        wav = np.frombuffer(samples, dtype=np.float32).copy()
        if wav.size >= 2:
            wav = wav[: (wav.size // 2) * 2].reshape(-1, 2).T
            wave = wav
    if wave is None:
        wave = np.zeros((2, int(44100 * kept_seconds)), dtype=np.float32)

    import torch
    return torch.from_numpy(frames), {"waveform": torch.from_numpy(wave).unsqueeze(0), "sample_rate": 44100}
