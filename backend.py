"""Run the tela CLI and turn its MP4 into ComfyUI IMAGE / AUDIO values."""

from __future__ import annotations

import json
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
    if ref_audios:
        raise TelaError("沿用参考原声（forced）只能有一路声音：参考音频和参考视频的原声不能同时用，"
                        "请改成「生成声音」。")
    if len(guides) != 1:
        raise TelaError(f"沿用参考原声（forced）需要恰好接 1 段参考视频（现在 {len(guides)} 段）；"
                        "没有视频或有多段视频时请用「生成声音」。")
    if not video_has_audio(guides[0]):
        raise TelaError(f"参考视频 {Path(guides[0]).name} 没有音轨，没法沿用原声；请用「生成声音」。")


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
    args.extend(speed_flags)
    if ref_tokens and ref_tokens != "full":
        args.extend(["--ref-tokens", ref_tokens])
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
