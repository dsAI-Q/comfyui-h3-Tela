"""调用 tela 自带的原生接口跑一次渲染（0.5.4 及更早：h3.dll / libh3.so + h3_*；0.5.23 起：tela.dll / libtela.so + tela_*）。

为什么不用 CLI：tela 的命令行只能把成片存成 mp4/png，**潜空间（latent）拿不出来**；
只有原生接口的 `h3_outputs.latent` 会返回最终视频潜空间。顺带还能省掉
「写 mp4 → 再解码回来」这一来一回的时间和内存。

本文件是子进程入口，由 backend.render_via_abi() 启动：
    python abi_worker.py <config.json>
引擎崩了只会带走这个子进程，不会把 ComfyUI 一起弄死。

config.json（全部由父进程准备好，路径都是绝对路径）：
    bin             tela 运行时的 bin 目录（h3.dll / tela.dll 所在）
    options         ["key=value", ...] 引擎参数（和 CLI 的 --key value 一一对应）
    prompt / prompt_neg / width / height / frames / seed / cfg
    pictures        [{"path": png}]                    参考图 <Picture 1..N>
    guides          [{"rgb": raw_rgb24, "width","height","frames","fps",
                      "audio": raw_f32 | null, "audio_rate", "audio_channels"}]
    audio_refs      [{"pcm": raw_f32, "rate", "channels"}]
    progress        进度 json 的路径（每秒写一次，父进程轮询）
    out             产物目录

产物：
    frames.bin      RGB24 [frames, h, w]
    audio.f32       立体声 float32 交错 [samples, 2]
    latent.npy      float32 [c, t, h, w]
    report.json     形状、耗时、错误信息
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
import traceback
from ctypes import POINTER, c_char_p, c_double, c_float, c_int, c_size_t, c_uint8, c_uint64, c_void_p


# --------------------------------------------------------------------- 结构体
# 字段顺序照抄引擎自带的 include/h3/engine.h；两代 ABI 都要认，
# 因为有人机器上还留着 0.5.4（abi 4），新版是 abi 5。

class PictureV4(ctypes.Structure):
    _fields_ = [("rgb", POINTER(c_uint8)), ("width", c_int), ("height", c_int), ("megapixels", c_double)]


class PictureV5(ctypes.Structure):
    _fields_ = [("rgb", POINTER(c_uint8)), ("width", c_int), ("height", c_int), ("megapixels", c_double),
                ("window_mask", c_uint64)]


class VideoV4(ctypes.Structure):
    _fields_ = [("rgb", POINTER(c_uint8)), ("frames", c_int), ("width", c_int), ("height", c_int),
                ("fps", c_float), ("megapixels", c_double), ("audio", POINTER(c_float)),
                ("audio_samples", c_int), ("audio_rate", c_int), ("audio_channels", c_int)]


class VideoV5(ctypes.Structure):
    _fields_ = [("rgb", POINTER(c_uint8)), ("frames", c_int), ("width", c_int), ("height", c_int),
                ("fps", c_float), ("megapixels", c_double), ("audio", POINTER(c_float)),
                ("audio_samples", c_int), ("audio_rate", c_int), ("audio_channels", c_int),
                ("window_mask", c_uint64)]


class AudioRefV5(ctypes.Structure):
    _fields_ = [("pcm", POINTER(c_float)), ("samples", c_int), ("rate", c_int), ("channels", c_int)]


def make_inputs(picture, video, audio_ref, v5: bool):
    fields = [
        ("guide", POINTER(c_uint8)), ("guide_frames", c_int), ("guide_width", c_int), ("guide_height", c_int),
        ("guide_fps", c_float),
        ("sheet", POINTER(c_uint8)), ("sheet_width", c_int), ("sheet_height", c_int),
        ("prompt", c_char_p),
        ("audio", POINTER(c_float)), ("audio_samples", c_int), ("audio_rate", c_int), ("audio_channels", c_int),
        ("width", c_int), ("height", c_int), ("frames", c_int),
        ("seed", c_uint64),
        ("request", c_char_p),
        ("sheets", POINTER(picture)), ("sheet_count", c_int),
        ("prompt_neg", c_char_p),
        ("cfg_scale", c_float),
        ("guides", POINTER(video)), ("guide_count", c_int),
    ]
    if v5:
        fields += [("audio_refs", POINTER(audio_ref)), ("audio_ref_count", c_int)]

    class Inputs(ctypes.Structure):
        _fields_ = fields

    return Inputs


class Outputs(ctypes.Structure):
    _fields_ = [
        ("frames", POINTER(c_uint8)), ("frame_count", c_int), ("width", c_int), ("height", c_int),
        ("audio", POINTER(c_float)), ("audio_samples", c_int), ("audio_rate", c_int),
        ("latent", POINTER(c_float)), ("latent_floats", c_size_t),
        ("is_cache_hit", c_int),
        ("encode_ms", c_double), ("pack_ms", c_double), ("sample_ms", c_double),
        ("decode_ms", c_double), ("restore_ms", c_double),
        ("step_ms", POINTER(c_double)), ("steps", c_int), ("peak_bytes", c_size_t),
    ]


class OutputSpec(ctypes.Structure):
    _fields_ = [("fps", c_float), ("latent_c", c_int), ("latent_t", c_int),
                ("latent_h", c_int), ("latent_w", c_int), ("family", c_char_p)]


class ProgressEvent(ctypes.Structure):
    _fields_ = [
        ("stage", c_int),
        ("step", c_int), ("steps", c_int),
        ("block", c_int), ("blocks", c_int),
        ("frames", c_int), ("width", c_int), ("height", c_int),
        ("video_t", c_int), ("video_h", c_int), ("video_w", c_int),
        ("packed_rows", c_int),
        ("resident_blocks", c_int), ("total_blocks", c_int),
        ("is_spark", c_int),
        ("spark_topk", c_float),
        ("cc", c_int),
        ("gpu_name", c_char_p),
        ("quant", c_char_p),
        ("vram_budget", c_size_t),
        ("stream_bytes", c_size_t),
        ("stage_ms", c_double),
        ("encode_ms", c_double), ("dit_ms", c_double), ("decode_ms", c_double),
        ("denoised", POINTER(c_float)),
        ("is_device", c_int),
        ("cuda_stream", c_void_p),
        ("label", c_char_p),
        ("decoded_rgb", POINTER(c_uint8)),
        ("decoded_w", c_int), ("decoded_h", c_int),
        ("latent_channels", c_int),
        ("step_tflops", c_double),
    ]


STAGES = {0: "encode", 1: "encode", 2: "sample", 3: "block", 4: "step", 5: "decode",
          6: "decode", 7: "done", 8: "calibrate"}


# --------------------------------------------------------------------- 引擎
def _library_and_prefix(bin_dir: str, requested: str | None = None) -> tuple[str, str]:
    """bin 目录里用哪个原生库、符号前缀是什么。

    0.5.4 及更早：h3.dll / libh3.so，符号 h3_*；0.5.23 起改叫 tela.dll / libtela.so，符号 tela_*。
    两代都在时优先 h3.dll（0.5.4 的 h3.dll 已实测可用）。
    """
    names = (("h3.dll", "h3_"), ("tela.dll", "tela_")) if sys.platform == "win32" \
        else (("libh3.so", "h3_"), ("libtela.so", "tela_"))
    if requested:
        for name, prefix in names:
            if name == requested:
                return name, prefix
    for name, prefix in names:
        if os.path.isfile(os.path.join(bin_dir, name)):
            return name, prefix
    raise RuntimeError(f"{bin_dir} 里没有原生库（h3.dll / tela.dll / libh3.so / libtela.so）")


class Engine:
    def __init__(self, bin_dir: str, library: str | None = None):
        name, prefix = _library_and_prefix(bin_dir, library)
        self.library, self.prefix = name, prefix
        path = os.path.join(bin_dir, name)
        if sys.platform == "win32":
            os.add_dll_directory(bin_dir)
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
            self.lib = ctypes.WinDLL(path)
        else:
            self.lib = ctypes.CDLL(path)
        lib = self.lib

        def fn(symbol: str):
            try:
                return getattr(lib, prefix + symbol)
            except AttributeError as error:
                raise RuntimeError(f"{name} 里没有 {prefix}{symbol}：这份引擎的原生接口和插件对不上") from error

        self._fn = fn
        fn("abi_version").restype = ctypes.c_uint32
        for symbol in ("inputs", "outputs", "picture", "video", "output_spec"):
            fn(symbol + "_bytes").restype = c_size_t
        fn("error").restype = c_char_p
        fn("error").argtypes = [c_void_p]
        fn("open_ex").restype = c_void_p
        fn("open_ex").argtypes = [POINTER(c_char_p), c_int, c_void_p, c_void_p]
        fn("render").restype = c_int
        fn("render").argtypes = [c_void_p, ctypes.c_void_p, POINTER(Outputs)]
        fn("close").argtypes = [c_void_p]
        fn("get_output_spec").restype = c_int
        fn("get_output_spec").argtypes = [c_void_p, POINTER(OutputSpec)]
        self.abi = int(fn("abi_version")())
        if self.abi not in (4, 5):
            raise RuntimeError(
                f"这个 tela 的原生接口是 abi v{self.abi}，本插件只认 v4/v5。"
                "请用「dsai H3 Tela 引擎检测」节点把引擎安装或更新到最新正式版。")
        self.v5 = self.abi >= 5
        self.Picture = PictureV5 if self.v5 else PictureV4
        self.Video = VideoV5 if self.v5 else VideoV4
        self.Inputs = make_inputs(self.Picture, self.Video, AudioRefV5, self.v5)
        self.handle = None
        self._progress = None

    def check_sizes(self) -> None:
        pairs = [
            ("inputs", ctypes.sizeof(self.Inputs), self._fn("inputs_bytes")()),
            ("outputs", ctypes.sizeof(Outputs), self._fn("outputs_bytes")()),
            ("picture", ctypes.sizeof(self.Picture), self._fn("picture_bytes")()),
            ("video", ctypes.sizeof(self.Video), self._fn("video_bytes")()),
            ("output_spec", ctypes.sizeof(OutputSpec), self._fn("output_spec_bytes")()),
        ]
        # 进度事件 / 音频引用：引擎导出同名 *_bytes 才比（0.5.4 没有 audio_ref）
        for symbol, mine in (("progress_event", ctypes.sizeof(ProgressEvent)),
                             ("audio_ref", ctypes.sizeof(AudioRefV5))):
            if symbol == "audio_ref" and not self.v5:
                continue
            try:
                size_fn = self._fn(symbol + "_bytes")
            except RuntimeError:
                continue
            size_fn.restype = c_size_t
            pairs.append((symbol, mine, int(size_fn())))
        bad = [f"{n}: python {a} != engine {b}" for n, a, b in pairs if a != b]
        if bad:
            raise RuntimeError("原生接口结构体对不上，插件需要更新：" + "；".join(bad))

    def open(self, options, progress_path=None, total_hint=0):
        if progress_path:
            self._write_path = progress_path
            self._last = 0.0
            self._total = total_hint

            def callback(_ctx, event):
                self._on_progress(event)

            self._progress = ctypes.CFUNCTYPE(None, c_void_p, POINTER(ProgressEvent))(callback)
            callback_fn = ctypes.cast(self._progress, c_void_p)
        else:
            callback_fn = None
        pairs = (c_char_p * len(options))(*[str(o).encode("utf-8") for o in options])
        self.handle = self._fn("open_ex")(pairs, len(options), callback_fn, None)
        if not self.handle:
            raise RuntimeError(self._fn("error")(None).decode("utf-8", "replace"))

    def _on_progress(self, event):
        now = time.time()
        if now - self._last < 0.5:
            return
        self._last = now
        e = event.contents
        stage = STAGES.get(int(e.stage), "render")
        payload = {"stage": stage, "step": int(e.step), "steps": int(e.steps) or self._total,
                   "frames": int(e.frames), "width": int(e.width), "height": int(e.height),
                   "blocks": int(e.blocks), "total_blocks": int(e.total_blocks),
                   "encode_ms": round(float(e.encode_ms), 1), "dit_ms": round(float(e.dit_ms), 1),
                   "stream_bytes": int(e.stream_bytes), "resident_blocks": int(e.resident_blocks)}
        try:
            with open(self._write_path, "w", encoding="utf-8") as fp:
                json.dump(payload, fp)
        except OSError:
            pass

    def render(self, inputs):
        outputs = Outputs()
        code = self._fn("render")(self.handle, ctypes.byref(inputs), ctypes.byref(outputs))
        if code != 0:
            raise RuntimeError(self._fn("error")(self.handle).decode("utf-8", "replace"))
        return outputs

    def spec(self):
        spec = OutputSpec()
        self._fn("get_output_spec")(self.handle, ctypes.byref(spec))
        return spec

    def close(self):
        if self.handle:
            self._fn("close")(self.handle)
            self.handle = None


# --------------------------------------------------------------------- 输入
def _read_rgb(path: str, width: int, height: int, frames: int, crop=None):
    """读父进程转好的 raw RGB24（可选按帧数截断）。"""
    import numpy as np

    data = np.fromfile(path, dtype=np.uint8)
    have = data.size // (width * height * 3)
    if frames and have > frames:
        have = frames
    return data[: have * width * height * 3]


def _read_png(path: str):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb)


def _read_pcm(path: str):
    import numpy as np

    return np.fromfile(path, dtype="<f4")


def build_inputs(engine: Engine, config: dict, keep: list):
    """把 config 里的素材读进内存，返回 (h3_inputs, 需要保活的引用列表)。"""
    Inputs = engine.Inputs
    Picture = engine.Picture
    Video = engine.Video
    inputs = Inputs()
    prompt = (config.get("prompt") or "").encode("utf-8")
    keep.append(prompt)
    inputs.prompt = prompt
    neg = (config.get("prompt_neg") or "").encode("utf-8")
    if neg:
        keep.append(neg)
        inputs.prompt_neg = neg
    inputs.width = int(config.get("width") or 0)
    inputs.height = int(config.get("height") or 0)
    inputs.frames = int(config.get("frames") or 0)
    inputs.seed = int(config.get("seed") or 0)
    inputs.cfg_scale = float(config.get("cfg") or 0.0)

    pictures = config.get("pictures") or []
    if pictures:
        sheet_views = (Picture * len(pictures))()
        keep.append(sheet_views)
        for index, item in enumerate(pictures):
            rgb = _read_png(item["path"])
            buf = rgb.ctypes.data_as(POINTER(c_uint8))
            keep.append(rgb)
            view = Picture()
            view.rgb = buf
            view.width = int(rgb.shape[1])
            view.height = int(rgb.shape[0])
            view.megapixels = float(item.get("megapixels") or 0.0)
            if engine.v5:
                view.window_mask = int(item.get("window_mask") or 0)
            sheet_views[index] = view
        inputs.sheets = sheet_views
        inputs.sheet_count = len(pictures)
        inputs.sheet = sheet_views[0].rgb
        inputs.sheet_width = sheet_views[0].width
        inputs.sheet_height = sheet_views[0].height

    guides = config.get("guides") or []
    guide_views = None
    if guides:
        guide_views = (Video * len(guides))()
        keep.append(guide_views)
        for index, item in enumerate(guides):
            rgb = _read_rgb(item["rgb"], int(item["width"]), int(item["height"]), int(item["frames"]))
            keep.append(rgb)
            view = Video()
            view.rgb = rgb.ctypes.data_as(POINTER(c_uint8))
            view.frames = int(item["frames"]) if item["frames"] else int(rgb.size // (item["width"] * item["height"] * 3))
            view.width = int(item["width"])
            view.height = int(item["height"])
            view.fps = float(item.get("fps") or 24.0)
            view.megapixels = float(item.get("megapixels") or 0.0)
            audio_path = item.get("audio")
            if audio_path:
                pcm = _read_pcm(audio_path)
                keep.append(pcm)
                view.audio = pcm.ctypes.data_as(POINTER(c_float))
                view.audio_samples = int(pcm.size // max(1, int(item.get("audio_channels") or 2)))
                view.audio_rate = int(item.get("audio_rate") or 32000)
                view.audio_channels = int(item.get("audio_channels") or 2)
            if engine.v5:
                view.window_mask = int(item.get("window_mask") or 0)
            guide_views[index] = view
        inputs.guides = guide_views
        inputs.guide_count = len(guides)
        inputs.guide = guide_views[0].rgb
        inputs.guide_frames = guide_views[0].frames
        inputs.guide_width = guide_views[0].width
        inputs.guide_height = guide_views[0].height
        inputs.guide_fps = guide_views[0].fps

    refs = config.get("audio_refs") or []
    if refs:
        if len(refs) == 1:
            pcm = _read_pcm(refs[0]["pcm"])
            keep.append(pcm)
            inputs.audio = pcm.ctypes.data_as(POINTER(c_float))
            inputs.audio_samples = int(pcm.size // max(1, int(refs[0].get("channels") or 2)))
            inputs.audio_rate = int(refs[0].get("rate") or 32000)
            inputs.audio_channels = int(refs[0].get("channels") or 2)
        elif engine.v5:
            audio_views = (AudioRefV5 * len(refs))()
            keep.append(audio_views)
            for index, item in enumerate(refs):
                pcm = _read_pcm(item["pcm"])
                keep.append(pcm)
                view = AudioRefV5()
                view.pcm = pcm.ctypes.data_as(POINTER(c_float))
                view.samples = int(pcm.size // max(1, int(item.get("channels") or 2)))
                view.rate = int(item.get("rate") or 32000)
                view.channels = int(item.get("channels") or 2)
                audio_views[index] = view
            inputs.audio_refs = audio_views
            inputs.audio_ref_count = len(refs)
        else:
            raise RuntimeError(
                f"这次接了 {len(refs)} 段参考音频，但本机 tela 的原生接口是 abi v4，只支持 1 段。"
                "请用「dsai H3 Tela 引擎检测」节点更新引擎。")
    elif guide_views is not None and len(guides) == 1 and guide_views[0].audio:
        # 只有 1 段参考视频且它自带音轨：CLI 会把这轨声音交给引擎当「沿用参考原声」
        inputs.audio = guide_views[0].audio
        inputs.audio_samples = guide_views[0].audio_samples
        inputs.audio_rate = guide_views[0].audio_rate
        inputs.audio_channels = guide_views[0].audio_channels
    return inputs


# --------------------------------------------------------------------- 主流程
def main(config_path: str) -> int:
    with open(config_path, encoding="utf-8") as fp:
        config = json.load(fp)
    out_dir = config["out"]
    os.makedirs(out_dir, exist_ok=True)
    report = {"ok": False, "error": ""}
    try:
        engine = Engine(config["bin"], config.get("library"))
        engine.check_sizes()
        report["abi"] = engine.abi
        engine.open(config["options"], config.get("progress"), int(config.get("steps") or 0))
        try:
            keep: list = []
            inputs = build_inputs(engine, config, keep)
            outputs = engine.render(inputs)
            spec = engine.spec()
            report.update(_write_outputs(outputs, spec, out_dir))
            report["timings"] = {"encode_ms": outputs.encode_ms, "pack_ms": outputs.pack_ms,
                                 "sample_ms": outputs.sample_ms, "decode_ms": outputs.decode_ms,
                                 "restore_ms": outputs.restore_ms, "steps": int(outputs.steps),
                                 "peak_bytes": int(outputs.peak_bytes),
                                 "cache_hit": bool(outputs.is_cache_hit)}
            report["ok"] = True
        finally:
            engine.close()
    except BaseException as error:                     # 任何失败都要落一份 report，父进程才好报错
        report["error"] = "".join(traceback.format_exception_only(type(error), error)).strip()
        traceback.print_exc()
    finally:
        with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fp:
            json.dump(report, fp, ensure_ascii=False, indent=2)
    return 0 if report["ok"] else 1


def _write_outputs(outputs, spec, out_dir: str) -> dict:
    import numpy as np

    result = {}
    if outputs.frames and outputs.frame_count > 0:
        count = int(outputs.frame_count)
        height, width = int(outputs.height), int(outputs.width)
        raw = np.ctypeslib.as_array(outputs.frames, shape=(count * height * width * 3,))
        path = os.path.join(out_dir, "frames.bin")
        with open(path, "wb") as fp:
            fp.write(raw.tobytes())
        result["frames"] = {"path": path, "count": count, "width": width, "height": height}
    if outputs.audio and outputs.audio_samples > 0:
        samples = int(outputs.audio_samples)
        raw = np.ctypeslib.as_array(outputs.audio, shape=(samples * 2,))
        path = os.path.join(out_dir, "audio.f32")
        raw.tofile(path)
        result["audio"] = {"path": path, "samples": samples, "rate": int(outputs.audio_rate)}
    if outputs.latent and outputs.latent_floats:
        c = int(spec.latent_c) or 24
        t, h, w = int(spec.latent_t), int(spec.latent_h), int(spec.latent_w)
        floats = int(outputs.latent_floats)
        if c * t * h * w != floats:
            result["latent_error"] = f"潜空间大小对不上：{floats} != {c}x{t}x{h}x{w}"
        else:
            raw = np.ctypeslib.as_array(outputs.latent, shape=(floats,)).reshape(c, t, h, w)
            path = os.path.join(out_dir, "latent.npy")
            np.save(path, raw)
            result["latent"] = {"path": path, "shape": [c, t, h, w]}
    result["fps"] = float(spec.fps) if spec.fps > 0 else 24.0
    return result


def probe(bin_dir: str, library: str | None = None) -> int:
    """只把原生库加载起来，问 abi 版本和结构体尺寸；不渲染、不吃显存。父进程用它决定走原生还是命令行。"""
    engine = Engine(bin_dir, library)
    engine.check_sizes()
    print(json.dumps({"ok": True, "library": engine.library, "prefix": engine.prefix, "abi": engine.abi},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--probe":
        if len(sys.argv) < 3:
            print("usage: abi_worker.py --probe <bin_dir> [library]", file=sys.stderr)
            raise SystemExit(2)
        raise SystemExit(probe(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
    if len(sys.argv) < 2:
        print("usage: abi_worker.py <config.json>", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
