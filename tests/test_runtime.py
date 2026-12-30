"""不依赖 ComfyUI 也能跑的单元测试：尺寸/帧数对齐、引擎解析、自动安装流程。"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import time
import unittest
import shutil
import subprocess
import zipfile
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]


def load_plugin():
    spec = importlib.util.spec_from_file_location(
        "dsai_h3_tela", PLUGIN / "__init__.py", submodule_search_locations=[str(PLUGIN)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["dsai_h3_tela"] = module
    spec.loader.exec_module(module)
    return module



def _scratch():
    """沙箱里 TemporaryDirectory 的 chmod 清理会失败，用不自动清理的临时目录。"""
    root = PLUGIN.parents[1]
    path = root / ("_tela_test_" + str(os.getpid()) + "_" + str(id(object())))
    path.mkdir(parents=True, exist_ok=True)
    class _Box:
        def __init__(self, name): self.name = name
        def __enter__(self): return self.name
        def __exit__(self, *exc): shutil.rmtree(self.name, ignore_errors=True); return False
    return _Box(path)

pkg = load_plugin()
backend = pkg.backend if hasattr(pkg, "backend") else sys.modules["dsai_h3_tela.backend"]
runtime = sys.modules["dsai_h3_tela.runtime"]


class AlignTests(unittest.TestCase):
    def test_dimension_multiple_of_32(self):
        self.assertEqual(backend.align_dimension(830), 800)
        self.assertEqual(backend.align_dimension(832), 832)
        self.assertEqual(backend.align_dimension(10), 32)
        self.assertEqual(backend.align_dimension(1337) % 32, 0)

    def test_frames_are_17k_plus_5(self):
        for frames in (1, 22, 23, 39, 40, 73, 124, 125, 300):
            value = backend.align_frames(frames)
            self.assertGreaterEqual(value, 22)
            self.assertEqual((value - 5) % 17, 0, f"{frames} -> {value}")

    def test_seconds_round_trip(self):
        self.assertEqual(backend.frames_for_seconds(3.04), 73)
        self.assertEqual(backend.frames_for_seconds(0.92), 22)
        self.assertAlmostEqual(backend.seconds_for_frames(73), 73 / 24, places=4)


class ResolveTests(unittest.TestCase):
    def test_env_override_wins(self):
        with _scratch() as tmp:
            exe = Path(tmp) / runtime.exe_name()
            exe.write_text("stub", encoding="utf-8")
            original_identity = runtime.read_identity
            original_env = runtime.os.environ.get("TELA_EXECUTABLE")
            runtime.read_identity = lambda path, timeout=15: ("9.9.9", 2)
            runtime.os.environ["TELA_EXECUTABLE"] = str(exe)
            try:
                self.assertEqual(runtime.find_executable(), exe)
            finally:
                runtime.read_identity = original_identity
                if original_env is None:
                    runtime.os.environ.pop("TELA_EXECUTABLE", None)
                else:
                    runtime.os.environ["TELA_EXECUTABLE"] = original_env

    def test_missing_returns_none(self):
        original_env = runtime.os.environ.pop("TELA_EXECUTABLE", None)
        original_scan = runtime._scan_runtime_dirs
        original_active = runtime._active_entry
        original_path = runtime._on_path
        runtime._scan_runtime_dirs = lambda: None
        runtime._active_entry = lambda: None
        runtime._on_path = lambda: None
        try:
            self.assertIsNone(runtime.find_executable())
        finally:
            runtime._scan_runtime_dirs = original_scan
            runtime._active_entry = original_active
            runtime._on_path = original_path
            if original_env is not None:
                runtime.os.environ["TELA_EXECUTABLE"] = original_env


class InstallTests(unittest.TestCase):
    """用本地假压缩包走一遍 下载→解压→自检→激活。"""

    def setUp(self):
        self.tmp = _scratch()
        root = Path(self.tmp.name)
        self.archive = root / runtime.archive_name()
        with zipfile.ZipFile(self.archive, "w") as package:
            package.writestr("bin/" + runtime.exe_name(), b"stub")
            package.writestr("assets/qwen2-tokenizer/vocab.json", b"{}")

        self.old_runtime_dir = runtime.RUNTIME_DIR
        self.old_active = runtime.ACTIVE_FILE
        runtime.RUNTIME_DIR = root / ".runtime"
        runtime.ACTIVE_FILE = runtime.RUNTIME_DIR / "active.json"
        # 环境变量优先于 .runtime，机器上若已设 TELA_EXECUTABLE 就不走安装流程了，这里先摘掉
        self.old_env = runtime.os.environ.pop("TELA_EXECUTABLE", None)
        self.old_identity = runtime.read_identity
        runtime.read_identity = lambda path, timeout=15: ("9.9.9", 2)
        self.old_url = runtime.latest_url
        runtime.latest_url = lambda name: self.archive.as_uri()

    def tearDown(self):
        runtime.RUNTIME_DIR = self.old_runtime_dir
        runtime.ACTIVE_FILE = self.old_active
        runtime.read_identity = self.old_identity
        runtime.latest_url = self.old_url
        if self.old_env is not None:
            runtime.os.environ["TELA_EXECUTABLE"] = self.old_env
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def test_install_activates_runtime(self):
        exe = runtime.ensure_runtime()
        self.assertTrue(exe.is_file())
        self.assertIn("tela-9.9.9", str(exe))
        active = runtime.ACTIVE_FILE.read_text(encoding="utf-8")
        self.assertIn("9.9.9", active)
        self.assertFalse((runtime.RUNTIME_DIR / "downloads" / runtime.archive_name()).exists(),
                         "装好后应该删掉下载的压缩包")

    def test_second_call_reuses_install(self):
        first = runtime.ensure_runtime()
        second = runtime.ensure_runtime()
        self.assertEqual(first, second)

    def test_reinstalling_the_same_version_moves_the_old_folder_aside_first(self):
        """同版本重装：旧目录先改名挪开再换新的，装完旧目录才删，不会原地删出残破的引擎。"""
        first = runtime._install_locked(None)
        marker = first.parent.parent / "marker.txt"      # 旧目录里的东西
        marker.write_text("old", encoding="utf-8")
        second = runtime._install_locked(None)
        self.assertEqual(first, second)
        self.assertFalse(marker.exists(), "旧目录应该被清掉")
        self.assertEqual(list(runtime.RUNTIME_DIR.glob(".replaced-*")), [], "备份目录不该留下")


    def test_manual_archive_wins_over_a_partial_download_and_is_never_touched(self):
        """downloads 里留着半截包时也要用手动放的完整包；装完手动放的原包必须原样还在。"""
        manual_dir = Path(self.tmp.name) / "manual"
        manual_dir.mkdir(parents=True, exist_ok=True)
        manual = manual_dir / runtime.archive_name()
        shutil.copy2(self.archive, manual)
        partial = runtime.RUNTIME_DIR / "downloads" / runtime.archive_name()
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(b"half-downloaded")

        original_plugin_dir = runtime.PLUGIN_DIR
        original_download = runtime.download
        runtime.PLUGIN_DIR = manual_dir

        def no_network(*args, **kwargs):
            raise AssertionError("有完整的手动包时不该联网下载")

        runtime.download = no_network
        try:
            exe = runtime.ensure_runtime()
        finally:
            runtime.PLUGIN_DIR = original_plugin_dir
            runtime.download = original_download
        self.assertTrue(exe.is_file())
        self.assertTrue(manual.is_file(), "手动放的原包必须留着")
        self.assertEqual(manual.read_bytes(), self.archive.read_bytes())
        self.assertFalse(partial.exists(), "downloads 里的副本用完就删")

    def test_broken_manual_archive_is_left_alone(self):
        """手动放的包坏了：不许删，改为联网下载（这里把下载打成失败，验证原包还在）。"""
        manual_dir = Path(self.tmp.name) / "manual2"
        manual_dir.mkdir(parents=True, exist_ok=True)
        manual = manual_dir / runtime.archive_name()
        manual.write_bytes(b"not a zip")

        original_plugin_dir = runtime.PLUGIN_DIR
        original_download = runtime.download
        runtime.PLUGIN_DIR = manual_dir

        def offline(*args, **kwargs):
            raise RuntimeError("offline")

        runtime.download = offline
        try:
            with self.assertRaises(RuntimeError):
                runtime.ensure_runtime()
        finally:
            runtime.PLUGIN_DIR = original_plugin_dir
            runtime.download = original_download
        self.assertTrue(manual.is_file(), "坏掉的手动包也不许删")
        self.assertEqual(manual.read_bytes(), b"not a zip")


class GuideFrameTests(unittest.TestCase):
    def test_at_most(self):
        self.assertEqual(backend.frames_at_most(21), 0)
        self.assertEqual(backend.frames_at_most(22), 22)
        self.assertEqual(backend.frames_at_most(30), 22)
        self.assertEqual(backend.frames_at_most(73), 73)
        self.assertEqual(backend.frames_at_most(80), 73)
        self.assertEqual(backend.frames_at_most(124), 124)

    def test_never_exceeds_source(self):
        for source in range(0, 400):
            got = backend.frames_at_most(source)
            self.assertTrue(got == 0 or got <= source, f"{source} -> {got}")

    def test_frames_from_total(self):
        self.assertEqual(backend.frames_from_total(0), 0)
        self.assertEqual(backend.frames_from_total(22), 22)
        self.assertEqual(backend.frames_from_total(240), 226)
        self.assertEqual(backend.frames_from_total(243), 243)
        for source in range(22, 400):
            got = backend.frames_from_total(source)
            self.assertLessEqual(got, source)
            self.assertEqual((got - 5) % 17, 0, f"{source} -> {got}")
        with self.assertRaises(backend.TelaError):
            backend.frames_from_total(21)


class ModeRuleTests(unittest.TestCase):
    def test_t2va_rejects_inputs(self):
        with self.assertRaises(backend.TelaError):
            backend.validate_mode_inputs("T2VA", pictures=[Path("a.png")])
        backend.validate_mode_inputs("T2VA")

    def test_fl2va_needs_first(self):
        with self.assertRaises(backend.TelaError):
            backend.validate_mode_inputs("FL2VA")
        backend.validate_mode_inputs("FL2VA", first_frame=Path("a.png"))

    def test_fl2va_rejects_refs(self):
        with self.assertRaises(backend.TelaError):
            backend.validate_mode_inputs("FL2VA", pictures=[Path("a.png")], first_frame=Path("f.png"))

    def test_ref2va_rejects_keyframes(self):
        with self.assertRaises(backend.TelaError):
            backend.validate_mode_inputs("Ref2VA", first_frame=Path("f.png"))

    def test_ref2va_audio_needs_visual(self):
        with self.assertRaises(backend.TelaError):
            backend.validate_mode_inputs("Ref2VA", ref_audios=[Path("a.wav")])
        backend.validate_mode_inputs("Ref2VA", ref_audios=[Path("a.wav")], pictures=[Path("p.png")])
        backend.validate_mode_inputs("Ref2VA")          # 空参考 = 文生视频，允许


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.old_help = backend.cli_help
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --guide"
        self.old_log = backend.log
        backend.log = lambda *a, **k: None

    def tearDown(self):
        backend.cli_help = self.old_help
        backend.log = self.old_log

    def _args(self, **kw):
        base = dict(executable=Path("tela.exe"), prompt="p", mode="T2VA", width=832, height=480,
                    frames=22, steps=5, seed=1, sampler="lcm", cfg=1.0, audio="generate",
                    vram_budget="12gb", checkpoint=Path("c"), text_encoder=Path("t"),
                    video_vae=Path("v"), audio_vae=Path("a"), output=Path("o.mp4"))
        base.update(kw)
        return backend.build_command(**base)

    def test_lora_none_when_empty(self):
        args = self._args()
        self.assertEqual(args.count("--lora"), 1)
        self.assertEqual(args[args.index("--lora") + 1], "none")

    def test_lora_without_none_prefix(self):
        args = self._args(lora=[(Path("x.safetensors"), 0.8, "branch")])
        self.assertNotIn("none", [a for i, a in enumerate(args) if i and args[i - 1] == "--lora"])
        self.assertIn("x.safetensors:0.8:branch", args)

    def test_multiple_loras_are_all_passed(self):
        args = self._args(lora=[(Path("accel.safetensors"), 1.0, "branch"),
                                (Path("style.safetensors"), 0.6, "branch"),
                                (Path("face.safetensors"), 0.9, "fold")])
        specs = [a for i, a in enumerate(args) if i and args[i - 1] == "--lora"]
        self.assertEqual(specs, ["accel.safetensors:1:branch",
                                 "style.safetensors:0.6:branch",
                                 "face.safetensors:0.9:fold"])
        self.assertNotIn("none", specs)
        self.assertEqual(args.count("--lora"), 3)

    def test_ref_tokens_flag(self):
        args = self._args(ref_tokens="pcrg")
        i = args.index("--ref-tokens")
        self.assertEqual(args[i + 1], "pcrg")

    def test_full_ref_tokens_is_not_passed(self):
        self.assertNotIn("--ref-tokens", self._args())

    def test_window_args(self):
        args = self._args(window_frames=39, window_overlap=17,
                          window_blend="average", window_rope="global")
        i = args.index("--window-frames")
        self.assertEqual(args[i + 1], "39")
        self.assertEqual(args[args.index("--window-overlap") + 1], "17")
        self.assertEqual(args[args.index("--window-blend") + 1], "average")
        self.assertEqual(args[args.index("--window-rope") + 1], "global")

    def test_no_window_args_by_default(self):
        self.assertNotIn("--window-frames", self._args())

    def test_old_engine_rejected(self):
        backend.cli_help = lambda exe, timeout=15: "render --prompt"
        with self.assertRaises(backend.TelaError):
            self._args()


class RefLoraModeTests(unittest.TestCase):
    def test_ref_mode_needs_codec(self):
        loras = [(Path("codecopsd.safetensors"), 1.0, "ref")]
        with self.assertRaises(backend.TelaError):
            backend.validate_loras(Path("c.safetensors"), loras, "full")
        backend.validate_loras(Path("c.safetensors"), loras, "codec")

    def test_branch_is_always_fine(self):
        backend.validate_loras(Path("c.safetensors"), [(Path("x.safetensors"), 1.0, "branch")])


class ReadMp4Tests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "需要 ffmpeg")
    def test_read_back(self):
        work = _scratch()
        try:
            clip = Path(work.name) / "clip.mp4"
            subprocess.run([shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "lavfi",
                            "-i", "testsrc=size=64x64:rate=24", "-frames:v", "6",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
                           check=True, creationflags=backend.CREATE_NO_WINDOW)
            images, audio = backend.read_mp4(clip)
            self.assertEqual(tuple(images.shape), (6, 64, 64, 3))
            self.assertEqual(audio["sample_rate"], 44100)
            self.assertEqual(tuple(audio["waveform"].shape)[0], 1)
        finally:
            shutil.rmtree(work.name, ignore_errors=True)

    @unittest.skipUnless(shutil.which("ffmpeg"), "需要 ffmpeg")
    def test_max_frames_progress_and_audio_length(self):
        import torch

        work = _scratch()
        try:
            clip = Path(work.name) / "clip.mp4"
            subprocess.run([shutil.which("ffmpeg"), "-y", "-v", "error",
                            "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
                            "-frames:v", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-shortest", str(clip)],
                           check=True, creationflags=backend.CREATE_NO_WINDOW)
            ticks = []
            images, audio = backend.read_mp4(clip, max_frames=16, progress=lambda: ticks.append(1))
            self.assertEqual(tuple(images.shape), (16, 48, 64, 3))
            self.assertEqual(images.dtype, torch.float32)
            self.assertGreaterEqual(float(images.min()), 0.0)
            self.assertLessEqual(float(images.max()), 1.0)
            self.assertEqual(len(ticks), 2, "每 8 帧回调一次")
            self.assertAlmostEqual(audio["waveform"].shape[-1] / 44100, 16 / 24, delta=0.05)
        finally:
            shutil.rmtree(work.name, ignore_errors=True)

    @unittest.skipUnless(shutil.which("ffmpeg"), "需要 ffmpeg")
    def test_full_read_keeps_every_frame(self):
        work = _scratch()
        try:
            clip = Path(work.name) / "clip.mp4"
            subprocess.run([shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "lavfi",
                            "-i", "testsrc=size=32x32:rate=24", "-frames:v", "23",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
                           check=True, creationflags=backend.CREATE_NO_WINDOW)
            images, _audio = backend.read_mp4(clip)
            self.assertEqual(tuple(images.shape), (23, 32, 32, 3))
        finally:
            shutil.rmtree(work.name, ignore_errors=True)

    def test_missing_file_reports_the_path(self):
        with self.assertRaises(backend.TelaError) as ctx:
            backend.read_mp4(Path("definitely_missing.mp4"))
        self.assertIn("definitely_missing.mp4", str(ctx.exception))

class CheckpointRuleTests(unittest.TestCase):
    def test_image_checkpoint_rejected(self):
        with self.assertRaises(backend.TelaError):
            backend.validate_checkpoint_for_video(Path("minimax_h3_image_pruned_int8_convrot.safetensors"), "Ref2VA")

    def test_video_checkpoints_accepted(self):
        for name in ("minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                     "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                     "viggle_remake_swap_pruned_int8_convrot.safetensors"):
            backend.validate_checkpoint_for_video(Path(name), "Ref2VA")

class LoraStackTests(unittest.TestCase):
    def test_merge_keeps_order_and_skips_duplicates_and_zero(self):
        entries = [(Path("a.safetensors"), 1.0, "branch"),
                   (Path("b.safetensors"), 0.6, "branch"),
                   (Path("a.safetensors"), 0.9, "branch"),
                   (Path("c.safetensors"), 0.0, "branch")]
        merged = backend.merge_loras(entries)
        self.assertEqual([p.name for p, _, _ in merged], ["a.safetensors", "b.safetensors"])
        self.assertEqual([s for _, s, _ in merged], [1.0, 0.6])

    def test_fold_on_quantized_checkpoint_rejected(self):
        with self.assertRaises(backend.TelaError):
            backend.validate_loras(Path("minimax-h3-ref2va-int4.safetensors"),
                                   [(Path("x.safetensors"), 1.0, "fold")])
        with self.assertRaises(backend.TelaError):
            backend.validate_loras(Path("minimax-h3-ref2va-nvfp4.safetensors"),
                                   [(Path("y.safetensors"), 1.0, "fold")])

    def test_fold_on_int8_base_ok(self):
        backend.validate_loras(
            Path("minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
            [(Path("x.safetensors"), 1.0, "fold")])

    def test_branch_always_ok(self):
        backend.validate_loras(Path("minimax-h3-ref2va-int4.safetensors"),
                               [(Path("x.safetensors"), 1.0, "branch"),
                                (Path("y.safetensors"), 0.7, "branch")])

    def test_ref_mode_requires_codec_tokens(self):
        with self.assertRaises(backend.TelaError):
            backend.validate_loras(Path("base.safetensors"),
                                   [(Path("codecopsd.safetensors"), 1.0, "ref")])


class WindowTests(unittest.TestCase):
    def test_window_validation(self):
        backend.validate_window(1.0, 0, 0)          # 不分窗，随便
        backend.validate_window(1.0, 39, 17)        # 正常
        with self.assertRaises(backend.TelaError):
            backend.validate_window(3.0, 39, 17)    # 分窗不支持 CFG>1
        with self.assertRaises(backend.TelaError):
            backend.validate_window(1.0, 22, 22)    # 重叠不能等于窗宽


class FakeVideo:
    """够用的 VIDEO 替身：照着 comfy_api 的 VideoFromFile 写的那几个方法。"""

    def __init__(self, source=None, trim=(0.0, 0.0), crop=None):
        self.source = source
        self.trim = trim
        self.crop = crop
        self.saved = None

    def get_stream_source(self):
        return self.source

    def get_active_trim_window(self):
        return self.trim

    def get_active_crop_rect(self):
        return self.crop

    def save_to(self, path, *args, **kwargs):
        self.saved = path
        Path(path).write_bytes(b"stub-video")
        return path


class NodeExecuteTests(unittest.TestCase):
    """不碰显存，把 execute 整条路径跑一遍：重点盯「成片能不能存下来」这类收尾错误。"""

    def setUp(self):
        self.tmp = _scratch()
        self.root = Path(self.tmp.name)
        self.nodes = sys.modules["dsai_h3_tela.nodes"]
        self.old = {}
        self.calls = {}

        def patch(target, name, value):
            self.old[(target, name)] = getattr(target, name)
            setattr(target, name, value)

        def fake_run(args, log_path, progress=None, env=None):
            self.calls["args"] = list(args)
            # 工作目录在 execute 结束时会被删掉，提示词内容在这里先读出来
            if "--prompt" in args:
                value = args[args.index("--prompt") + 1]
                self.calls["prompt_arg"] = value
                self.calls["prompt_text"] = (Path(value[1:]).read_text(encoding="utf-8")
                                             if value.startswith("@") else value)
            if "--prompt-neg" in args:
                value = args[args.index("--prompt-neg") + 1]
                self.calls["neg_arg"] = value
                self.calls["neg_text"] = (Path(value[1:]).read_text(encoding="utf-8")
                                           if value.startswith("@") else value)
            self.calls["refs_exist"] = {a: Path(a).is_file() for a in args
                                        if a.lower().endswith((".mp4", ".wav", ".png"))}
            output = Path(args[args.index("-o") + 1])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"stub-mp4")

        def fake_temp_root():
            path = self.root / "temp"
            path.mkdir(parents=True, exist_ok=True)
            return path

        def fake_read_mp4(path, max_frames=0, progress=None):
            self.calls["read_max_frames"] = max_frames
            return (__import__("numpy").zeros((2, 4, 4, 3), dtype="float32"),
                    {"waveform": __import__("numpy").zeros((1, 2, 128), dtype="float32"),
                     "sample_rate": 44100})

        patch(self.nodes, "_temp_root", fake_temp_root)
        def fake_output_root():
            path = self.root / "output"
            path.mkdir(parents=True, exist_ok=True)
            return path

        patch(self.nodes, "_output_root", fake_output_root)
        patch(self.nodes, "ensure_runtime", lambda force_update=False, progress=None: Path("tela.exe"))
        patch(self.nodes, "read_identity", lambda exe, timeout=15: ("9.9.9", 4))
        patch(self.nodes, "log", lambda *a, **k: None)
        patch(self.nodes, "_comfy_progress", lambda: None)
        patch(time, "sleep", lambda seconds: None)
        patch(backend, "resolve_weight", lambda folder, chosen, override: Path(str(chosen)))
        patch(backend, "resolve_lora", lambda name: Path(str(name)))
        patch(backend, "free_comfy_memory", lambda: None)
        patch(backend, "other_tela_processes", lambda: [])
        patch(backend, "plan_memory", lambda vram, ram: {
            "vram": "12gb", "env": {}, "gpu_free_mb": 12000, "gpu_total_mb": 16384,
            "ram_total_mb": 32768, "ram_avail_mb": 24000, "ram_cap_mb": 20000})
        patch(backend, "describe_plan", lambda plan: "stub")
        patch(backend, "cli_help", lambda exe, timeout=15: "render --checkpoint --ref --cuda-graph --spark")
        patch(backend, "log", lambda *a, **k: None)
        patch(backend, "run_tela", fake_run)
        patch(backend, "read_mp4", fake_read_mp4)

    def tearDown(self):
        for (target, name), value in self.old.items():
            setattr(target, name, value)
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def _run(self, **kw):
        args = dict(模式="文生视频（T2VA）", 提示词="a cat", 宽=832, 高=480, 时长秒=0.92,
                    步数=5, 采样器="快速 lcm", CFG=1.0, 种子=1,
                    显存预算="自动（按空闲显存算）", 内存上限MB=0, 声音="生成声音",
                    模型="c.safetensors", 文本编码器="t.safetensors",
                    视频VAE="v.safetensors", 音频VAE="a.safetensors")
        args.update(kw)
        return self.nodes.DsaiH3TelaSampler().execute(**args)

    def test_chinese_prompt_goes_through_a_utf8_file(self):
        text = "一只鲜红的苹果放在白色木桌上，旁边有一把银色叉子"
        self._run(提示词=text)
        self.assertTrue(self.calls["prompt_arg"].startswith("@"),
                        "提示词要走 @文件：Windows 命令行是 ANSI 编码，中文会变乱码")
        self.assertEqual(self.calls["prompt_text"], text)
        # 文件落在临时工作目录，不是 ComfyUI 的 output
        self.assertNotIn("output", self.calls["prompt_arg"].lower())

    def test_ascii_prompt_also_goes_through_the_file(self):
        self._run(提示词="a cat")
        self.assertTrue(self.calls["prompt_arg"].startswith("@"))
        self.assertEqual(self.calls["prompt_text"], "a cat")

    def test_accel_flags_reach_the_command(self):
        self._run()
        argv = self.calls["args"]
        self.assertEqual(argv[argv.index("--cuda-graph") + 1], "auto")
        self.assertNotIn("--spark", argv)

    def test_aggressive_mode_adds_spark(self):
        self._run(加速模式="激进（静态图 + 稀疏注意力）")
        argv = self.calls["args"]
        self.assertEqual(argv[argv.index("--spark") + 1], "on")

    def test_off_mode_adds_no_accel(self):
        self._run(加速模式="兼容优先（都关）")
        argv = self.calls["args"]
        self.assertNotIn("--cuda-graph", argv)
        self.assertNotIn("--spark", argv)

    def test_codec_pruning_attaches_the_ref_lora(self):
        self.old[(backend, "find_codecopsd_lora")] = backend.find_codecopsd_lora
        backend.find_codecopsd_lora = lambda: Path("codecopsd_minimax_h3_ref2va.safetensors")
        try:
            self._run(参考剪枝="codec（H.264 剪枝，要 LoRA）")
        finally:
            backend.find_codecopsd_lora = self.old.pop((backend, "find_codecopsd_lora"))
        argv = self.calls["args"]
        i = argv.index("--ref-tokens")
        self.assertEqual(argv[i + 1], "codec")
        specs = [a for j, a in enumerate(argv) if j and argv[j - 1] == "--lora"]
        self.assertTrue(any("codecopsd_minimax_h3_ref2va.safetensors" in s and s.endswith(":ref")
                        for s in specs), specs)

    def test_codec_pruning_without_the_lora_is_explained(self):
        self.old[(backend, "find_codecopsd_lora")] = backend.find_codecopsd_lora
        backend.find_codecopsd_lora = lambda: None
        try:
            with self.assertRaises(backend.TelaError) as ctx:
                self._run(参考剪枝="codec（H.264 剪枝，要 LoRA）")
        finally:
            backend.find_codecopsd_lora = self.old.pop((backend, "find_codecopsd_lora"))
        self.assertIn("CodecOPSD", str(ctx.exception))
        self.assertNotIn("args", self.calls)

    def test_codec_pruning_rejects_windowing(self):
        self.old[(backend, "find_codecopsd_lora")] = backend.find_codecopsd_lora
        backend.find_codecopsd_lora = lambda: Path("codecopsd.safetensors")
        try:
            with self.assertRaises(backend.TelaError) as ctx:
                self._run(参考剪枝="codec（H.264 剪枝，要 LoRA）", 分段数量=5)
        finally:
            backend.find_codecopsd_lora = self.old.pop((backend, "find_codecopsd_lora"))
        self.assertIn("分窗", str(ctx.exception))
        self.assertNotIn("args", self.calls)

    def test_codec_lora_in_a_normal_slot_is_switched_to_ref(self):
        """用户把这个 LoRA 放进普通槽（fold）时，插件补的 :ref 不能被去重顶掉。"""
        self.old[(backend, "find_codecopsd_lora")] = backend.find_codecopsd_lora
        # 真实场景：找到的就是槽里选的那个文件
        backend.find_codecopsd_lora = lambda: Path("codecopsd_minimax_h3_ref2va (1).safetensors")
        try:
            self._run(参考剪枝="codec（H.264 剪枝，要 LoRA）",
                      LoRA1="codecopsd_minimax_h3_ref2va (1).safetensors", LoRA1强度=0.7)
        finally:
            backend.find_codecopsd_lora = self.old.pop((backend, "find_codecopsd_lora"))
        argv = self.calls["args"]
        specs = [a for i, a in enumerate(argv) if i and argv[i - 1] == "--lora"]
        codec = [s for s in specs if "codecopsd" in s.lower()]
        self.assertEqual(len(codec), 1, f"这个 LoRA 只能挂一次，实际：{specs}")
        self.assertTrue(codec[0].endswith(":0.7:ref"), f"应该是 :ref 挂法且沿用 0.7 强度，实际：{codec[0]}")
        self.assertNotIn(":fold", codec[0])
        self.assertNotIn(":branch", codec[0])

    def test_merge_prefers_ref_for_the_same_file(self):
        path = Path("codecopsd_minimax_h3_ref2va.safetensors")
        merged = backend.merge_loras([(path, 0.7, "fold"), (path, 1.0, "ref")])
        self.assertEqual(merged, [(path, 1.0, "ref")])

    def test_merge_keeps_the_first_when_no_ref(self):
        a, b = Path("a.safetensors"), Path("b.safetensors")
        self.assertEqual(backend.merge_loras([(a, 1.0, "branch"), (a, 0.5, "fold"), (b, 1.0, "branch")]),
                         [(a, 1.0, "branch"), (b, 1.0, "branch")])

    def test_mp4_is_saved_into_output_dir(self):
        images, audio, mp4, latent = self._run()
        path = Path(mp4)
        self.assertTrue(path.is_file(), "成片必须真的落盘")
        self.assertEqual(path.parent, self.root / "output")
        self.assertTrue(path.name.startswith("h3_tela_"))
        self.assertEqual(tuple(images.shape), (2, 4, 4, 3))
        self.assertEqual(audio["sample_rate"], 44100)
        self.assertIsNone(latent, "命令行模式拿不到潜空间")

    def test_two_loras_reach_the_command(self):
        self._run(LoRA1="a.safetensors", LoRA2="b.safetensors",
                  LoRA2强度=0.6, LoRA1模式="分支 branch（推荐）")
        argv = self.calls["args"]
        specs = [a for i, a in enumerate(argv) if i and argv[i - 1] == "--lora"]
        self.assertEqual(specs, ["a.safetensors:1:branch", "b.safetensors:0.6:branch"])

    def test_input_types_keep_seed_last_and_four_lora_slots(self):
        required = list(self.nodes.DsaiH3TelaSampler.INPUT_TYPES()["required"])
        self.assertEqual(required[-1], "种子")
        for index in (1, 2, 3, 4):
            self.assertIn(f"LoRA{index}", required)
            self.assertIn(f"LoRA{index}强度", required)
            self.assertIn(f"LoRA{index}模式", required)

    # ---------------------------------------------------------- 参考视频/音频（连线输入）

    def _clip(self, name="clip.mp4"):
        clip = self.root / name
        clip.write_bytes(b"stub")
        return clip

    def _refs(self):
        argv = self.calls["args"]
        return [a for i, a in enumerate(argv) if i and argv[i - 1] == "--ref"]

    def test_video_input_file_is_passed_as_ref(self):
        clip = self._clip()
        self._run(模式="多模态参考（Ref2VA）", 参考视频1=FakeVideo(source=str(clip)))
        self.assertEqual(self._refs(), [str(clip)])

    def test_trimmed_video_is_saved_first(self):
        video = FakeVideo(source=str(self._clip()), trim=(1.0, 2.0))
        self._run(模式="多模态参考（Ref2VA）", 参考视频1=video)
        refs = self._refs()
        self.assertEqual(len(refs), 1)
        self.assertNotEqual(refs[0], video.source)
        self.assertTrue(refs[0].endswith("video_1.mp4"))
        self.assertTrue(self.calls["refs_exist"][refs[0]], "另存的参考视频必须真的在盘上")

    def test_in_memory_video_is_saved_first(self):
        video = FakeVideo(source=object())
        self._run(模式="多模态参考（Ref2VA）", 参考视频1=video)
        refs = self._refs()
        self.assertTrue(refs[0].endswith("video_1.mp4"))
        self.assertTrue(self.calls["refs_exist"][refs[0]])

    def test_audio_input_is_written_to_wav(self):
        import torch
        audio = {"waveform": torch.zeros(1, 2, 4410), "sample_rate": 44100}
        self._run(模式="多模态参考（Ref2VA）", 参考图1=torch.zeros(1, 8, 8, 3), 参考音频1=audio)
        wavs = [ref for ref in self._refs() if ref.endswith(".wav")]
        self.assertEqual(len(wavs), 1)
        self.assertTrue(self.calls["refs_exist"][wavs[0]], "参考音频必须先落盘再传给 tela")

    def test_three_videos_and_three_audios_keep_their_order(self):
        clips = [self._clip(f"clip{index}.mp4") for index in (1, 2, 3)]
        import torch
        audio = {"waveform": torch.zeros(1, 2, 4410), "sample_rate": 44100}
        self._run(模式="多模态参考（Ref2VA）", 参考图1=torch.zeros(1, 8, 8, 3),
                  参考视频1=FakeVideo(source=str(clips[0])),
                  参考视频2=FakeVideo(source=str(clips[1])),
                  参考视频3=FakeVideo(source=str(clips[2])),
                  参考音频1=audio, 参考音频2=audio, 参考音频3=audio)
        refs = self._refs()
        self.assertEqual(len(refs), 7)                       # 1 张图 + 3 段视频 + 3 条音频
        self.assertTrue(refs[0].endswith("picture_1.png"))
        self.assertEqual(refs[1:4], [str(c) for c in clips])
        self.assertEqual([r for r in refs if r.endswith(".wav")], refs[4:])

    def test_input_and_path_together_are_rejected(self):
        clip = self._clip()
        with self.assertRaises(backend.TelaError) as ctx:
            self._run(模式="多模态参考（Ref2VA）", 参考视频1=FakeVideo(source=str(clip)),
                      参考视频1路径=str(clip))
        self.assertIn("参考视频1", str(ctx.exception))

    def test_legacy_path_widget_still_works(self):
        clip = self._clip()
        self._run(模式="多模态参考（Ref2VA）", 参考视频1路径=str(clip))
        self.assertEqual(self._refs(), [str(clip)])

    def test_legacy_api_string_on_video_input(self):
        clip = self._clip()
        self._run(模式="多模态参考（Ref2VA）", 参考视频1=str(clip))
        self.assertEqual(self._refs(), [str(clip)])

    def test_missing_reference_video_reports_the_path(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._run(模式="多模态参考（Ref2VA）", 参考视频1路径=str(self.root / "nope.mp4"))
        self.assertIn("nope.mp4", str(ctx.exception))

    def test_wrong_type_on_video_input_is_explained(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._run(模式="多模态参考（Ref2VA）", 参考视频1={"not": "a video"})
        self.assertIn("VIDEO", str(ctx.exception))

    def test_wrong_type_on_audio_input_is_explained(self):
        import torch
        with self.assertRaises(backend.TelaError) as ctx:
            self._run(模式="多模态参考（Ref2VA）", 参考图1=torch.zeros(1, 8, 8, 3),
                      参考音频1={"waveform": None})
        self.assertIn("AUDIO", str(ctx.exception))

    def test_string_on_audio_input_is_treated_as_a_legacy_path(self):
        import torch
        with self.assertRaises(backend.TelaError) as ctx:
            self._run(模式="多模态参考（Ref2VA）", 参考图1=torch.zeros(1, 8, 8, 3),
                      参考音频1="song.wav")
        self.assertIn("song.wav", str(ctx.exception))

    def test_forced_audio_needs_exactly_one_video(self):
        with self.assertRaises(backend.TelaError):
            self._run(模式="多模态参考（Ref2VA）", 声音="沿用参考原声 forced")
        clip = self._clip()
        with self.assertRaises(backend.TelaError):
            self._run(模式="多模态参考（Ref2VA）", 声音="沿用参考原声 forced",
                      参考视频1=FakeVideo(source=str(clip)),
                      参考视频2=FakeVideo(source=str(clip)))

    def test_guide_shortens_output_only_on_old_engine(self):
        clip = self._clip()
        backend.video_frames = lambda path: 22
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --guide"
        self._run(模式="多模态参考（Ref2VA）", 参考视频1路径=str(clip), 时长秒=3.04)
        argv = self.calls["args"]
        self.assertEqual(argv[argv.index("--guide") + 1], str(clip))
        self.assertEqual(argv[argv.index("--frames") + 1], "22")
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref"
        self._run(模式="多模态参考（Ref2VA）", 参考视频1路径=str(clip), 时长秒=3.04)
        argv = self.calls["args"]
        self.assertNotIn("--guide", argv)
        self.assertEqual(argv[argv.index("--frames") + 1], "73")

    # ---------------------------------------------------------- LoRA 栈

    def test_lora_stack_reaches_the_command(self):
        self._run(LoRA栈=[("x.safetensors", 0.8, 1.0), ("y.safetensors", 0.5, 1.0)])
        argv = self.calls["args"]
        specs = [a for i, a in enumerate(argv) if i and argv[i - 1] == "--lora"]
        self.assertEqual(specs, ["x.safetensors:0.8:branch", "y.safetensors:0.5:branch"])

    def test_stack_and_legacy_slots_are_merged(self):
        self._run(LoRA1="a.safetensors",
                  LoRA栈=[("a.safetensors", 0.8, 1.0), ("c.safetensors", 0.5, 1.0)])
        argv = self.calls["args"]
        specs = [a for i, a in enumerate(argv) if i and argv[i - 1] == "--lora"]
        self.assertEqual(specs, ["a.safetensors:1:branch", "c.safetensors:0.5:branch"])

    def test_stack_mode_is_used_for_stack_loras(self):
        self._run(LoRA栈=[("x.safetensors", 1.0, 1.0)], LoRA模式="融合 fold（INT8/BF16 基底）")
        argv = self.calls["args"]
        specs = [a for i, a in enumerate(argv) if i and argv[i - 1] == "--lora"]
        self.assertEqual(specs, ["x.safetensors:1:fold"])

    def test_stack_fold_on_quantized_base_is_rejected(self):
        with self.assertRaises(backend.TelaError):
            self._run(模型="minimax-h3-ref2va-int4.safetensors",
                      LoRA栈=[("x.safetensors", 1.0, 1.0)],
                      LoRA模式="融合 fold（INT8/BF16 基底）")

    def test_legacy_ref_mode_is_rejected_with_a_clear_message(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._run(LoRA1="a.safetensors", LoRA1模式="参考 ref")
        self.assertIn("LoRA1", str(ctx.exception))

    def test_bad_lora_stack_type_is_rejected(self):
        with self.assertRaises(backend.TelaError):
            self._run(LoRA栈=42)

    # ---------------------------------------------------------- 开跑前预检

    def test_long_video_is_blocked_before_rendering(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._run(宽=1920, 高=1080, 时长秒=60.0)
        self.assertIn("回读帧数上限", str(ctx.exception))
        self.assertNotIn("args", self.calls, "预检没过就不该起 tela")

    def test_readback_limit_lets_a_long_video_run(self):
        self._run(宽=1920, 高=1080, 时长秒=60.0, 回读帧数上限=100)
        self.assertIn("args", self.calls)
        self.assertEqual(self.calls["read_max_frames"], 100)

    def test_low_free_vram_blocks_before_rendering(self):
        backend.plan_memory = lambda vram, ram: {
            "vram": "6gb", "env": {}, "gpu_free_mb": 4000, "gpu_total_mb": 16384,
            "ram_total_mb": 32768, "ram_avail_mb": 24000, "ram_cap_mb": 20000}
        with self.assertRaises(backend.TelaError) as ctx:
            self._run()
        self.assertIn("显存", str(ctx.exception))
        self.assertNotIn("args", self.calls)

    def test_unknown_vram_does_not_block(self):
        backend.plan_memory = lambda vram, ram: {
            "vram": "6gb", "env": {}, "gpu_free_mb": 0, "gpu_total_mb": 0,
            "ram_total_mb": 32768, "ram_avail_mb": 24000, "ram_cap_mb": 20000}
        self._run()
        self.assertIn("args", self.calls)

    def test_leftover_tela_process_is_reported_but_not_fatal(self):
        backend.other_tela_processes = lambda: ["1234", "5678"]
        lines = []
        self.nodes.log = lambda *a, **k: lines.append(" ".join(str(x) for x in a))
        self._run()
        self.assertTrue(any("没退干净" in line for line in lines), lines)
        self.assertIn("args", self.calls)

    def test_failed_readback_still_keeps_the_render(self):
        def boom(path, max_frames=0, progress=None):
            raise backend.TelaError("内存不够读回成片")

        backend.read_mp4 = boom
        with self.assertRaises(backend.TelaError) as ctx:
            self._run()
        self.assertIn("成片已经保存", str(ctx.exception))
        self.assertEqual(len(list((self.root / "output").glob("h3_tela_*.mp4"))), 1)

    def test_output_is_never_overwritten(self):
        self._run()
        self._run()
        self.assertEqual(len(list((self.root / "output").glob("h3_tela_*.mp4"))), 2)

    # ---------------------------------------------------------- 负面提示词（--prompt-neg）

    NEG_HELP = "render --checkpoint --ref --prompt-neg <text|@file>"

    def _neg_help(self):
        """默认 stub 的帮助里没有 --prompt-neg；负面提示词用例换成支持的引擎（返回原值好还原）。"""
        old = backend.cli_help
        backend._HELP_CACHE.clear()
        backend.cli_help = lambda exe, timeout=15: self.NEG_HELP
        return old

    def test_cfg_above_one_fills_the_default_negative_prompt(self):
        """引擎原文：--cfg > 1.0 requires a non-empty --prompt-neg。留空就自动补默认的。"""
        old = self._neg_help()
        try:
            self._run(CFG=2.0)
        finally:
            backend.cli_help = old
            backend._HELP_CACHE.clear()
        self.assertTrue(self.calls["neg_arg"].startswith("@"),
                        "负面提示词也要走 @文件：Windows 命令行是 ANSI 编码，中文会被读成乱码")
        self.assertEqual(self.calls["neg_text"], self.nodes.DEFAULT_NEGATIVE_PROMPT)

    def test_cfg_of_one_sends_no_negative_prompt(self):
        old = self._neg_help()
        try:
            self._run(CFG=1.0)
        finally:
            backend.cli_help = old
            backend._HELP_CACHE.clear()
        self.assertNotIn("--prompt-neg", self.calls["args"])

    def test_own_negative_prompt_is_used_verbatim(self):
        old = self._neg_help()
        text = "模糊，低质量，多余的手指，脸部变形"
        try:
            self._run(CFG=2.0, 负面提示词=text)
        finally:
            backend.cli_help = old
            backend._HELP_CACHE.clear()
        self.assertEqual(self.calls["neg_text"], text)

    def test_negative_prompt_is_still_passed_at_cfg_one(self):
        """CFG<=1 时引擎不要求，但用户填了就该传下去。"""
        old = self._neg_help()
        try:
            self._run(CFG=1.0, 负面提示词="blurry, low quality")
        finally:
            backend.cli_help = old
            backend._HELP_CACHE.clear()
        self.assertEqual(self.calls["neg_text"], "blurry, low quality")

    def test_engine_without_prompt_neg_is_explained(self):
        """老引擎没有 --prompt-neg：要说清是引擎不支持，别让人以为是参数写错。"""
        with self.assertRaises(backend.TelaError) as ctx:
            self._run(CFG=2.0)
        self.assertIn("--prompt-neg", str(ctx.exception))

    def test_native_path_gets_the_raw_negative_prompt(self):
        """原生接口走 config JSON（UTF-8），负面提示词传原文，不传 @文件。"""
        import numpy as np
        old_available = backend.native_available
        old_render = backend.render_via_abi
        old_probe = backend.native_probe
        old_help = self._neg_help()
        seen = {}
        backend.native_available = lambda exe: True
        backend.native_probe = lambda exe, env=None: (True, "")

        def fake_native(**kw):
            seen.update(kw)
            kw["output"].write_bytes(b"stub-mp4")
            return {"images": np.zeros((2, 4, 4, 3), dtype="float32"),
                    "audio": {"waveform": np.zeros((1, 2, 64), dtype="float32"), "sample_rate": 32000},
                    "latent": None, "width": 4, "height": 4, "frames": 2, "timings": {}}

        backend.render_via_abi = fake_native
        try:
            self._run(CFG=2.0, 负面提示词="模糊，低质量")
        finally:
            backend.native_available = old_available
            backend.render_via_abi = old_render
            backend.native_probe = old_probe
            backend.cli_help = old_help
            backend._HELP_CACHE.clear()
        self.assertEqual(seen.get("prompt_neg"), "模糊，低质量")
        self.assertFalse(str(seen.get("prompt_neg", "")).startswith("@"))

    # ---------------------------------------------------------- 控件顺序（老工作流按位置存值）

    def test_native_path_returns_video_latent(self):
        """原生接口链路：一次渲染同时拿到画面/声音/潜空间，mp4 仍然落盘。"""
        import numpy as np
        import torch

        old_available = backend.native_available
        old_render = backend.render_via_abi
        old_probe = backend.native_probe
        backend.native_available = lambda exe: True
        backend.native_probe = lambda exe, env=None: (True, "")

        def fake_native(**kw):
            kw["output"].write_bytes(b"stub-mp4")
            return {"images": np.zeros((2, 4, 4, 3), dtype="float32"),
                    "audio": {"waveform": np.zeros((1, 2, 64), dtype="float32"), "sample_rate": 32000},
                    "latent": np.zeros((24, 2, 4, 4), dtype="float32"),
                    "width": 4, "height": 4, "frames": 2, "timings": {}}

        backend.render_via_abi = fake_native
        try:
            images, audio, mp4, latent = self._run()
        finally:
            backend.native_available = old_available
            backend.render_via_abi = old_render
            backend.native_probe = old_probe
        self.assertIsNotNone(latent, "原生接口必须把潜空间带回来")
        self.assertEqual(tuple(latent["samples"].shape), (1, 24, 2, 4, 4))
        self.assertEqual(latent["samples"].dtype, torch.float32)
        self.assertEqual(tuple(images.shape), (2, 4, 4, 3))
        self.assertEqual(audio["sample_rate"], 32000)
        self.assertTrue(Path(mp4).is_file())

    def test_cli_path_is_forced_by_the_env_flag(self):
        """H3_TELA_CLI=1 时即使有原生库也走命令行（逃生口）。"""
        import os
        old_available = backend.native_available
        backend.native_available = lambda exe: True
        os.environ["H3_TELA_CLI"] = "1"
        try:
            _, _, _, latent = self._run()
        finally:
            os.environ.pop("H3_TELA_CLI", None)
            backend.native_available = old_available
        self.assertIsNone(latent)
        self.assertIn("args", self.calls)

    def test_old_engine_with_many_audio_refs_falls_back_to_cli(self):
        """abi v4 只有一轨音频输入：多段参考音频时回退命令行，别把能跑的功能弄坏。"""
        import torch
        old_available = backend.native_available
        old_probe = backend.native_probe
        backend.native_available = lambda exe: True
        backend.native_probe = lambda exe, env=None: (True, "")
        audio = {"waveform": torch.zeros(1, 2, 4410), "sample_rate": 44100}
        try:
            _, _, _, latent = self._run(模式="多模态参考（Ref2VA）", 参考图1=torch.zeros(1, 8, 8, 3),
                                        参考音频1=audio, 参考音频2=audio)
        finally:
            backend.native_available = old_available
            backend.native_probe = old_probe
        self.assertIsNone(latent)
        self.assertIn("args", self.calls)

    def test_h3_latent_socket_with_a_space_is_accepted(self):
        """输入口叫「H3 Latent」（带空格）：ComfyUI 按输入名传参，execute 必须接得住，不能 TypeError。"""
        import torch

        old_canvas = backend.supports_latent_canvas
        old_write = self.nodes._write_latent_canvas
        backend.supports_latent_canvas = lambda exe: True
        self.nodes._write_latent_canvas = lambda latent, work, denoise: {
            "path": work / "latent_canvas.safetensors", "denoise": denoise,
            "width": 832, "height": 480, "frames": 22}
        try:
            self._run(**{"H3 Latent": torch.zeros(1, 24, 7, 30, 52)})
        finally:
            backend.supports_latent_canvas = old_canvas
            self.nodes._write_latent_canvas = old_write
        self.assertIn("args", self.calls, "带空格的输入名不能把 execute 撞成 TypeError")
        self.assertIn("--canvas", self.calls["args"])

    def test_widget_order_is_backward_compatible(self):
        spec = self.nodes.DsaiH3TelaSampler.INPUT_TYPES()
        self.assertEqual(list(spec["required"]), [
            "模式", "提示词", "宽", "高", "时长秒", "步数", "采样器", "CFG", "显存预算", "内存上限MB",
            "声音", "模型", "文本编码器", "视频VAE", "音频VAE",
            "LoRA1", "LoRA1强度", "LoRA1模式", "LoRA2", "LoRA2强度", "LoRA2模式",
            "LoRA3", "LoRA3强度", "LoRA3模式", "LoRA4", "LoRA4强度", "LoRA4模式",
            "分段数量", "重叠帧数", "窗口混合", "窗口锚点", "种子"])
        optional = spec["optional"]

        def is_widget(cfg):
            kind = cfg[0]
            return isinstance(kind, list) or kind in ("STRING", "INT", "FLOAT", "BOOLEAN")

        widgets = [name for name, cfg in optional.items() if is_widget(cfg)]
        self.assertEqual(widgets, [
            "参考视频1路径", "参考视频2路径", "参考视频3路径",
            "参考音频1路径", "参考音频2路径", "参考音频3路径",
            "模型路径", "文本编码器路径", "视频VAE路径", "音频VAE路径",
            "LoRA模式", "回读帧数上限", "加速模式", "参考剪枝", "潜空间降噪", "重制引导", "视频总帧数",
            "钉帧", "关键帧截止",
            "ControlNet模型", "ControlNet模型路径", "ControlNet强度", "ControlNet起始", "ControlNet结束",
            "参考图修饰", "参考视频修饰", "参考模块", "负面提示词"])
        self.assertEqual(len(widgets) + len(spec["required"]), 60)
        self.assertEqual(optional["参考视频1"][0], "VIDEO")
        self.assertEqual(optional["参考音频1"][0], "AUDIO")
        self.assertEqual(optional["LoRA栈"][0], "LORA_STACK")
        self.assertEqual(optional["H3 Latent"][0], "LATENT")
        for index in range(1, 10):
            self.assertEqual(optional[f"参考图{index}"][0], "IMAGE")
        self.assertNotIn("参考 ref", list(self.nodes.LORA_MODES))
        self.assertEqual(self.nodes.DsaiH3TelaSampler.RETURN_TYPES,
                         ("IMAGE", "AUDIO", "STRING", "LATENT"))
        self.assertEqual(self.nodes.DsaiH3TelaSampler.RETURN_NAMES[-1], "video_latent")

    # ---------------------------------------------------------- 重制引导（--remake）

    REMAKE_HELP = "render --checkpoint --ref --remake --cuda-graph --spark"

    def _remake_run(self, **kw):
        """引擎 stub 换成带 --remake 的；默认给齐「1 段引导视频 + 1 张参考图 + viggle 模型」。"""
        import torch
        old_help, old_frames = backend.cli_help, backend.video_frames
        backend.cli_help = lambda exe, timeout=15: self.REMAKE_HELP
        backend.video_frames = lambda path: 22
        args = dict(模式="多模态参考（Ref2VA）", 重制引导=True,
                    模型="viggle_remake_swap_pruned_int8_convrot.safetensors",
                    参考图1=torch.zeros(1, 8, 8, 3), 参考视频1路径=str(self._clip()),
                    时长秒=3.04)
        args.update(kw)
        try:
            return self._run(**args)
        finally:
            backend.cli_help, backend.video_frames = old_help, old_frames

    def test_remake_flag_reaches_the_command_and_guide_stays_ref(self):
        self._remake_run()
        argv = self.calls["args"]
        self.assertEqual(argv[argv.index("--remake") + 1], "on")
        self.assertNotIn("--guide", argv, "0.6.1 的重制引导要求引导视频走 --ref")
        self.assertEqual(argv[argv.index("--frames") + 1], "22", "成片不能比引导视频长")

    def test_remake_off_by_default(self):
        import torch
        self._run(模式="多模态参考（Ref2VA）", 参考图1=torch.zeros(1, 8, 8, 3),
                  参考视频1路径=str(self._clip()))
        self.assertNotIn("--remake", self.calls["args"])

    def test_remake_needs_a_viggle_checkpoint(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._remake_run(模型="c.safetensors")
        self.assertIn("viggle_remake", str(ctx.exception))

    def test_remake_needs_exactly_one_guide(self):
        with self.assertRaises(backend.TelaError):
            self._remake_run(参考视频2路径=str(self._clip("clip2.mp4")))
        with self.assertRaises(backend.TelaError):
            self._remake_run(参考视频1=None, 参考视频1路径="")

    def test_remake_needs_a_reference_image(self):
        with self.assertRaises(backend.TelaError):
            self._remake_run(参考图1=None)

    def test_remake_needs_a_new_engine(self):
        import torch
        old_help = backend.cli_help
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref"
        try:
            with self.assertRaises(backend.TelaError) as ctx:
                self._run(模式="多模态参考（Ref2VA）", 重制引导=True,
                          模型="viggle_remake_swap_pruned_int8_convrot.safetensors",
                          参考图1=torch.zeros(1, 8, 8, 3), 参考视频1路径=str(self._clip()))
        finally:
            backend.cli_help = old_help
        self.assertIn("--remake", str(ctx.exception))

    # ---------------------------------------------------------- 视频总帧数

    def test_total_frames_input_sets_the_frame_count(self):
        self._run(视频总帧数=240)
        self.assertEqual(self.calls["args"][self.calls["args"].index("--frames") + 1], "226")

    def test_total_frames_zero_falls_back_to_seconds(self):
        self._run(视频总帧数=0, 时长秒=3.04)
        self.assertEqual(self.calls["args"][self.calls["args"].index("--frames") + 1], "73")

    def test_total_frames_logs_that_seconds_is_overridden(self):
        """两个参数都在，日志要说清按总帧数出片、「时长秒」不生效。"""
        logs = []
        old = self.nodes.log
        self.nodes.log = lambda *a, **k: logs.append(" ".join(str(x) for x in a))
        try:
            self._run(视频总帧数=240, 时长秒=5.0)
        finally:
            self.nodes.log = old
        text = "\n".join(logs)
        self.assertIn("视频总帧数", text)
        self.assertIn("时长秒", text)
        self.assertIn("不生效", text)

    def test_total_frames_too_short_is_explained(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._run(视频总帧数=21)
        self.assertIn("22", str(ctx.exception))

    def test_total_frames_never_exceeds_the_guide_in_remake(self):
        self._remake_run(视频总帧数=240)
        self.assertEqual(self.calls["args"][self.calls["args"].index("--frames") + 1], "22")

    def test_remake_needs_ref2va_mode(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._remake_run(模式="文生视频（T2VA）", 参考图1=None, 参考视频1=None, 参考视频1路径="")
        self.assertIn("Ref2VA", str(ctx.exception))

    # ---------------------------------------------------------- 钉帧（--pins）

    PINS_HELP = "render --checkpoint --ref --pins --keyframe-until --cuda-graph --spark"

    def _pins_run(self, **kw):
        import torch
        old_help = backend.cli_help
        backend.cli_help = lambda exe, timeout=15: self.PINS_HELP
        args = dict(模式="多模态参考（Ref2VA）", 参考图1=torch.zeros(1, 8, 8, 3),
                    参考图2=torch.zeros(1, 8, 8, 3), 钉帧="f0,none", 关键帧截止=0.5)
        args.update(kw)
        try:
            return self._run(**args)
        finally:
            backend.cli_help = old_help

    def test_pins_reach_the_command(self):
        self._pins_run()
        argv = self.calls["args"]
        self.assertEqual(argv[argv.index("--pins") + 1], "f0,none")
        self.assertEqual(argv[argv.index("--keyframe-until") + 1], "0.5")

    def test_pins_off_by_default(self):
        import torch
        self._run(模式="多模态参考（Ref2VA）", 参考图1=torch.zeros(1, 8, 8, 3))
        self.assertNotIn("--pins", self.calls["args"])
        self.assertNotIn("--keyframe-until", self.calls["args"])

    def test_pins_count_must_match_pictures(self):
        with self.assertRaises(backend.TelaError):
            self._pins_run(钉帧="f0")

    def test_keyframe_until_cannot_be_windowed(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._pins_run(分段数量=2, 时长秒=3.04)
        self.assertIn("分窗", str(ctx.exception))

    def test_pins_beyond_the_frame_count_are_rejected(self):
        """引擎对越界钉帧是硬错误（pin N must be in [0, 帧数)）：插件提前拦下，并按帧数来源给提示。"""
        with self.assertRaises(backend.TelaError) as ctx:
            self._pins_run(钉帧="f0,f22")          # 默认时长 0.92 秒 = 22 帧
        self.assertIn("钉帧", str(ctx.exception))
        self.assertIn("时长秒", str(ctx.exception))

    def test_pins_beyond_total_frames_point_at_the_frame_count_widget(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._pins_run(钉帧="f0,f100", 视频总帧数=22)
        self.assertIn("视频总帧数", str(ctx.exception))

    def test_pins_need_a_new_engine(self):
        import torch
        old_help = backend.cli_help
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref"
        try:
            with self.assertRaises(backend.TelaError) as ctx:
                self._run(模式="多模态参考（Ref2VA）", 钉帧="f0",
                          参考图1=torch.zeros(1, 8, 8, 3))
        finally:
            backend.cli_help = old_help
        self.assertIn("--pins", str(ctx.exception))

    # ---------------------------------------------------------- ControlNet

    CN_HELP = "render --checkpoint --ref --controlnet --control --cuda-graph --spark"

    def _cn_run(self, **kw):
        import torch
        old_help = backend.cli_help
        backend.cli_help = lambda exe, timeout=15: self.CN_HELP
        args = dict(ControlNet模型="cn.safetensors", ControlNet控制图=torch.zeros(1, 8, 8, 3))
        args.update(kw)
        try:
            return self._run(**args)
        finally:
            backend.cli_help = old_help

    def test_controlnet_flags_reach_the_command(self):
        self._cn_run()
        argv = self.calls["args"]
        self.assertEqual(argv[argv.index("--controlnet") + 1], "cn.safetensors:1")
        control = argv[argv.index("--control") + 1]
        self.assertTrue(control.endswith(".png"))
        self.assertTrue(self.calls["refs_exist"][control], "控制图必须先落盘")

    def test_controlnet_strength_and_range(self):
        self._cn_run(ControlNet强度=0.6, ControlNet起始=0.2, ControlNet结束=0.8)
        argv = self.calls["args"]
        self.assertEqual(argv[argv.index("--controlnet") + 1], "cn.safetensors:0.6:0.2:0.8")

    def test_controlnet_off_by_default(self):
        self._run()
        self.assertNotIn("--controlnet", self.calls["args"])
        self.assertNotIn("--control", self.calls["args"])

    def test_controlnet_needs_control(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._cn_run(ControlNet控制图=None)
        self.assertIn("控制素材", str(ctx.exception))

    def test_control_needs_model(self):
        import torch
        with self.assertRaises(backend.TelaError) as ctx:
            self._cn_run(ControlNet模型="不用 ControlNet", ControlNet控制图=torch.zeros(1, 8, 8, 3))
        self.assertIn("--controlnet", str(ctx.exception))

    def test_controlnet_rejects_windowing(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._cn_run(分段数量=2, 时长秒=3.04)
        self.assertIn("分窗", str(ctx.exception))

    def test_controlnet_rejects_pcrg_and_codec(self):
        """要在找 CodecOPSD LoRA 之前就报「ControlNet 不支持」，别先让人去下载 LoRA。"""
        for mode in ("pcrg（免训练剪枝）", "codec（H.264 剪枝，要 LoRA）"):
            with self.assertRaises(backend.TelaError, msg=mode) as ctx:
                self._cn_run(参考剪枝=mode)
            self.assertIn("ControlNet", str(ctx.exception), msg=mode)

    def test_controlnet_rejects_int4_checkpoint(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._cn_run(模型="minimax-h3-ref2va-int4.safetensors")
        self.assertIn("INT8", str(ctx.exception))

    def test_controlnet_rejects_two_control_inputs(self):
        import torch
        with self.assertRaises(backend.TelaError):
            self._cn_run(ControlNet控制视频=FakeVideo(source=str(self._clip())),
                         ControlNet控制图=torch.zeros(1, 8, 8, 3))

    def test_controlnet_needs_a_capable_engine(self):
        import torch
        old_help = backend.cli_help
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref"
        try:
            with self.assertRaises(backend.TelaError) as ctx:
                self._run(ControlNet模型="cn.safetensors", ControlNet控制图=torch.zeros(1, 8, 8, 3))
        finally:
            backend.cli_help = old_help
        self.assertIn("--controlnet", str(ctx.exception))

    # ---------------------------------------------------------- 参考修饰符 / 参考模块

    MOD_HELP = ("render --checkpoint --ref <path>[:<size>|:match|:max][:w<range>][:prompt] "
                "--refmod <name|path>[:strength[:copies]] --remake --pins --keyframe-until "
                "--controlnet --control --cuda-graph --spark")

    def _mod_run(self, **kw):
        import torch
        old_help = backend.cli_help
        backend.cli_help = lambda exe, timeout=15: self.MOD_HELP
        args = dict(模式="多模态参考（Ref2VA）", 参考图1=torch.zeros(1, 8, 8, 3),
                    参考视频1路径=str(self._clip()))
        args.update(kw)
        try:
            return self._run(**args)
        finally:
            backend.cli_help = old_help

    def _refs_of(self, argv):
        return [a for i, a in enumerate(argv) if i and argv[i - 1] == "--ref"]

    def test_ref_modifiers_reach_the_command(self):
        self._mod_run(参考图修饰="match:w0", 参考视频修饰="w0-1")
        refs = self._refs_of(self.calls["args"])
        self.assertTrue(refs[0].endswith(".png:match:w0"), refs[0])
        self.assertTrue(refs[1].endswith(".mp4:w0-1"), refs[1])

    def test_refmods_reach_the_command(self):
        self._mod_run(参考模块="myref:0.8:2\n# 注释\n\nother")
        argv = self.calls["args"]
        entries = [a for i, a in enumerate(argv) if i and argv[i - 1] == "--refmod"]
        self.assertEqual(entries, ["myref:0.8:2", "other"])

    def test_ref_modifiers_off_by_default(self):
        self._mod_run()
        refs = self._refs_of(self.calls["args"])
        self.assertTrue(refs[0].endswith(".png"))
        self.assertTrue(refs[1].endswith(".mp4"))
        self.assertNotIn("--refmod", self.calls["args"])

    def test_match_is_rejected_on_video(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._mod_run(参考视频修饰="match")
        self.assertIn("image-only", str(ctx.exception))

    def test_unreadable_modifier_is_rejected(self):
        with self.assertRaises(backend.TelaError):
            self._mod_run(参考图修饰="foo bar")

    def test_remake_rejects_prompt_modifier(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._mod_run(重制引导=True, 模型="viggle_remake_swap_pruned_int8_convrot.safetensors",
                          参考图修饰="prompt")
        self.assertIn("prompt", str(ctx.exception))

    def test_pcrg_rejects_prompt_guide(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._mod_run(参考剪枝="pcrg（免训练剪枝）", 参考视频修饰="prompt")
        self.assertIn("pcrg", str(ctx.exception))

    def test_forced_audio_rejects_prompt_guide(self):
        old_audio = backend.video_has_audio
        backend.video_has_audio = lambda path: True
        try:
            with self.assertRaises(backend.TelaError) as ctx:
                self._mod_run(声音="沿用参考原声 forced", 参考视频修饰="prompt")
        finally:
            backend.video_has_audio = old_audio
        self.assertIn("prompt", str(ctx.exception))

    def test_refmod_missing_file_is_reported(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self._mod_run(参考模块="E:\\nope\\x.safetensors")
        self.assertIn("x.safetensors", str(ctx.exception))


class LatentBridgeTests(unittest.TestCase):
    """H3 Latent 输入 / video_latent 输出的纯函数部分（不碰显存、不碰引擎）。"""

    def setUp(self):
        self.nodes = sys.modules["dsai_h3_tela.nodes"]
        self.old_log = self.nodes.log
        self.nodes.log = lambda *a, **k: None
        self.tmp = _scratch()
        self.work = Path(self.tmp.name)

    def tearDown(self):
        self.nodes.log = self.old_log
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def _latent(self, t=2, h=8, w=8, batch=1):
        import torch
        return {"samples": torch.zeros(batch, 24, t, h, w, dtype=torch.float32)}

    def test_video_latent_is_accepted(self):
        import torch
        video = self.nodes._split_h3_latent(self._latent())
        self.assertEqual(tuple(video.shape), (1, 24, 2, 8, 8))
        self.assertEqual(video.dtype, torch.float32)
        self.assertTrue(video.is_contiguous())

    def test_four_dimensional_latent_is_accepted(self):
        import torch
        value = {"samples": torch.zeros(24, 7, 6, 4, dtype=torch.float32)}
        video = self.nodes._split_h3_latent(value)
        self.assertEqual(tuple(video.shape), (1, 24, 7, 6, 4))

    def test_nested_av_latent_uses_the_video_part(self):
        import torch

        class Nested:
            tensors = (torch.zeros(1, 24, 2, 8, 8), torch.zeros(1, 32, 2, 10))

        video = self.nodes._split_h3_latent({"samples": Nested()})
        self.assertEqual(tuple(video.shape), (1, 24, 2, 8, 8))

    def test_batch_keeps_only_the_first(self):
        video = self.nodes._split_h3_latent(self._latent(batch=3))
        self.assertEqual(tuple(video.shape), (1, 24, 2, 8, 8))

    def test_wrong_channel_count_is_explained(self):
        import torch
        with self.assertRaises(backend.TelaError) as ctx:
            self.nodes._split_h3_latent({"samples": torch.zeros(1, 16, 2, 8, 8)})
        self.assertIn("24", str(ctx.exception))

    def test_bad_temporal_length_is_explained(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self.nodes._split_h3_latent(self._latent(t=3))
        self.assertIn("5×n+2", str(ctx.exception))

    def test_missing_samples_is_explained(self):
        with self.assertRaises(backend.TelaError):
            self.nodes._split_h3_latent({"noise_mask": None})

    def test_canvas_file_uses_tela_layout_and_geometry(self):
        from safetensors.torch import load_file

        result = self.nodes._write_latent_canvas(self._latent(t=7, h=6, w=4), self.work, 0.4)
        stored = load_file(str(result["path"]))
        self.assertEqual(list(stored), ["video"])
        self.assertEqual(tuple(stored["video"].shape), (24, 7, 6, 4))
        self.assertEqual(result["denoise"], 0.4)
        self.assertEqual((result["width"], result["height"]), (64, 96))
        self.assertEqual(result["frames"], 22)          # (7-2)//5*17+5

    def test_denoise_one_is_rejected(self):
        with self.assertRaises(backend.TelaError) as ctx:
            self.nodes._write_latent_canvas(self._latent(), self.work, 1.0)
        self.assertIn("小于 1.0", str(ctx.exception))

    def test_denoise_is_clamped_to_a_usable_range(self):
        result = self.nodes._write_latent_canvas(self._latent(), self.work, 0.0)
        self.assertEqual(result["denoise"], 0.01)


class EngineOptionTests(unittest.TestCase):
    """把 argv 翻成原生接口的 key=value，别把 -o / 提示词 / 尺寸带进引擎参数。"""

    def test_prompt_output_and_geometry_are_stripped(self):
        argv = ["tela.exe", "render", "--checkpoint", "c.safetensors", "--prompt", "a cat",
                "--width", "832", "--height", "480", "--frames", "73", "--seed", "1",
                "--cfg", "1", "--steps", "5", "--sampler", "lcm", "-o", "out.mp4"]
        options, refs = backend.cli_to_engine_options(argv)
        self.assertEqual(refs, [])
        self.assertNotIn("prompt=a cat", options)
        self.assertIn("checkpoint=c.safetensors", options)
        self.assertIn("steps=5", options)
        self.assertIn("sampler=lcm", options)
        self.assertFalse([o for o in options if o.startswith(("width=", "height=", "frames=", "seed=", "cfg="))])

    def test_repeated_flags_are_kept_in_order(self):
        argv = ["tela.exe", "render", "--lora", "a:1:branch", "--lora", "b:0.5:branch",
                "--ref", "p1.png", "--ref", "v1.mp4", "--ref", "a1.wav"]
        options, refs = backend.cli_to_engine_options(argv)
        self.assertEqual([o for o in options if o.startswith("lora=")],
                         ["lora=a:1:branch", "lora=b:0.5:branch"])
        self.assertEqual(refs, ["p1.png", "v1.mp4", "a1.wav"])

    def test_flags_without_value_become_on(self):
        options, _ = backend.cli_to_engine_options(["tela.exe", "render", "--facefix"])
        self.assertIn("facefix=on", options)

    def test_refs_are_split_by_extension(self):
        pictures, guides, audios = backend.split_refs(["p.png", "a.mp4", "b.wav", "c.webp"])
        self.assertEqual(pictures, ["p.png", "c.webp"])
        self.assertEqual(guides, ["a.mp4"])
        self.assertEqual(audios, ["b.wav"])

    def test_unknown_reference_extension_is_rejected(self):
        with self.assertRaises(backend.TelaError):
            backend.split_refs(["weird.xyz"])

    def test_native_library_is_looked_up_next_to_the_exe(self):
        with _scratch() as tmp:
            bin_dir = Path(tmp) / "bin"          # tmp 本身就是 _scratch() 建好的目录
            bin_dir.mkdir()
            exe = bin_dir / "tela.exe"
            exe.write_bytes(b"stub")
            self.assertFalse(backend.native_available(exe))
            (bin_dir / "h3.dll").write_bytes(b"stub")
            self.assertTrue(backend.native_available(exe))
            self.assertEqual(backend.native_library(exe).name, "h3.dll")

    def test_tela_dll_is_used_when_h3_dll_is_absent(self):
        """0.5.23 起的引擎只有 tela.dll（符号 tela_*）：不认它的话 0.6.1 永远走命令行、拿不到潜空间。"""
        with _scratch() as tmp:
            bin_dir = Path(tmp) / "bin"          # tmp 本身就是 _scratch() 建好的目录
            bin_dir.mkdir()
            exe = bin_dir / "tela.exe"
            exe.write_bytes(b"stub")
            (bin_dir / "tela.dll").write_bytes(b"stub")
            self.assertTrue(backend.native_available(exe))
            self.assertEqual(backend.native_library(exe).name, "tela.dll")
            (bin_dir / "h3.dll").write_bytes(b"stub")
            self.assertEqual(backend.native_library(exe).name, "h3.dll", "两代都在时优先 h3.dll")


class ArchivePlanTests(unittest.TestCase):
    """半截包不能被当成「已下载」：以前只判断文件存不存在，264 MB 的残包会直接去校验然后报错。"""

    def setUp(self):
        self.runtime = sys.modules["dsai_h3_tela.runtime"]

    def test_complete_archive_is_reused(self):
        self.assertEqual(self.runtime._archive_plan(True, 629624367, 629624367), "skip")

    def test_partial_archive_resumes_instead_of_failing(self):
        self.assertEqual(self.runtime._archive_plan(False, 264 * 1024 * 1024, 629624367), "resume")

    def test_corrupt_full_size_archive_is_redownloaded(self):
        self.assertEqual(self.runtime._archive_plan(False, 629624367, 629624367), "fresh")

    def test_zero_byte_archive_is_redownloaded(self):
        self.assertEqual(self.runtime._archive_plan(False, 0, 629624367), "fresh")

    def test_unknown_total_redownloads(self):
        self.assertEqual(self.runtime._archive_plan(False, 264 * 1024 * 1024, 0), "fresh")

    def test_truncated_zip_is_detected_as_incomplete(self):
        with _scratch() as tmp:
            folder = Path(tmp)
            full = folder / "full.zip"
            with zipfile.ZipFile(full, "w") as package:
                package.writestr("bin/tela.exe", b"x" * 5000)
            blob = full.read_bytes()
            half = folder / "half.zip"
            half.write_bytes(blob[: len(blob) // 2])
            self.assertTrue(self.runtime._looks_complete(full))
            self.assertFalse(self.runtime._looks_complete(half))


class ParallelDownloadTests(unittest.TestCase):
    """分段下载的区间计算：必须首尾相接、不重叠、不越界，续传时只下剩下的。"""

    def setUp(self):
        self.runtime = sys.modules["dsai_h3_tela.runtime"]

    def test_pieces_cover_the_whole_range(self):
        total, workers = 629624367, 4
        pieces = self.runtime._piece_ranges(total, 0, workers)
        self.assertEqual(len(pieces), workers)
        self.assertEqual(pieces[0][0], 0)
        self.assertEqual(pieces[-1][1], total - 1)
        for (start, end), (next_start, _) in zip(pieces, pieces[1:]):
            self.assertEqual(end + 1, next_start, "分段之间不能有缝也不能重叠")
        self.assertEqual(sum(end - start + 1 for start, end in pieces), total)

    def test_resume_only_downloads_the_rest(self):
        pieces = self.runtime._piece_ranges(1000, 400, 3)
        self.assertEqual(pieces[0][0], 400)
        self.assertEqual(pieces[-1][1], 999)
        self.assertEqual(sum(end - start + 1 for start, end in pieces), 600)

    def test_already_complete_has_no_pieces(self):
        self.assertEqual(self.runtime._piece_ranges(100, 100, 4), [])
        self.assertEqual(self.runtime._piece_ranges(100, 120, 4), [])

    def test_tiny_remainder_uses_one_piece(self):
        self.assertEqual(self.runtime._piece_ranges(1010, 1000, 1), [(1000, 1009)])
        # 剩下的字节比线程数还少：退化成一段，别切出 0 长度的段
        self.assertEqual(self.runtime._piece_ranges(1002, 1000, 4), [(1000, 1001)])

    def test_worker_count_is_bounded(self):
        self.assertGreaterEqual(self.runtime.PARALLEL_CONNECTIONS, 2)
        self.assertLessEqual(self.runtime.PARALLEL_CONNECTIONS, 8)


class ChinesePathTests(unittest.TestCase):
    """原生接口按 ANSI 打开文件：中文目录里的 LoRA 会被报 `LoRA not found`，
    所以要给引擎一个纯英文别名（同盘硬链接，不复制数据）。"""

    def setUp(self):
        self.tmp = _scratch()
        self.root = Path(self.tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def _chinese_file(self, name="taomate.safetensors", blob=b"x" * 4096):
        folder = self.root / "模型" / "加速"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        path.write_bytes(blob)
        return path

    def test_chinese_lora_path_gets_an_ascii_alias(self):
        source = self._chinese_file()
        options = backend._ascii_option_paths([f"lora={source}:1:branch"], self.work)
        self.assertEqual(len(options), 1)
        key, _, value = options[0].partition("=")
        self.assertEqual(key, "lora")
        self.assertTrue(value.endswith(":1:branch"), value)
        alias = Path(value[: -len(":1:branch")])
        self.assertTrue(alias.is_file())
        self.assertEqual(alias.read_bytes(), source.read_bytes(), "别名必须是同一份数据")
        self.assertTrue(str(alias).isascii(), "交给引擎的路径必须全是英文")

    def test_ascii_paths_are_left_alone(self):
        plain = self.root / "pika.safetensors"
        plain.write_bytes(b"y" * 128)
        self.assertEqual(backend._ascii_option_paths([f"lora={plain}:0.7:ref"], self.work),
                         [f"lora={plain}:0.7:ref"])

    def test_non_path_options_are_left_alone(self):
        options = ["steps=4", "sampler=euler", "spark=on"]
        self.assertEqual(backend._ascii_option_paths(options, self.work), options)

    def test_missing_file_is_left_alone(self):
        ghost = self.root / "模型" / "nope.safetensors"
        self.assertEqual(backend._ascii_option_paths([f"lora={ghost}:1:branch"], self.work),
                         [f"lora={ghost}:1:branch"])

    def test_lora_spec_suffix_is_kept(self):
        self.assertEqual(backend._split_lora_option("D:/a/b:1:fold"), ("D:/a/b", ":1:fold"))
        self.assertEqual(backend._split_lora_option("D:/a/b"), ("D:/a/b", ""))
        self.assertEqual(backend._split_lora_option("D:/a/b:0.7:ref"), ("D:/a/b", ":0.7:ref"))
        # 不是挂法后缀就别乱拆
        self.assertEqual(backend._split_lora_option("D:/a/b:1:weird"), ("D:/a/b:1:weird", ""))


class AsciiSafeTests(unittest.TestCase):
    """非 ASCII 参考文件：不同目录里清洗后同名的文件不能互相覆盖。"""

    def setUp(self):
        self.nodes = sys.modules["dsai_h3_tela.nodes"]
        self.tmp = _scratch()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def test_two_chinese_files_that_clean_to_the_same_name_stay_separate(self):
        first = self.root / "素材A" / "动作.mp4"
        second = self.root / "素材B" / "表情.mp4"
        for path, payload in ((first, b"AAA"), (second, b"BBB")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        work = self.root / "work"
        work.mkdir()

        a = self.nodes._ascii_safe(first, work, "参考视频1", "video_1")
        b = self.nodes._ascii_safe(second, work, "参考视频2", "video_2")

        self.assertNotEqual(a, b, "两个来源不能写到同一个临时文件")
        self.assertEqual(a.read_bytes(), b"AAA")
        self.assertEqual(b.read_bytes(), b"BBB")
        self.assertTrue(str(a).isascii() and str(b).isascii())

    def test_ascii_path_is_returned_untouched(self):
        path = self.root / "clip.mp4"
        path.write_bytes(b"x")
        self.assertEqual(self.nodes._ascii_safe(path, self.root, "参考视频1", "video_1"), path)


class VersionTests(unittest.TestCase):
    """__init__.__version__ 必须和 pyproject.toml 的 version 一致（0.3.6 / 0.3.7 两次发布都漏改过）。"""

    def test_dunder_version_matches_pyproject(self):
        import re

        text = (PLUGIN / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
        self.assertIsNotNone(match, "pyproject.toml 里没找到 version")
        module = sys.modules["dsai_h3_tela"]
        self.assertEqual(module.__version__, match.group(1))


class InstallLockTests(unittest.TestCase):
    """安装锁：拿到锁要起心跳、退出要放锁；must_hold（「安装或更新」）时没拿到锁绝不能返回。"""

    def setUp(self):
        self.tmp = _scratch()
        self.path = Path(self.tmp.name) / "install.lock"

    def tearDown(self):
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def test_lock_is_taken_and_released(self):
        with runtime._InstallFileLock(self.path, wait_seconds=0) as lock:
            self.assertTrue(lock.held)
            self.assertTrue(self.path.is_file())
        self.assertFalse(self.path.exists(), "退出时必须放锁")

    def test_must_hold_never_returns_without_the_lock(self):
        self.path.write_text("999999", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            with runtime._InstallFileLock(self.path, wait_seconds=0, must_hold=True):
                pass
        self.assertTrue(self.path.is_file(), "别人的锁不能被我们删掉")

    def test_stale_lock_is_reclaimed(self):
        self.path.write_text("999999", encoding="utf-8")
        old = time.time() - 3600
        os.utime(self.path, (old, old))
        with runtime._InstallFileLock(self.path, wait_seconds=0) as lock:
            self.assertTrue(lock.held, "超过 30 分钟的锁应该被当成上次装崩留下的")


class OpenerTests(unittest.TestCase):
    """没读到 Windows 系统代理时，不能把 HTTP_PROXY / HTTPS_PROXY 环境变量屏蔽掉。"""

    def test_environment_proxy_is_honoured(self):
        import urllib.request

        original_proxy = runtime._windows_proxy
        keys = ("HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy")
        original_env = {key: os.environ.get(key) for key in keys}
        runtime._windows_proxy = lambda: None
        os.environ["HTTP_PROXY"] = "http://127.0.0.1:9/"
        os.environ.pop("NO_PROXY", None)
        os.environ.pop("no_proxy", None)
        try:
            opener = runtime._opener()
        finally:
            runtime._windows_proxy = original_proxy
            for key, value in original_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        handler = next(h for h in opener.handlers if isinstance(h, urllib.request.ProxyHandler))
        self.assertEqual(handler.proxies.get("http"), "http://127.0.0.1:9/")


class LoraLoaderTests(unittest.TestCase):

    def setUp(self):
        self.nodes = sys.modules["dsai_h3_tela.nodes"]
        self.old_resolve = backend.resolve_lora
        self.old_log = backend.log
        backend.resolve_lora = lambda name: Path(str(name))
        backend.log = lambda *a, **k: None

    def tearDown(self):
        backend.resolve_lora = self.old_resolve
        backend.log = self.old_log

    def test_outputs_standard_triples(self):
        (stack,) = self.nodes.DsaiH3TelaLoraLoader().execute(LoRA="x.safetensors", 强度=0.8)
        self.assertEqual(stack, [("x.safetensors", 0.8, 0.8)])

    def test_chaining_keeps_the_previous_stack(self):
        (stack,) = self.nodes.DsaiH3TelaLoraLoader().execute(
            LoRA="y.safetensors", 强度=0.5, LoRA栈=[("x.safetensors", 0.8, 0.8)])
        self.assertEqual(stack, [("x.safetensors", 0.8, 0.8), ("y.safetensors", 0.5, 0.5)])

    def test_none_only_passes_the_incoming_stack_through(self):
        (stack,) = self.nodes.DsaiH3TelaLoraLoader().execute(
            LoRA="不挂 LoRA", LoRA栈=[("x.safetensors", 1.0, 1.0)])
        self.assertEqual(stack, [("x.safetensors", 1.0, 1.0)])

    def test_missing_file_is_reported_at_the_loader(self):
        def boom(name):
            raise backend.TelaError(f"LoRA {name} not found in models/loras.")

        backend.resolve_lora = boom
        with self.assertRaises(backend.TelaError):
            self.nodes.DsaiH3TelaLoraLoader().execute(LoRA="gone.safetensors")

    def test_node_ids_do_not_change(self):
        mappings = self.nodes.NODE_CLASS_MAPPINGS
        self.assertEqual(mappings["DsaiH3TelaSampler"], self.nodes.DsaiH3TelaSampler)
        self.assertEqual(mappings["DsaiH3TelaRuntime"], self.nodes.DsaiH3TelaRuntime)
        self.assertEqual(mappings["DsaiH3TelaLoraLoader"], self.nodes.DsaiH3TelaLoraLoader)


class LoraStackFormatTests(unittest.TestCase):
    def test_standard_triples(self):
        self.assertEqual(backend.lora_stack_items([("a", 0.8, 1.0), ("b", 0.5, 0.5)]),
                         [("a", 0.8, 1.0), ("b", 0.5, 0.5)])

    def test_dict_records(self):
        self.assertEqual(
            backend.lora_stack_items([{"lora": "a", "strength_model": 0.7, "clip_strength": 0.3}]),
            [("a", 0.7, 0.3)])

    def test_single_record_without_a_list(self):
        self.assertEqual(backend.lora_stack_items(("a", 0.8, 1.0)), [("a", 0.8, 1.0)])
        self.assertEqual(backend.lora_stack_items({"lora": "a", "strength": 0.8}), [("a", 0.8, 0.8)])

    def test_bare_names_default_to_full_strength(self):
        self.assertEqual(backend.lora_stack_items(["a", "b"]), [("a", 1.0, 1.0), ("b", 1.0, 1.0)])

    def test_empty_stacks(self):
        for empty in (None, [], (), (None,), [None], [{"lora": None}]):
            self.assertEqual(backend.lora_stack_items(empty), [])

    def test_placeholders_are_skipped(self):
        self.assertEqual(backend.lora_stack_items([("a", 1.0, 1.0), None, ("none", 1.0, 1.0)]),
                         [("a", 1.0, 1.0)])

    def test_numeric_strings_are_accepted(self):
        self.assertEqual(backend.lora_stack_items([("a", "0.8", "1.0")]), [("a", 0.8, 1.0)])

    def test_wrong_type_is_rejected(self):
        for bad in (42, "a.safetensors", object()):
            with self.assertRaises(backend.TelaError):
                backend.lora_stack_items(bad)

    def test_bad_strength_is_rejected(self):
        with self.assertRaises(backend.TelaError):
            backend.lora_stack_items([("a", "strong", 1.0)])


class ForcedAudioTests(unittest.TestCase):
    def test_needs_exactly_one_video(self):
        with self.assertRaises(backend.TelaError):
            backend.validate_forced_audio([], [])
        with self.assertRaises(backend.TelaError):
            backend.validate_forced_audio([Path("a.mp4"), Path("b.mp4")], [])

    def test_rejects_separate_audio(self):
        with self.assertRaises(backend.TelaError):
            backend.validate_forced_audio([Path("a.mp4")], [Path("x.wav")])

    def test_rejects_silent_video(self):
        old = backend.video_has_audio
        backend.video_has_audio = lambda path: False
        try:
            with self.assertRaises(backend.TelaError):
                backend.validate_forced_audio([Path("a.mp4")], [])
        finally:
            backend.video_has_audio = old

    def test_accepts_one_video_with_sound(self):
        old = backend.video_has_audio
        backend.video_has_audio = lambda path: True
        try:
            backend.validate_forced_audio([Path("a.mp4")], [])
        finally:
            backend.video_has_audio = old


class ReadbackBudgetTests(unittest.TestCase):
    def test_memory_estimate(self):
        self.assertEqual(backend.readback_memory_mb(832, 480, 73),
                         int(73 * 832 * 480 * 3 * 4 / 1024 / 1024))
        self.assertEqual(backend.readback_memory_mb(832, 480, 0), 0)

    def test_budget_is_a_share_of_total_ram(self):
        self.assertEqual(backend.readback_budget_mb({"ram_total_mb": 32768}), int(32768 * 0.45))
        self.assertEqual(backend.readback_budget_mb({}), 12288)


class HelpCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = _scratch()
        self.root = Path(self.tmp.name)
        self.calls = 0
        self.old = backend.cli_help
        backend._HELP_CACHE.clear()

        def counting(exe, timeout=15):
            self.calls += 1
            return "render --checkpoint --guide"

        backend.cli_help = counting

    def tearDown(self):
        backend.cli_help = self.old
        backend._HELP_CACHE.clear()
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def test_help_is_cached_per_executable(self):
        exe = self.root / "tela.exe"
        exe.write_bytes(b"stub")
        self.assertEqual(backend.cached_help(exe), "render --checkpoint --guide")
        self.assertEqual(backend.cached_help(exe), "render --checkpoint --guide")
        self.assertEqual(self.calls, 1)
        exe.write_bytes(b"stub2")              # 文件变了要重新问
        backend.cached_help(exe)
        self.assertEqual(self.calls, 2)

    def test_uses_guide_only_for_a_single_video(self):
        exe = self.root / "tela.exe"
        exe.write_bytes(b"stub")
        self.assertTrue(backend.uses_guide(exe, [Path("a.mp4")]))
        self.assertFalse(backend.uses_guide(exe, []))
        self.assertFalse(backend.uses_guide(exe, [Path("a.mp4"), Path("b.mp4")]))

    def test_engine_without_guide_never_converges(self):
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref"
        exe = self.root / "tela2.exe"
        exe.write_bytes(b"stub")
        self.assertFalse(backend.uses_guide(exe, [Path("a.mp4")]))


class SaveImageTests(unittest.TestCase):
    def setUp(self):
        self.nodes = sys.modules["dsai_h3_tela.nodes"]
        self.tmp = _scratch()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        shutil.rmtree(self.tmp.name, ignore_errors=True)

    def _saved(self, image, name):
        import numpy as np
        from PIL import Image
        path = self.nodes._save_image(image, self.root / name, "测试图")
        return np.asarray(Image.open(path))

    def test_batch_uses_the_first_frame(self):
        import torch
        batch = torch.zeros(2, 4, 4, 3)
        batch[0, 0, 0] = 1.0
        array = self._saved(batch, "a.png")
        self.assertEqual(array.shape, (4, 4, 3))
        self.assertTrue((array[0, 0] == 255).all())

    def test_single_channel_and_alpha(self):
        import torch
        array = self._saved(torch.full((4, 4, 1), 0.5), "b.png")
        self.assertEqual(array.shape, (4, 4, 3))
        rgba = torch.zeros(4, 4, 4)
        rgba[..., 3] = 1.0
        array = self._saved(rgba, "c.png")
        self.assertEqual(array.shape, (4, 4, 3))

    def test_out_of_range_values_are_clipped(self):
        import torch
        array = self._saved(torch.tensor([[[-1.0, 0.5, 2.0]]]), "d.png")
        self.assertEqual(int(array[0, 0, 0]), 0)
        self.assertIn(int(array[0, 0, 1]), (127, 128))
        self.assertEqual(int(array[0, 0, 2]), 255)

    def test_bad_shape_is_rejected(self):
        import torch
        with self.assertRaises(backend.TelaError):
            self.nodes._save_image(torch.zeros(4, 4, 5), self.root / "e.png", "测试图")


class TooltipTests(unittest.TestCase):
    """每个输入都要有一句中文悬停注释（鼠标停在参数上 0.5 秒后显示）。"""

    def setUp(self):
        self.nodes = sys.modules["dsai_h3_tela.nodes"]

    @staticmethod
    def _tooltip(info):
        if len(info) > 1 and isinstance(info[1], dict):
            return info[1].get("tooltip")
        return None

    def test_every_input_has_a_short_chinese_tooltip(self):
        for node_name, cls in self.nodes.NODE_CLASS_MAPPINGS.items():
            spec = cls.INPUT_TYPES()
            for section in ("required", "optional"):
                for input_name, info in (spec.get(section) or {}).items():
                    text = self._tooltip(info)
                    self.assertTrue(text, f"{node_name}.{input_name} 缺 tooltip")
                    self.assertRegex(text, r"[\u4e00-\u9fff]", f"{node_name}.{input_name} 不是中文")
                    self.assertLessEqual(len(text), 80, f"{node_name}.{input_name} 的 tooltip 太长")

    def test_node_and_output_tooltips(self):
        for node_name, cls in self.nodes.NODE_CLASS_MAPPINGS.items():
            tips = getattr(cls, "OUTPUT_TOOLTIPS", ())
            self.assertEqual(len(tips), len(cls.RETURN_TYPES), node_name)
            self.assertTrue(all(tips), node_name)
            self.assertTrue(getattr(cls, "DESCRIPTION", ""), node_name)

    def test_widget_order_survives_the_tooltips(self):
        required = list(self.nodes.DsaiH3TelaSampler.INPUT_TYPES()["required"])
        self.assertEqual(required[-1], "种子")
        self.assertEqual(len(required), 32)


class BlankValueTests(unittest.TestCase):
    """批处理工具把没填的参数写成空值时，校验前补回默认值（Value not in list 的兜底）。"""

    def setUp(self):
        self.nodes = sys.modules["dsai_h3_tela.nodes"]
        self.spec = self.nodes.DsaiH3TelaSampler.INPUT_TYPES()

    def _clean(self, inputs):
        return inputs, self.nodes.sanitize_node_inputs(inputs, self.spec)

    def test_blank_combo_falls_back_to_the_default(self):
        for blank in (None, "", "   ", "None", "null", "undefined"):
            inputs, changes = self._clean({"LoRA3模式": blank, "LoRA4模式": blank})
            self.assertEqual(inputs["LoRA3模式"], "分支 branch（推荐）", blank)
            self.assertEqual(inputs["LoRA4模式"], "分支 branch（推荐）", blank)
            self.assertEqual(len(changes), 2)

    def test_blank_combo_without_default_uses_the_first_option(self):
        inputs, _ = self._clean({"LoRA3": ""})
        self.assertEqual(inputs["LoRA3"], self.nodes.LORA_NONE)

    def test_blank_numbers_fall_back_to_the_default(self):
        inputs, _ = self._clean({"步数": "", "CFG": None, "种子": "  ", "分段数量": "None"})
        self.assertEqual(inputs, {"步数": 5, "CFG": 1.0, "种子": -1, "分段数量": 1})

    def test_blank_single_line_text_falls_back_to_the_default(self):
        inputs, _ = self._clean({"模型路径": None, "参考视频1路径": "None"})
        self.assertEqual(inputs, {"模型路径": "", "参考视频1路径": ""})

    def test_multiline_prompt_only_treats_none_as_empty(self):
        inputs, _ = self._clean({"提示词": "none"})       # 用户真写了 none 就不动
        self.assertEqual(inputs["提示词"], "none")
        inputs, _ = self._clean({"提示词": None})
        self.assertEqual(inputs["提示词"], "")

    def test_blank_link_input_is_dropped(self):
        inputs, _ = self._clean({"参考图1": "", "参考视频1": None, "LoRA栈": ""})
        self.assertEqual(inputs, {})

    def test_links_and_valid_values_are_untouched(self):
        original = {"参考图1": ["3", 0], "LoRA1": "不挂 LoRA", "步数": 12, "CFG": 2.5,
                    "模型": "c.safetensors", "提示词": "a cat", "种子": 0}
        inputs, changes = self._clean(dict(original))
        self.assertEqual(inputs, original)
        self.assertEqual(changes, [])

    def test_non_blank_invalid_values_are_left_for_comfyui(self):
        original = {"LoRA3模式": "融合 fold", "步数": "abc"}
        inputs, changes = self._clean(dict(original))
        self.assertEqual(inputs, original)
        self.assertEqual(changes, [])

    def test_missing_keys_are_not_added(self):
        inputs, changes = self._clean({})
        self.assertEqual(inputs, {})
        self.assertEqual(changes, [])

    def test_boolean_strings_and_blanks(self):
        for text, expected in (("true", True), ("1", True), ("on", True),
                               ("false", False), ("0", False), ("off", False), ("", False)):
            inputs, _ = self._clean({"重制引导": text})
            self.assertIs(inputs["重制引导"], expected, text)
        inputs, _ = self._clean({"重制引导": None})
        self.assertIs(inputs["重制引导"], False)
        inputs, changes = self._clean({"重制引导": True})
        self.assertIs(inputs["重制引导"], True)
        self.assertEqual(changes, [])

    def test_prompt_hook_only_touches_this_plugin(self):
        prompt = {
            "6": {"class_type": "DsaiH3TelaSampler",
                  "inputs": {"LoRA3模式": "", "LoRA4模式": "", "步数": 5}},
            "7": {"class_type": "SomeOtherNode", "inputs": {"LoRA3模式": ""}},
        }
        data = {"prompt": prompt, "client_id": "x"}
        result = self.nodes.sanitize_prompt(data)
        self.assertIs(result, data)
        self.assertEqual(prompt["6"]["inputs"]["LoRA3模式"], "分支 branch（推荐）")
        self.assertEqual(prompt["6"]["inputs"]["LoRA4模式"], "分支 branch（推荐）")
        self.assertEqual(prompt["6"]["inputs"]["步数"], 5)
        self.assertEqual(prompt["7"]["inputs"]["LoRA3模式"], "")

    def test_prompt_hook_survives_garbage(self):
        for data in (None, {}, {"prompt": None}, {"prompt": {"6": None}},
                     {"prompt": {"6": {"inputs": None}}}, {"prompt": {"6": {"class_type": 7}}}):
            self.assertIs(self.nodes.sanitize_prompt(data), data)

    def test_hook_is_registered_once(self):
        import types

        handlers = []
        fake = types.SimpleNamespace(instance=types.SimpleNamespace(
            on_prompt_handlers=handlers, add_on_prompt_handler=handlers.append))
        old = sys.modules.get("server")
        sys.modules["server"] = types.SimpleNamespace(PromptServer=fake)
        try:
            self.nodes._register_prompt_sanitizer()
            self.nodes._register_prompt_sanitizer()
        finally:
            if old is None:
                del sys.modules["server"]
            else:
                sys.modules["server"] = old
        self.assertEqual(len(handlers), 1)
        self.assertIs(handlers[0], self.nodes.sanitize_prompt)


class RemakeBackendTests(unittest.TestCase):
    """重制引导的纯函数部分：引擎能力探测、参数拼装、组合校验。"""

    def setUp(self):
        self.old_help = backend.cli_help
        self.old_log = backend.log
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref --remake --guide"
        backend.log = lambda *a, **k: None

    def tearDown(self):
        backend.cli_help = self.old_help
        backend.log = self.old_log

    def _args(self, **kw):
        base = dict(executable=Path("tela.exe"), prompt="p", mode="Ref2VA", width=832, height=480,
                    frames=22, steps=5, seed=1, sampler="lcm", cfg=1.0, audio="generate",
                    vram_budget="12gb", checkpoint=Path("viggle_remake_swap.safetensors"),
                    text_encoder=Path("t"), video_vae=Path("v"), audio_vae=Path("a"),
                    output=Path("o.mp4"))
        base.update(kw)
        return backend.build_command(**base)

    def test_engine_support_probe(self):
        self.assertTrue(backend.supports_remake(Path("tela.exe")))
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref"
        self.assertFalse(backend.supports_remake(Path("tela.exe")))

    def test_flag_and_refs(self):
        args = self._args(remake=True, pictures=[Path("p.png")], guides=[Path("g.mp4")])
        self.assertEqual(args[args.index("--remake") + 1], "on")
        self.assertNotIn("--guide", args)
        refs = [a for i, a in enumerate(args) if i and args[i - 1] == "--ref"]
        self.assertEqual(refs, ["p.png", "g.mp4"])

    def test_old_guide_flag_still_used_without_remake(self):
        args = self._args(guides=[Path("g.mp4")])
        self.assertNotIn("--remake", args)
        self.assertEqual(args[args.index("--guide") + 1], "g.mp4")

    def test_validate_combinations(self):
        ckpt = Path("viggle_remake_swap_pruned_int8_convrot.safetensors")
        backend.validate_remake(ckpt, pictures=[Path("p.png")], guides=[Path("g.mp4")], frames=22)
        for bad in (
            dict(checkpoint=Path("minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
                 pictures=[Path("p.png")], guides=[Path("g.mp4")], frames=22),
            dict(checkpoint=ckpt, pictures=[Path("p.png")], guides=[], frames=22),
            dict(checkpoint=ckpt, pictures=[Path("p.png")],
                 guides=[Path("a.mp4"), Path("b.mp4")], frames=22),
            dict(checkpoint=ckpt, pictures=[], guides=[Path("g.mp4")], frames=22),
            dict(checkpoint=ckpt, pictures=[Path("p.png")], guides=[Path("g.mp4")], frames=4),
        ):
            with self.assertRaises(backend.TelaError, msg=str(bad)):
                backend.validate_remake(**bad)


class PinsTests(unittest.TestCase):
    """钉帧（--pins）/ 关键帧截止（--keyframe-until）的纯函数部分。"""

    def setUp(self):
        self.old_help = backend.cli_help
        self.old_log = backend.log
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref --pins --keyframe-until"
        backend.log = lambda *a, **k: None

    def tearDown(self):
        backend.cli_help = self.old_help
        backend.log = self.old_log

    def test_parse_and_format(self):
        pins = backend.parse_pins("f0,none,f12", 3)
        self.assertEqual(pins, [0, None, 12])
        self.assertEqual(backend.format_pins(pins), "f0,none,f12")

    def test_plain_numbers_and_spacing(self):
        self.assertEqual(backend.parse_pins("0, none , 12", 3), [0, None, 12])
        self.assertEqual(backend.parse_pins("f0，none", 2), [0, None])

    def test_blank_and_all_none_are_omitted(self):
        self.assertIsNone(backend.parse_pins("", 2))
        self.assertIsNone(backend.parse_pins("none,none", 2))

    def test_count_must_match_pictures(self):
        with self.assertRaises(backend.TelaError):
            backend.parse_pins("f0,f12", 3)

    def test_bad_token_negative_and_duplicates(self):
        for bad in ("x0", "f-1", "f3,f3"):
            with self.assertRaises(backend.TelaError, msg=bad):
                backend.parse_pins(bad, 2 if bad == "f3,f3" else 1)

    def test_first_frame_collision(self):
        with self.assertRaises(backend.TelaError):
            backend.parse_pins("f0", 1, first_frame=Path("first.png"))
        self.assertEqual(backend.parse_pins("f5", 1, first_frame=Path("first.png")), [5])

    def test_keyframe_until_range(self):
        self.assertEqual(backend.validate_keyframe_until(0.5), 0.5)
        self.assertEqual(backend.validate_keyframe_until(0), 0.0)
        for bad in (1.5, -0.1, "abc"):
            with self.assertRaises(backend.TelaError, msg=str(bad)):
                backend.validate_keyframe_until(bad)

    def test_engine_support_probe(self):
        self.assertTrue(backend.supports_pins(Path("tela.exe")))
        self.assertTrue(backend.supports_keyframe_until(Path("tela.exe")))
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref"
        self.assertFalse(backend.supports_pins(Path("tela.exe")))
        self.assertFalse(backend.supports_keyframe_until(Path("tela.exe")))

    def _args(self, **kw):
        base = dict(executable=Path("tela.exe"), prompt="p", mode="Ref2VA", width=832, height=480,
                    frames=22, steps=5, seed=1, sampler="lcm", cfg=1.0, audio="generate",
                    vram_budget="12gb", checkpoint=Path("c"), text_encoder=Path("t"),
                    video_vae=Path("v"), audio_vae=Path("a"), output=Path("o.mp4"))
        base.update(kw)
        return backend.build_command(**base)

    def test_command_flags(self):
        args = self._args(pins="f0,none", keyframe_until=0.5)
        self.assertEqual(args[args.index("--pins") + 1], "f0,none")
        self.assertEqual(args[args.index("--keyframe-until") + 1], "0.5")
        plain = self._args()
        self.assertNotIn("--pins", plain)
        self.assertNotIn("--keyframe-until", plain)


class ControlNetTests(unittest.TestCase):
    """ControlNet（--controlnet + --control）的纯函数部分。"""

    def setUp(self):
        self.old_help = backend.cli_help
        self.old_log = backend.log
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref --controlnet --control"
        backend.log = lambda *a, **k: None

    def tearDown(self):
        backend.cli_help = self.old_help
        backend.log = self.old_log

    def test_engine_support_probe(self):
        self.assertTrue(backend.supports_controlnet(Path("tela.exe")))
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref --controlnet"
        self.assertFalse(backend.supports_controlnet(Path("tela.exe")), "只有 --controlnet 没有 --control 也不行")

    def test_format_strength_only_and_full_range(self):
        self.assertEqual(backend.format_controlnet(Path("cn.safetensors"), 0.8), "cn.safetensors:0.8")
        self.assertEqual(backend.format_controlnet(Path("cn.safetensors"), 1.0, 0.0, 1.0), "cn.safetensors:1")

    def test_format_with_range(self):
        self.assertEqual(backend.format_controlnet(Path("cn.safetensors"), 0.6, 0.2, 0.8),
                         "cn.safetensors:0.6:0.2:0.8")

    def test_invalid_strength_and_range(self):
        for bad in ({"strength": -0.1}, {"strength": float("nan")}, {"strength": float("inf")},
                    {"start": 0.8, "end": 0.2}, {"start": -0.1}, {"end": 1.2}):
            with self.assertRaises(backend.TelaError, msg=str(bad)):
                backend.format_controlnet(Path("cn.safetensors"), **bad)

    def test_checkpoint_quant_rule(self):
        backend.validate_controlnet_checkpoint(Path("minimax_h3_ref2va_pruned_int8_convrot.safetensors"))
        for bad in ("minimax-h3-ref2va-int4.safetensors", "model_nvfp4.safetensors", "s3_w4a8.safetensors"):
            with self.assertRaises(backend.TelaError, msg=bad):
                backend.validate_controlnet_checkpoint(Path(bad))

    def _args(self, **kw):
        base = dict(executable=Path("tela.exe"), prompt="p", mode="T2VA", width=832, height=480,
                    frames=22, steps=5, seed=1, sampler="lcm", cfg=1.0, audio="generate",
                    vram_budget="12gb", checkpoint=Path("c"), text_encoder=Path("t"),
                    video_vae=Path("v"), audio_vae=Path("a"), output=Path("o.mp4"))
        base.update(kw)
        return backend.build_command(**base)

    def test_command_flags(self):
        args = self._args(controlnet="cn.safetensors:1", control="g.mp4")
        self.assertEqual(args[args.index("--controlnet") + 1], "cn.safetensors:1")
        self.assertEqual(args[args.index("--control") + 1], "g.mp4")
        plain = self._args()
        self.assertNotIn("--controlnet", plain)
        self.assertNotIn("--control", plain)


class RefModifierTests(unittest.TestCase):
    """参考修饰符（--ref 的 :size/:match/:max/:w…/:prompt）和参考模块（--refmod）的纯函数部分。"""

    def setUp(self):
        self.old_help = backend.cli_help
        self.old_log = backend.log
        backend.cli_help = lambda exe, timeout=15: (
            "render --checkpoint --ref <path>[:<size>|:match|:max][:w<range>][:prompt] --refmod <name>")
        backend.log = lambda *a, **k: None

    def tearDown(self):
        backend.cli_help = self.old_help
        backend.log = self.old_log

    def test_engine_support_probe(self):
        self.assertTrue(backend.supports_ref_modifiers(Path("tela.exe")))
        self.assertTrue(backend.supports_refmod(Path("tela.exe")))
        backend.cli_help = lambda exe, timeout=15: "render --checkpoint --ref"
        self.assertFalse(backend.supports_ref_modifiers(Path("tela.exe")))
        self.assertFalse(backend.supports_refmod(Path("tela.exe")))

    def test_normalize_basics_and_order(self):
        self.assertEqual(backend.normalize_ref_modifiers(""), "")
        self.assertEqual(backend.normalize_ref_modifiers("match"), "match")
        self.assertEqual(backend.normalize_ref_modifiers("max:w0-1"), "max:w0-1")
        self.assertEqual(backend.normalize_ref_modifiers("prompt"), "prompt")
        self.assertEqual(backend.normalize_ref_modifiers(" 768 : w0,2 : prompt "), "768:w0,2:prompt")
        self.assertEqual(backend.normalize_ref_modifiers("prompt:match"), "match:prompt", "按引擎语法重排")
        self.assertEqual(backend.normalize_ref_modifiers("match：w0"), "match:w0", "中文冒号也认")

    def test_normalize_rejects_bad_input(self):
        for bad in ("match:max", "768:1024", "w0:w1", "prompt:prompt", "foo bar", "a\\b"):
            with self.assertRaises(backend.TelaError, msg=bad):
                backend.normalize_ref_modifiers(bad)
        with self.assertRaises(backend.TelaError):
            backend.normalize_ref_modifiers("match", kind="video")
        with self.assertRaises(backend.TelaError):
            backend.normalize_ref_modifiers("max", kind="video")
        self.assertEqual(backend.normalize_ref_modifiers("768", kind="video"), "768")

    def test_strip_modifiers(self):
        self.assertEqual(backend.strip_ref_modifiers("a.png:match:w0"), "a.png")
        self.assertEqual(backend.strip_ref_modifiers("E:\\x\\a.mp4:prompt"), "E:\\x\\a.mp4")
        self.assertEqual(backend.strip_ref_modifiers("a.wav"), "a.wav")
        self.assertEqual(backend.strip_ref_modifiers("noext"), "noext")

    def test_split_refs_ignores_modifiers(self):
        pictures, guides, audios = backend.split_refs(
            ["p.png:match", "E:\\v\\a.mp4:w0-1:prompt", "b.wav"])
        self.assertEqual(pictures, ["p.png"])
        self.assertEqual(guides, ["E:\\v\\a.mp4"])
        self.assertEqual(audios, ["b.wav"])

    def test_parse_refmods(self):
        self.assertEqual(backend.parse_refmods(""), [])
        self.assertEqual(backend.parse_refmods("myref"), ["myref"])
        self.assertEqual(backend.parse_refmods("myref:0.8"), ["myref:0.8"])
        self.assertEqual(backend.parse_refmods("myref:0.8:2\n# 注释\n\nother"),
                         ["myref:0.8:2", "other"])
        with self.assertRaises(backend.TelaError):
            backend.parse_refmods("E:\\nope\\x.safetensors")

    def test_remake_accepts_refmod_as_reference(self):
        ckpt = Path("viggle_remake_swap_pruned_int8_convrot.safetensors")
        backend.validate_remake(ckpt, pictures=[], guides=[Path("g.mp4")], frames=22,
                                refmods=["myref"])
        with self.assertRaises(backend.TelaError):
            backend.validate_remake(ckpt, pictures=[], guides=[Path("g.mp4")], frames=22)

    def _args(self, **kw):
        base = dict(executable=Path("tela.exe"), prompt="p", mode="Ref2VA", width=832, height=480,
                    frames=22, steps=5, seed=1, sampler="lcm", cfg=1.0, audio="generate",
                    vram_budget="12gb", checkpoint=Path("c"), text_encoder=Path("t"),
                    video_vae=Path("v"), audio_vae=Path("a"), output=Path("o.mp4"))
        base.update(kw)
        return backend.build_command(**base)

    def test_command_flags(self):
        args = self._args(pictures=[Path("p.png")], guides=[Path("g.mp4")], ref_audios=[Path("a.wav")],
                          picture_mods="match", guide_mods="w0", refmods=["myref:0.5"])
        refs = [a for i, a in enumerate(args) if i and args[i - 1] == "--ref"]
        self.assertEqual(refs, ["p.png:match", "g.mp4:w0", "a.wav"])
        self.assertEqual(args[args.index("--refmod") + 1], "myref:0.5")
        plain = self._args(pictures=[Path("p.png")])
        self.assertEqual([a for i, a in enumerate(plain) if i and plain[i - 1] == "--ref"], ["p.png"])
        self.assertNotIn("--refmod", plain)


class VramChoiceTests(unittest.TestCase):
    def test_six_gb_choice_is_offered(self):
        nodes = sys.modules["dsai_h3_tela.nodes"]
        self.assertEqual(nodes.VRAM_BUDGETS["6GB"], "6gb")
        options = nodes.DsaiH3TelaSampler.INPUT_TYPES()["required"]["显存预算"][0]
        self.assertIn("6GB", options)
        self.assertEqual(options[options.index("6GB") + 1], "8GB", "6GB 排在 8GB 前面")
        self.assertEqual(options[0], "自动（按空闲显存算）", "自动仍在第一项，老工作流不受影响")


class AccelTests(unittest.TestCase):
    """加速模式 → tela 参数（静态图 / 稀疏注意力）。"""

    HELP = "render --checkpoint --ref --cuda-graph"

    def test_default_is_cuda_graph(self):
        self.assertEqual(backend.accel_flags("graph", self.HELP), ["--cuda-graph", "auto"])

    def test_aggressive_adds_spark(self):
        self.assertEqual(backend.accel_flags("graph+spark", self.HELP),
                         ["--cuda-graph", "auto", "--spark", "on"])

    def test_off_adds_nothing(self):
        self.assertEqual(backend.accel_flags("off", self.HELP), [])

    def test_old_engine_gets_no_flags(self):
        self.assertEqual(backend.accel_flags("graph+spark", "render --checkpoint"), [])


class WindowSegmentTests(unittest.TestCase):
    """分段数量 → 每段帧数/重叠帧数（按总帧数自动算）。"""

    def test_five_segments_ten_seconds(self):
        window, overlap = backend.window_from_segments(328, 5)
        self.assertEqual(window, 73)
        self.assertLess(overlap, window)
        self.assertGreaterEqual(overlap, 8)
        self.assertEqual(backend.segment_count(328, window, overlap), 5)

    def test_three_segments(self):
        window, overlap = backend.window_from_segments(240, 3)
        self.assertEqual(window % 17, 5)
        self.assertLess(overlap, window)
        self.assertEqual(backend.segment_count(240, window, overlap), 3)

    def test_segments_below_two_means_auto(self):
        self.assertEqual(backend.window_from_segments(328, 1), (0, 0))
        self.assertEqual(backend.window_from_segments(328, 0), (0, 0))

    def test_window_never_exceeds_total(self):
        window, overlap = backend.window_from_segments(22, 8)
        self.assertLessEqual(window, 22)
        self.assertLess(overlap, window)

    def test_plan_passes_blend_and_rope(self):
        window, overlap, blend, rope = backend.window_plan(328, 5, 0, "热身 warmup", "全局坐标 global")
        self.assertEqual(window, 73)
        self.assertGreater(overlap, 0)
        self.assertEqual(blend, "热身 warmup")
        self.assertEqual(rope, "全局坐标 global")

    def test_manual_overlap_wins_but_is_clamped(self):
        window, overlap, _, _ = backend.window_plan(328, 5, 30, "自动", "本窗坐标 local")
        self.assertEqual(overlap, 30)
        window2, overlap2, _, _ = backend.window_plan(328, 5, 999, "自动", "本窗坐标 local")
        self.assertLess(overlap2, window2)

    def test_auto_mode_has_no_window_args(self):
        self.assertEqual(backend.window_plan(328, 0, 0), (0, 0, "auto", "local"))


class MemoryPlanTests(unittest.TestCase):

    """自动显存预算：峰值按总显存的 85%，扣掉 512 MB CUDA 开销，且不吃掉最后 1 GB。"""

    def _plan(self, free_mb, choice="auto", total_mb=16384):
        old_gpu, old_sys = backend.gpu_memory_mb, backend.system_memory_mb
        backend.gpu_memory_mb = lambda: (total_mb, free_mb)
        backend.system_memory_mb = lambda: (48256, 33000)
        try:
            return backend.plan_memory(choice, 0)
        finally:
            backend.gpu_memory_mb, backend.system_memory_mb = old_gpu, old_sys

    def test_sixteen_gb_card_gets_13_to_14_gb(self):
        # 16 GB 卡、空闲 15.5 GB：85% = 13926，减 512 = 13414 → 13312mb（约 13.0 GiB）
        plan = self._plan(15500)
        self.assertEqual(plan["vram"], "13312mb")
        mb = int(plan["vram"][:-2])
        self.assertGreaterEqual(mb, 13 * 1024)
        self.assertLessEqual(mb + backend.ENGINE_OVERHEAD_MB, int(16384 * 0.85))

    def test_eight_gb_card_peaks_under_seven_gb(self):
        # 8 GB 卡、空闲 7.5 GB：85% = 6963，减 512 = 6451 → 6400mb；加 512 开销 = 6912 MB < 7 GB
        plan = self._plan(7500, total_mb=8192)
        self.assertEqual(plan["vram"], "6400mb")
        peak = int(plan["vram"][:-2]) + backend.ENGINE_OVERHEAD_MB
        self.assertLessEqual(peak, 7 * 1024, "8 GB 卡的峰值必须 ≤ 7 GB")

    def test_twelve_gb_card_stays_under_85_percent(self):
        plan = self._plan(11500, total_mb=12288)
        peak = int(plan["vram"][:-2]) + backend.ENGINE_OVERHEAD_MB
        self.assertLessEqual(peak, int(12288 * 0.85))

    def test_auto_never_eats_the_last_gigabyte(self):
        # 空闲 13.4 GB：85% 是 13.9，但只许用到 13.4-1=12.4 → 12544mb
        plan = self._plan(13721)
        self.assertEqual(plan["vram"], "12544mb")
        self.assertLessEqual(int(plan["vram"][:-2]), 13721 - 1024)

    def test_tiny_free_vram_falls_back_to_six_gb(self):
        plan = self._plan(4096)           # 空闲−1GB 只有 3 GB，不够 6 GB
        self.assertEqual(plan["vram"], "6gb")

    def test_manual_choice_passes_through(self):
        self.assertEqual(self._plan(13721, "16gb")["vram"], "16gb")
        self.assertEqual(self._plan(13721, "6gb")["vram"], "6gb")


if __name__ == "__main__":
    unittest.main(verbosity=2)
