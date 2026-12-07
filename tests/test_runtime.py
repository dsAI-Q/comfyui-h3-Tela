"""不依赖 ComfyUI 也能跑的单元测试：尺寸/帧数对齐、引擎解析、自动安装流程。"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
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
        self.old_identity = runtime.read_identity
        runtime.read_identity = lambda path, timeout=15: ("9.9.9", 2)
        self.old_url = runtime.latest_url
        runtime.latest_url = lambda name: self.archive.as_uri()

    def tearDown(self):
        runtime.RUNTIME_DIR = self.old_runtime_dir
        runtime.ACTIVE_FILE = self.old_active
        runtime.read_identity = self.old_identity
        runtime.latest_url = self.old_url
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
            output = Path(args[args.index("-o") + 1])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"stub-mp4")

        def fake_temp_root():
            path = self.root / "temp"
            path.mkdir(parents=True, exist_ok=True)
            return path

        patch(self.nodes, "_temp_root", fake_temp_root)
        def fake_output_root():
            path = self.root / "output"
            path.mkdir(parents=True, exist_ok=True)
            return path

        patch(self.nodes, "_output_root", fake_output_root)
        patch(self.nodes, "ensure_runtime", lambda force_update=False: Path("tela.exe"))
        patch(self.nodes, "read_identity", lambda exe, timeout=15: ("9.9.9", 4))
        patch(self.nodes, "log", lambda *a, **k: None)
        patch(self.nodes, "_comfy_progress", lambda: None)
        patch(backend, "resolve_weight", lambda folder, chosen, override: Path(str(chosen)))
        patch(backend, "free_comfy_memory", lambda: None)
        patch(backend, "plan_memory", lambda vram, ram: {"vram": "12gb", "env": {}})
        patch(backend, "describe_plan", lambda plan: "stub")
        patch(backend, "cli_help", lambda exe, timeout=15: "render --checkpoint --guide")
        patch(backend, "log", lambda *a, **k: None)
        patch(backend, "run_tela", fake_run)
        patch(backend, "read_mp4", lambda path: (
            __import__("numpy").zeros((2, 4, 4, 3), dtype="float32"),
            {"waveform": __import__("numpy").zeros((1, 2, 128), dtype="float32"),
             "sample_rate": 44100}))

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

    def test_mp4_is_saved_into_output_dir(self):
        images, audio, mp4 = self._run()
        path = Path(mp4)
        self.assertTrue(path.is_file(), "成片必须真的落盘")
        self.assertEqual(path.parent, self.root / "output")
        self.assertTrue(path.name.startswith("h3_tela_"))
        self.assertEqual(tuple(images.shape), (2, 4, 4, 3))
        self.assertEqual(audio["sample_rate"], 44100)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
