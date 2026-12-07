"""不依赖 ComfyUI 也能跑的单元测试：尺寸/帧数对齐、引擎解析、自动安装流程。"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
import shutil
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
