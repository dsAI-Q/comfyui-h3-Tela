"""Install/update the tela engine used by dsai-h3-Tela.

ComfyUI Manager runs this after cloning the plugin. It is also safe to run by hand:

    python install.py            # 装/修复引擎
    python install.py --update   # 强制下最新版
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Manager 有时从别的目录调用，保证能找到同目录的 runtime.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime import ensure_runtime, find_executable, log, runtime_info


def main(update: bool = False) -> int:
    try:
        executable = find_executable()
        if executable is not None and not update:
            info = runtime_info()
            log(f"已有 tela 引擎：{info['message']}　{info['exe']}")
            return 0
        ensure_runtime(force_update=update)
        info = runtime_info()
        log(f"完成：{info['message']}　{info['exe']}")
        return 0
    except Exception as error:
        log(f"安装失败：{error}")
        log("可以把官方 tela-windows-x86_64.zip 放到插件目录后重启 ComfyUI，"
            "插件会自己解压；或设置 TELA_EXECUTABLE 指向已有的 tela.exe。")
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="强制安装最新正式版")
    sys.exit(main(parser.parse_args().update))
