"""comfyui-h3-Tela: MiniMax-H3 video generation inside ComfyUI, powered by tela."""

from . import nodes as _nodes
from .runtime import ensure_runtime_async, find_executable, log, runtime_info

# ComfyUI 加载器要的两个表：显式再导出一遍，入口一眼能看明白
NODE_CLASS_MAPPINGS = _nodes.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = _nodes.NODE_DISPLAY_NAME_MAPPINGS

# 与 pyproject.toml 的 version 保持一致（tests 里有断言；改版本号时两处一起改）
__version__ = "0.4.0"

# 前端小脚本：参考图1 连上后自动长出图2…
WEB_DIRECTORY = "./js"

try:
    # 只在真正的 ComfyUI 里自动装（单元测试/单独导入时不动网络）
    import importlib.util

    if importlib.util.find_spec("folder_paths") is not None and find_executable() is None:
        log("没有找到 tela 引擎，正在后台自动安装（官方最新版，约 600 MB）…")
        ensure_runtime_async()
except Exception as error:                      # 不能让插件导入失败
    log(f"启动检查 tela 引擎时出错：{error}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY", "__version__"]
