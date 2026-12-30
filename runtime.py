"""Tela engine runtime: locate it, and if it is missing, install it automatically.

Order of resolution (same as the rest of the DSAI tools):
  1. TELA_EXECUTABLE environment variable
  2. .runtime/active.json written by a previous automatic install
  3. any complete .runtime/tela-*/bin/tela(.exe)
  4. tela(.exe) on PATH
  5. install the newest official release into .runtime/ and use it

Nothing here needs ComfyUI: install.py and the startup hook can use it alone.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = PLUGIN_DIR / ".runtime"
ACTIVE_FILE = RUNTIME_DIR / "active.json"
LOG_PREFIX = "[comfyui-h3-Tela]"

DOWNLOAD_CHUNK = 4 * 1024 * 1024
PROGRESS_STEP = 16 * 1024 * 1024
PARALLEL_CONNECTIONS = 4
VERSION_RE = re.compile(r"sfumato tela (\S+) \(abi v(\d+)\)")


def _console_write(text: str, error: bool = False) -> None:
    """终端是 GBK、但 Python 被启动器设成 UTF-8 时，直接 print 中文会变乱码。
    这种情况下按控制台代码页写字节，显示就正常了。"""
    stream = sys.stderr if error else sys.stdout
    try:
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if sys.platform == "win32" and encoding in ("utf8", "utf_8"):
            import ctypes
            if ctypes.windll.kernel32.GetConsoleOutputCP() == 936:
                stream.flush()
                stream.buffer.write((text + "\n").encode("cp936", "replace"))
                stream.buffer.flush()
                return
    except Exception:
        pass
    print(text, file=stream, flush=True)


def log(message: str) -> None:
    _console_write(f"{LOG_PREFIX} {message}")


def _warn(message: str) -> None:
    _console_write(f"{LOG_PREFIX} {message}", error=True)


def exe_name() -> str:
    return "tela.exe" if sys.platform == "win32" else "tela"


def archive_name() -> str | None:
    if sys.platform == "win32" and platform.machine().lower() in {"amd64", "x86_64"}:
        return "tela-windows-x86_64.zip"
    if sys.platform.startswith("linux") and platform.machine().lower() in {"amd64", "x86_64"}:
        return "tela-linux-x86_64.tar.gz"
    return None


def latest_url(name: str) -> str:
    return f"https://github.com/sfumato-ai/tela/releases/latest/download/{name}"


def _no_window() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def read_identity(executable: Path, timeout: int = 15) -> tuple[str, int] | None:
    """Run `tela --version` and return (version, abi), or None."""
    try:
        result = subprocess.run(
            [str(executable), "--version"],
            capture_output=True, encoding="utf-8", errors="replace",
            timeout=timeout, creationflags=_no_window(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = VERSION_RE.search(result.stdout or "")
    if result.returncode != 0 or not match:
        return None
    return match.group(1), int(match.group(2))


def cli_help(executable: Path, timeout: int = 15) -> str:
    try:
        result = subprocess.run(
            [str(executable), "render", "--help"],
            capture_output=True, encoding="utf-8", errors="replace",
            timeout=timeout, creationflags=_no_window(),
        )
        return (result.stdout or "") + (result.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _active_entry() -> Path | None:
    try:
        data = json.loads(ACTIVE_FILE.read_text(encoding="utf-8"))
        exe = Path(data["exe"])
        # 插件目录被整体拷贝/改名后，active.json 里的绝对路径可能指向别处，不能沿用
        try:
            exe.resolve().relative_to(RUNTIME_DIR.resolve())
        except ValueError:
            return None
        if exe.is_file() and read_identity(exe) is not None:
            return exe
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _scan_runtime_dirs() -> Path | None:
    if not RUNTIME_DIR.is_dir():
        return None
    candidates = sorted(
        (p for p in RUNTIME_DIR.glob("tela-*/bin/" + exe_name()) if p.is_file()),
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    for exe in candidates:
        if read_identity(exe) is not None:
            return exe
    return None


def _on_path() -> Path | None:
    found = shutil.which(exe_name())
    return Path(found).resolve() if found else None


def find_executable() -> Path | None:
    configured = os.environ.get("TELA_EXECUTABLE")
    if configured:
        exe = Path(configured).expanduser()
        if exe.is_file() and read_identity(exe) is not None:
            return exe
        _warn(f"TELA_EXECUTABLE 指向的文件不可用：{exe}")
    return _active_entry() or _scan_runtime_dirs() or _on_path()


def runtime_info() -> dict:
    exe = find_executable()
    if exe is None:
        return {"ok": False, "exe": "", "version": "", "abi": 0,
                "message": "未安装（首次运行会自动下载）"}
    identity = read_identity(exe)
    version, abi = identity if identity else ("", 0)
    return {"ok": identity is not None, "exe": str(exe), "version": version, "abi": abi,
            "message": f"sfumato tela {version} (abi v{abi})"}


# ---------------------------------------------------------------- download

def _windows_proxy() -> str | None:
    """Windows 的「系统代理」不在 Python 默认路径里，Clash 之类默认就是它。"""
    if sys.platform != "win32":
        return None
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                             r"Software\Microsoft\Windows\CurrentVersion\Internet Settings")
        enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
        server, _ = winreg.QueryValueEx(key, "ProxyServer")
        if enabled and server:
            server = server.split(";")[0]
            if "=" in server:                     # http=127.0.0.1:7890;https=...
                server = server.split("=", 1)[1]
            if not server.lower().startswith("http"):
                server = "http://" + server
            return server
    except OSError:
        pass
    return None


def _opener(no_redirect: bool = False):
    proxy = _windows_proxy()
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    # 没读到 Windows 系统代理时不注册 ProxyHandler：urllib 默认那个会读 HTTP_PROXY / HTTPS_PROXY
    # 环境变量，显式传 {} 反而把它们屏蔽掉（只设环境变量代理的机器会连不上）。
    if no_redirect:
        handlers.append(_NoRedirect())
    return urllib.request.build_opener(*handlers)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """只要 302 的 Location（用来读 /releases/latest 跳到了哪个版本），不跟过去下页面。"""

    def redirect_request(self, *args, **kwargs):
        return None


def latest_version(timeout: int = 20) -> str | None:
    """问 GitHub「最新正式版是哪个」，只发一个 HEAD，不下载任何东西。失败返回 None。"""
    request = urllib.request.Request(
        "https://github.com/sfumato-ai/tela/releases/latest",
        method="HEAD", headers={"User-Agent": "dsai-h3-Tela"})
    location = ""
    try:
        with _opener(no_redirect=True).open(request, timeout=timeout) as response:
            location = response.headers.get("Location") or response.geturl() or ""
    except urllib.error.HTTPError as error:
        location = (error.headers or {}).get("Location") or ""
    except (urllib.error.URLError, OSError):
        return None
    match = re.search(r"/tag/v?([0-9][0-9A-Za-z._-]*)", location)
    return match.group(1) if match else None


def _open(url: str, offset: int = 0):
    request = urllib.request.Request(url, headers={"User-Agent": "dsai-h3-Tela"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    return _opener().open(request, timeout=60)


def _probe_total(url: str, timeout: int = 30) -> tuple[int, bool]:
    """问一下文件多大、服务器认不认 Range（不支持就只能单连接续传）。"""
    request = urllib.request.Request(url, headers={"User-Agent": "dsai-h3-Tela",
                                                   "Range": "bytes=0-0"})
    try:
        with _opener().open(request, timeout=timeout) as response:
            content_range = response.headers.get("Content-Range") or ""
            length = response.headers.get("Content-Length") or "0"
    except (urllib.error.URLError, OSError):
        return 0, False
    match = re.search(r"/(\d+)$", content_range.strip())
    if match:
        return int(match.group(1)), True
    try:
        return int(length), False
    except ValueError:
        return 0, False


def _download_piece(url: str, start: int, end: int, part: Path, on_bytes) -> None:
    """下载 [start, end] 这一段到 part 文件（end 含）。"""
    request = urllib.request.Request(url, headers={"User-Agent": "dsai-h3-Tela",
                                                   "Range": f"bytes={start}-{end}"})
    with _opener().open(request, timeout=60) as response:
        if response.status != 206:
            raise RuntimeError("服务器不支持分段下载")
        got = 0
        with part.open("wb") as handle:
            while True:
                chunk = response.read(DOWNLOAD_CHUNK)
                if not chunk:
                    break
                handle.write(chunk)
                got += len(chunk)
                on_bytes(len(chunk))
        want = end - start + 1
        if got != want:
            raise RuntimeError(f"分段没下全：{got} / {want} 字节")


def _piece_ranges(total: int, have: int, workers: int) -> list[tuple[int, int]]:
    """把 [have, total) 切成 workers 段，返回 [(start, end), ...]（首尾相接、不重叠）。"""
    have = max(0, min(have, total))
    workers = max(1, int(workers))
    if total <= have:
        return []
    span = (total - have) // workers
    if span <= 0:
        return [(have, total - 1)]
    ranges = []
    for index in range(workers):
        start = have + index * span
        end = total - 1 if index == workers - 1 else start + span - 1
        ranges.append((start, end))
    return ranges


def _download_parallel(url: str, target: Path, total: int, progress=None) -> None:
    """把「还没下的部分」切成几段并发下载，再按顺序拼到已有数据后面。

    GitHub 直连被限速时，单连接常常只有 0.3 MB/s；多开几条能明显快一些。
    已经下好的前缀（target 现有字节）保留，只并发下剩下的部分。
    """
    have = target.stat().st_size if target.is_file() else 0
    if have >= total:
        return
    workers = max(1, min(PARALLEL_CONNECTIONS, (total - have) // (8 * 1024 * 1024) + 1))
    ranges = _piece_ranges(total, have, workers)
    span = (total - have) // max(1, workers)
    parts = [target.with_name(target.name + f".part{index}") for index in range(len(ranges))]
    for part in parts:
        part.unlink(missing_ok=True)

    done = [0]

    def report(extra: int) -> None:
        done[0] += extra
        if progress:
            progress(min(total, have + done[0]), total)

    log(f"分段下载：{have // (1024 * 1024)} MB 已存在，剩下的 {len(ranges)} 段并发下"
        f"（每段约 {span // (1024 * 1024)} MB）")
    started = time.time()
    next_report = [0]

    def worker(start: int, end: int, part: Path) -> None:
        _download_piece(url, start, end, part, report)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futures = [pool.submit(worker, start, end, part)
                   for (start, end), part in zip(ranges, parts)]
        while any(not f.done() for f in futures):
            time.sleep(1.0)
            if done[0] >= next_report[0] + PROGRESS_STEP:
                next_report[0] = done[0]
                elapsed = max(0.5, time.time() - started)
                speed = done[0] / elapsed / (1024 * 1024)
                remain = (total - have - done[0]) / max(speed * 1024 * 1024, 1)
                log(f"下载中 {(have + done[0]) // (1024 * 1024)} / {total // (1024 * 1024)} MB"
                    f"（{(have + done[0]) * 100 // total}%，{speed:.1f} MB/s，"
                    f"约剩 {int(remain // 60)} 分 {int(remain % 60)} 秒）")
        for future in futures:
            future.result()                      # 有异常在这里抛出（会自动续传重试）

    with target.open("ab") as sink:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, sink, DOWNLOAD_CHUNK)
            part.unlink(missing_ok=True)
    if progress:
        progress(total, total)


def download(url: str, target: Path, progress=None, attempts: int = 3) -> None:
    """下载；能分段就并发分段（快），断了自己续传重试，每 16 MB 报一次速度/剩余时间。"""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            total, ranged = _probe_total(url)
            have = target.stat().st_size if target.is_file() else 0
            if ranged and total and total - have > 32 * 1024 * 1024:
                _download_parallel(url, target, total, progress)
                return
            _download_once(url, target, progress)
            return
        except (urllib.error.URLError, OSError, TimeoutError, RuntimeError) as error:
            last_error = error
            size = target.stat().st_size if target.is_file() else 0
            for part in target.parent.glob(target.name + ".part*"):
                part.unlink(missing_ok=True)
            if size == 0:                      # 0 字节的空文件会让 zip 校验一直失败，先删掉
                try:
                    target.unlink()
                except OSError:
                    pass
            if attempt >= attempts:
                break
            log(f"下载中断（{error}；已下 {size // (1024 * 1024)} MB），2 秒后续传重试 {attempt}/{attempts - 1}")
            time.sleep(2)
    raise RuntimeError(
        f"下载 tela 引擎失败：{last_error}\n"
        "已经试了 3 次。加速器/代理不稳时先关掉它再点一次，或手动把 tela-windows-x86_64.zip "
        f"放到 {PLUGIN_DIR} 再点「安装或更新」（会直接用本地包，不联网）。")


def _download_once(url: str, target: Path, progress=None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    offset = target.stat().st_size if target.is_file() else 0
    if offset:
        log(f"续传 {target.name}（已有 {offset // (1024 * 1024)} MB）")
    try:
        response = _open(url, offset)
    except urllib.error.HTTPError as error:
        if error.code == 416:                     # 已经下完
            return
        raise
    mode = "ab" if offset and response.status == 206 else "wb"
    if mode == "wb":
        offset = 0
    header_length = int(response.headers.get("Content-Length") or 0)
    total = header_length + offset
    received = offset
    next_report = (offset // PROGRESS_STEP + 1) * PROGRESS_STEP
    started = time.time()
    with target.open(mode) as handle:
        while True:
            chunk = response.read(DOWNLOAD_CHUNK)
            if not chunk:
                break
            handle.write(chunk)
            received += len(chunk)
            if progress:
                progress(received, total)
            if received >= next_report:
                elapsed = max(0.1, time.time() - started)
                speed = (received - offset) / elapsed / (1024 * 1024)
                remain = (total - received) / (speed * 1024 * 1024) if speed > 0.05 else 0
                pct = f" {received * 100 // total}%" if total else ""
                eta = f"，约剩 {int(remain // 60)} 分 {int(remain % 60)} 秒" if remain > 0 else ""
                log(f"下载中 {received // (1024 * 1024)} / {total // (1024 * 1024)} MB{pct}"
                    f"（{speed:.1f} MB/s{eta}）")
                next_report += PROGRESS_STEP
    if header_length and received < total:
        raise RuntimeError(f"download stopped at {received} / {total} bytes")


def verify_archive(archive: Path) -> None:
    if archive.suffix == ".zip":
        if not zipfile.is_zipfile(archive):
            raise RuntimeError(f"Downloaded file is not a valid zip: {archive}")
    else:
        if not tarfile.is_tarfile(archive):
            raise RuntimeError(f"Downloaded file is not a valid tar.gz: {archive}")


def _looks_complete(archive: Path) -> bool:
    """包是不是完整的（zip/tar 结构能读出来）。不完整就是上次没下完或下坏了。"""
    try:
        verify_archive(archive)
        return True
    except (RuntimeError, OSError, zipfile.BadZipFile, tarfile.TarError):
        return False


def _archive_plan(complete: bool, have: int, total: int) -> str:
    """决定拿这个包怎么办：skip=能用；resume=只下剩下的；fresh=删掉重下。"""
    if complete:
        return "skip"
    if total and 0 < have < total:
        return "resume"
    return "fresh"


def extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as package:
            for member in package.infolist():
                name = member.filename
                if name.startswith("/") or ".." in Path(name).parts or "\\" in name or ":" in name:
                    raise RuntimeError(f"Unsafe path in archive: {name}")
                mode = member.external_attr >> 16
                if mode and (mode & 0o170000) == 0o120000:      # 符号链接
                    raise RuntimeError(f"Symlink inside archive: {name}")
            package.extractall(destination)
        return
    with tarfile.open(archive, "r:gz") as package:
        for member in package.getmembers():
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise RuntimeError(f"Unsafe path in archive: {member.name}")
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise RuntimeError(f"Unsupported archive entry: {member.name}")
        package.extractall(destination)


def _runtime_dir_for(version: str) -> Path:
    safe = re.sub(r"[^0-9A-Za-z._-]", "_", version)
    return RUNTIME_DIR / f"tela-{safe}"


def activate(executable: Path, version: str, abi: int) -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"exe": str(executable), "version": version, "abi": abi,
               "installed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    temporary = ACTIVE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(ACTIVE_FILE)


_install_lock = threading.Lock()


class _InstallFileLock:
    """跨进程锁：ComfyUI 启动和 install.py 同时跑时，別一起往同一个 zip 里写。

    must_hold=True（「安装或更新」）时一定等到拿到锁：没拿到锁就动手，两个进程会同时写同一个
    压缩包和解压目录。拿到锁以后起一个心跳线程定时刷新锁文件的 mtime，免得下载超过 30 分钟
    被别的进程当成「上次装崩了留下的锁」删掉。
    """

    HEARTBEAT_SECONDS = 60

    def __init__(self, path: Path, wait_seconds: int = 1800, must_hold: bool = False):
        self.path = path
        self.held = False
        self.wait_seconds = wait_seconds
        self.must_hold = must_hold
        self._stop = threading.Event()
        self._beat: threading.Thread | None = None

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.HEARTBEAT_SECONDS):
            try:
                os.utime(self.path, None)
            except OSError:
                return

    def __enter__(self):
        deadline = time.time() + self.wait_seconds
        while True:
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, str(os.getpid()).encode())
                finally:
                    os.close(fd)
                self.held = True
                self._beat = threading.Thread(target=self._heartbeat, name="dsai-h3-tela-lock", daemon=True)
                self._beat.start()
                return self
            except FileExistsError:
                try:
                    age = time.time() - self.path.stat().st_mtime
                except OSError:
                    age = 0
                if age > 1800:                     # 上次装崩了留下的锁
                    try:
                        self.path.unlink()
                    except OSError:
                        pass
                    continue
                if not self.must_hold and find_executable() is not None:  # 别的进程已经装好了，不用等
                    return self
                if time.time() > deadline:
                    raise RuntimeError("Another process is installing tela and it has been 30 minutes; "
                                       f"delete the lock file and retry: {self.path}")
                time.sleep(3)

    def __exit__(self, *exc):
        self._stop.set()
        if self._beat is not None:
            self._beat.join(timeout=5)
            self._beat = None
        if self.held:
            try:
                self.path.unlink()
            except OSError:
                pass
        return False


def ensure_runtime(force_update: bool = False, progress=None) -> Path:
    """Return a usable tela executable, downloading the official build if needed."""
    with _install_lock:
        existing = find_executable()
        if existing is not None and not force_update:
            return existing
        if existing is not None and force_update:
            # 「安装或更新」以前是无条件重下 629 MB；先问一下最新版是多少，已经是最新就别下
            identity = read_identity(existing)
            wanted = latest_version()
            if identity and wanted and identity[0] == wanted:
                log(f"已经是最新版 tela {identity[0]}（abi v{identity[1]}），不用重新下载：{existing}")
                if progress:
                    progress(1, 1)
                return existing
            if wanted:
                log(f"最新版 tela 是 {wanted}，本机是 {identity[0] if identity else '未知'}，开始更新")
            else:
                log("查不到最新版本号（网络问题），按更新处理")
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        with _InstallFileLock(RUNTIME_DIR / "install.lock", must_hold=force_update) as lock:
            if not lock.held:
                # 没拿到锁 = 别的进程正在装（或刚装完）。无论如何都不能再并发写同一个压缩包和解压目录。
                existing = find_executable()   # 等的这段时间别人装完了
                if existing is not None:
                    return existing
                raise RuntimeError(
                    "另一个进程正在安装 tela 引擎，这次没有动手（并发写同一个压缩包会把引擎装坏）。"
                    f"等它装完再点一次，或删掉锁文件后重试：{RUNTIME_DIR / 'install.lock'}")
            return _install_locked(progress)


def _rename_with_retry(source: Path, target: Path) -> None:
    """Windows 上目标位置的 DLL 可能短暂被占用：重试几次再放弃。"""
    last: OSError | None = None
    for delay in (0, 0.2, 0.5, 1.0, 2.0):
        if delay:
            time.sleep(delay)
        try:
            source.rename(target)
            return
        except OSError as error:
            last = error
    raise last


def _install_locked(progress) -> Path:
    name = archive_name()
    if not name:
        raise RuntimeError("Automatic install supports Windows x64 / Linux x86_64 only; set TELA_EXECUTABLE manually.")

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    for stale in RUNTIME_DIR.glob(".replaced-*"):     # 上次换目录没删干净的旧引擎（拿不到锁说明没人在装）
        shutil.rmtree(stale, ignore_errors=True)
    downloads = RUNTIME_DIR / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    archive = downloads / name          # 下载 / 校验 / 删除都只动 downloads 里这份副本

    # 用户按 README 手动放的包（插件根目录或 .runtime 下同名 zip）：只读，绝不删改。
    # downloads 里没有完整包时才用它；用之前先复制一份到 downloads，原包原样留着。
    manual = next((candidate for candidate in (PLUGIN_DIR / name, RUNTIME_DIR / name)
                   if candidate.is_file() and candidate != archive), None)
    if manual is not None and not _looks_complete(archive):
        if _looks_complete(manual):
            log(f"用现成的压缩包：{manual}")
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(manual, archive)
        else:
            log(f"手动放的包看起来不完整，先留着不动：{manual}；改为自动下载官方包。")

    url = latest_url(name)
    have = archive.stat().st_size if archive.is_file() else 0
    complete = archive.is_file() and _looks_complete(archive)
    if not complete:
        total, _ranged = _probe_total(url)
        plan = _archive_plan(complete, have, total)
        if plan == "resume":
            log(f"上次没下完（{have // (1024 * 1024)} / {total // (1024 * 1024)} MB），接着续传")
        elif have:
            log(f"上次下的包是坏的（{have // (1024 * 1024)} MB，校验不过），删掉重下")
            archive.unlink(missing_ok=True)
        else:
            log(f"没有找到 tela 引擎，自动下载官方最新版：{url}")
        download(url, archive, progress)
    try:
        verify_archive(archive)
    except RuntimeError:
        # 下载完了但校验还是不过：多半是代理/加速器返回了错误页，别让坏包一直卡着
        archive.unlink(missing_ok=True)
        raise RuntimeError(
            "引擎包下载完但校验失败（常见于加速器/代理返回了错误页面）。已经删掉坏包，"
            "关掉加速器再点一次「安装或更新」，或手动把官方 tela-windows-x86_64.zip 放进插件目录。")

    staging = RUNTIME_DIR / f"staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    log("解压 tela 引擎…")
    extract(archive, staging)
    exe = staging / "bin" / exe_name()
    identity = read_identity(exe)
    if identity is None:
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError(
            "Extracted tela cannot start (GPU driver or CUDA runtime missing).\n"
            f"Put the official {name} into {PLUGIN_DIR} and restart ComfyUI.")
    version, abi = identity
    destination = _runtime_dir_for(version)
    # 旧目录先改名挪开，不在原地删：渲染中的进程还占着 tela.exe / tela.dll 时，rmtree 会先删掉
    # 没被占用的文件再报错，留下一个残破的引擎。备份名不能以 tela- 开头
    # （find_executable 会 glob("tela-*/bin/…") 把它当成引擎）。
    replaced = None
    if destination.exists():
        replaced = RUNTIME_DIR / f".replaced-{version}-{os.getpid()}"
        if replaced.exists():
            shutil.rmtree(replaced, ignore_errors=True)
        try:
            destination.rename(replaced)
        except OSError as error:
            shutil.rmtree(staging, ignore_errors=True)
            raise RuntimeError(
                f"Could not move the old tela folder aside ({error}). "
                "Wait for running jobs to finish, then retry.") from error
    try:
        _rename_with_retry(staging, destination)
    except OSError:
        if replaced is not None and not destination.exists():
            try:
                replaced.rename(destination)      # 新目录没装上：把旧目录改回去，别留一个残破的引擎
            except OSError:
                pass
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if replaced is not None:
        shutil.rmtree(replaced, ignore_errors=True)   # 旧目录用完再删；还被占用就留着，下次安装再清
    exe = destination / "bin" / exe_name()
    activate(exe, version, abi)
    try:                                       # downloads 里这份副本用完就删；手动放的原包不动
        archive.unlink()
    except OSError:
        pass
    log(f"tela {version} (abi v{abi}) 装好了：{exe}")
    return exe


def ensure_runtime_async() -> None:
    """启动 ComfyUI 时后台装，不让用户卡在加载界面。"""
    if find_executable() is not None:
        return

    def worker():
        try:
            ensure_runtime()
        except Exception as error:                 # 启动线程不能把 ComfyUI 带崩
            _warn(f"后台安装 tela 失败：{error}。节点运行时会再试一次。")

    threading.Thread(target=worker, name="dsai-h3-tela-install", daemon=True).start()
