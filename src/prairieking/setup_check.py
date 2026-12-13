"""Local preflight and explicit, cancellable repairs. No GUI or network on import."""
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from . import resource_path
from .windows import WindowsDesktop

BRIDGE = "PrairieKingStateBridge"
FILES = ("manifest.json", BRIDGE + ".dll")
GAME = "Stardew Valley.exe"
SMAPI = "StardewModdingAPI.exe"
SITE = "https://smapi.io/"
LATEST = "https://api.github.com/repos/Pathoschild/SMAPI/releases/latest"


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def _settings():
    return Path(os.environ["LOCALAPPDATA"]) / "PrairieKing" / "settings.json"


def save_game_dir(directory):
    path = _settings()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text("utf-8")) if path.exists() else {}
    if not isinstance(data, dict):
        raise ValueError("设置文件格式错误")
    data["game_dir"] = str(directory)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def steam_libraries(text):
    for value in re.findall(r'(?im)^\s*"(?:path|\d+)"\s*"([^"]+)"', text):
        yield Path(value.replace("\\\\", "\\"))


def _registry(key, name):
    if sys.platform != "win32":
        return
    import winreg
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(hive, key, 0, winreg.KEY_READ | view) as handle:
                    value = winreg.QueryValueEx(handle, name)[0]
                    if isinstance(value, str) and value:
                        yield Path(value)
            except OSError:
                continue


def _candidates():
    try:
        saved = json.loads(_settings().read_text("utf-8"))["game_dir"]
        if isinstance(saved, str) and saved:
            yield Path(saved)
    except (OSError, KeyError, ValueError, TypeError):
        pass
    seen = set()
    for name in ("SteamPath", "InstallPath"):
        for steam in _registry(r"SOFTWARE\Valve\Steam", name):
            if steam in seen:
                continue
            seen.add(steam)
            game = Path("steamapps/common/Stardew Valley")
            yield steam / game
            try:
                libraries = (steam / "steamapps/libraryfolders.vdf").read_text("utf-8-sig")
                for library in steam_libraries(libraries):
                    yield library / game
            except (OSError, ValueError):
                pass
    yield from _registry(r"SOFTWARE\GOG.com\Games\1453375253", "path")
    if sys.platform == "win32":
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            drive = letter + ":\\"
            if ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(drive)) == 3:
                for name in ("Stardew Valley", "Stardew Valley PC", "Stardew Valley (PC)"):
                    yield Path(drive) / "XboxGames" / name / "Content"


def find_game_dirs():
    found = []
    for path in _candidates():
        if path.is_absolute() and path not in found and (path / GAME).is_file():
            found.append(path)
    return found


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d+\.\d+\.\d+(?:\.\d+)?", value):
        return ()
    return tuple(map(int, value.split(".")))


def file_version(path):
    if sys.platform != "win32" or not path.is_file():
        return ""
    api = ctypes.WinDLL("version")
    name = ctypes.c_wchar_p(str(path))
    size = api.GetFileVersionInfoSizeW(name, None)
    if not 0 < size <= 4 * 1024 * 1024:
        return ""
    data = ctypes.create_string_buffer(size)
    info, length = ctypes.POINTER(ctypes.c_uint32)(), ctypes.c_uint()
    if (not api.GetFileVersionInfoW(name, 0, size, data)
            or not api.VerQueryValueW(data, ctypes.c_wchar_p("\\"), ctypes.byref(info), ctypes.byref(length))
            or length.value < 16 or info[0] != 0xFEEF04BD):
        return ""
    return ".".join(map(str, (info[2] >> 16, info[2] & 65535, info[3] >> 16, info[3] & 65535)))


def bridge_source():
    return resource_path("bridge", BRIDGE) if getattr(sys, "frozen", False) else resource_path("build", "bridge", BRIDGE)


def _hashes(folder):
    result = {}
    for name in FILES:
        with (folder / name).open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(65536), b""):
                digest.update(block)
            result[name] = digest.hexdigest()
    return result


def _bridge_matches(game):
    try:
        return _hashes(bridge_source()) == _hashes(game / "Mods" / BRIDGE)
    except OSError:
        return False


def _system_check():
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return Check("系统与权限", "error", "请使用 64 位 Windows 与 64 位助手")
    desktop = WindowsDesktop()
    try:
        for pid in desktop.game_pids():
            if not desktop.executable(pid) or desktop.elevated(pid) != desktop.elevated(os.getpid()):
                return Check("系统与权限", "error", "请用相同权限运行游戏和助手，建议均使用普通权限")
    except OSError:
        return Check("系统与权限", "error", "无法读取游戏进程，请检查权限并重新检测")
    return Check("系统与权限", "ok", "Windows 64 位")


def run_checks(game_dir, model_info=None):
    """model_info is the desktop's already verified (version, description) pair."""
    game = Path(game_dir) if game_dir else None
    valid = game and (game / GAME).is_file() and (game / "Stardew Valley.dll").is_file()
    actual = file_version(game / "Stardew Valley.dll") if valid else ""
    smapi = file_version(game / SMAPI) if valid else ""
    bridge = valid and _bridge_matches(game)
    result = [_system_check(),
              Check("星露谷物语", "ok" if actual else "warn" if valid else "error",
                    actual or ("无法读取版本，连接后确认" if valid else "请选择包含游戏 EXE 和 DLL 的目录")),
              Check("SMAPI", "ok" if version(smapi) >= (4, 0, 0) else "error",
                    smapi if version(smapi) >= (4, 0, 0) else f"{smapi or '未检测到有效版本'}，需要 4.0.0 或以上"),
              Check("只读状态桥", "ok" if bridge else "error",
                    "两个文件校验一致" if bridge else "缺失或与助手内置版本不一致")]
    expected, description = model_info or ("", "未提供已验证模型，可使用内置规则")
    result.append(Check("战术模型", "ok" if expected else "warn", description))
    return result


def _closed():
    if WindowsDesktop().game_pids():
        raise RuntimeError("请先关闭所有星露谷和 SMAPI 进程，再补全依赖")


def _check_cancel(cancel):
    if cancel.is_set():
        raise InterruptedError("已取消补全")


def install_bridge(game, cancel):
    game = Path(game)
    _closed()
    if not (game / GAME).is_file():
        raise ValueError("请选择正确的游戏目录")
    mods = game / "Mods"
    target = mods / BRIDGE
    if any(p.is_symlink() or (p.exists() and getattr(p.lstat(), "st_file_attributes", 0) & 0x400)
           for p in (mods, target)):
        raise ValueError("模组路径包含链接，请手动安装")
    source = bridge_source()
    expected = _hashes(source)
    mods.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=game, prefix=".pk-") as tmp:
        staged = Path(tmp) / BRIDGE
        staged.mkdir()
        for name in FILES:
            shutil.copyfile(source / name, staged / name)
        if _hashes(staged) != expected:
            raise ValueError("状态桥暂存校验失败")
        _check_cancel(cancel)
        _closed()
        # Replace only the two owned files. Keep user settings and other files intact.
        if not target.exists():
            staged.rename(target)
            if _hashes(target) != expected:
                raise ValueError("状态桥安装后校验失败")
            return
        if not target.is_dir():
            raise ValueError("模组路径已被同名文件占用")
        changed = []
        try:
            for name in FILES:
                dest = target / name
                if dest.is_symlink() or (dest.exists() and not dest.is_file()):
                    raise ValueError("模组文件路径异常，请手动检查")
                if dest.exists():
                    shutil.copy2(dest, Path(tmp) / name)
                (staged / name).replace(dest)
                changed.append(name)
            if _hashes(target) != expected:
                raise ValueError("状态桥更新后校验失败")
        except Exception:
            for name in reversed(changed):
                backup = Path(tmp) / name
                if backup.exists():
                    backup.replace(target / name)
                else:
                    (target / name).unlink(missing_ok=True)
            raise


def latest_package():
    request = Request(LATEST, headers={"User-Agent": "PrairieKing-Setup"})
    with urlopen(request, timeout=12) as response:
        release = json.loads(response.read(1024 * 1024))
    tag = release["tag_name"]
    if not re.fullmatch(r"v?\d+\.\d+\.\d+(?:\.\d+)?", tag) or version(tag.lstrip("v")) < (4, 0, 0):
        raise ValueError("SMAPI 正式版标签无效")
    for asset in release["assets"]:
        name = asset["name"]
        if re.fullmatch(r"SMAPI-[\d.]+-installer\.zip", name, re.I):
            url = f"https://github.com/Pathoschild/SMAPI/releases/download/{tag}/{name}"
            digest = asset.get("digest") or ""
            if asset["browser_download_url"] == url and re.fullmatch("sha256:[0-9a-f]{64}", digest):
                return url, digest[7:]
    raise ValueError("未找到可验证的官方 SMAPI 安装包")


def _install_smapi(progress, cancel):
    package, expected = latest_package()
    _check_cancel(cancel)
    with TemporaryDirectory(prefix="PrairieKing-") as tmp:
        archive = Path(tmp) / "smapi.zip"
        digest = hashlib.sha256()
        with urlopen(package, timeout=12) as response, archive.open("wb") as stream:
            if not response.geturl().startswith("https://"):
                raise ValueError("下载地址不安全")
            total = int(response.headers.get("Content-Length") or 40000000)
            while True:
                _check_cancel(cancel)
                block = response.read(256 * 1024)
                if not block:
                    break
                stream.write(block)
                digest.update(block)
                if stream.tell() > 64 * 1024**2:
                    raise ValueError("安装包超出大小限制")
                progress(min(70, int(70 * stream.tell() / max(total, 1))), "下载 SMAPI 最新正式版")
        if digest.hexdigest() != expected:
            raise ValueError("SMAPI 安装包 SHA256 不符，已拒绝执行")
        progress(72, "校验通过，正在解压")
        with ZipFile(archive) as bundle:
            for member in bundle.infolist():
                _check_cancel(cancel)
                bundle.extract(member, tmp)
        script, = Path(tmp).rglob("install on Windows.bat")
        _closed()
        _check_cancel(cancel)
        progress(80, "请在官方安装器中确认游戏目录并完成安装，关闭安装器后继续")
        # Use a fixed relative command, never interpolate a user-selected directory into cmd.
        cmd = Path(os.environ["SystemRoot"]) / "System32/cmd.exe"
        subprocess.run([str(cmd), "/d", "/c", script.name], cwd=script.parent, check=True,
                       creationflags=subprocess.CREATE_NEW_CONSOLE)


def apply_fixes(game_dir, progress, cancel):
    game = Path(game_dir)
    if not (game / GAME).is_file() or not (game / "Stardew Valley.dll").is_file():
        raise ValueError("请先选择有效的游戏目录")
    _check_cancel(cancel)
    _closed()
    if version(file_version(game / SMAPI)) < (4, 0, 0):
        progress(0, "正在连接 SMAPI 官方下载")
        _install_smapi(progress, cancel)
        _check_cancel(cancel)
        if version(file_version(game / SMAPI)) < (4, 0, 0):
            raise RuntimeError("未检测到正确安装的 SMAPI，请确认安装目录")
    if not _bridge_matches(game):
        progress(90, "正在安装配套只读状态桥")
        install_bridge(game, cancel)
    progress(100, "补全完成，正在重新检测")
