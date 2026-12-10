"""Read-only Windows window identity and geometry; no screen capture backend."""

from dataclasses import dataclass
import ctypes
from ctypes import wintypes
import os

from .state import Box


GAME_EXECUTABLES = {"stardew valley.exe", "stardewvalley.exe", "stardewmoddingapi.exe"}


@dataclass(frozen=True)
class GameWindow:
    handle: int
    process_id: int
    title: str


class WindowUnavailable(RuntimeError):
    pass


class WindowsDesktop:
    """Small read-only Win32 facade. Never changes focus, mouse position, or windows."""

    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("Live window control currently requires Windows")
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "GetForegroundWindow": ([], wintypes.HWND),
            "GetWindowThreadProcessId": ([wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
            "GetWindowTextLengthW": ([wintypes.HWND], ctypes.c_int),
            "GetWindowTextW": ([wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
            "GetClientRect": ([wintypes.HWND, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
            "ClientToScreen": ([wintypes.HWND, ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
            "IsWindow": ([wintypes.HWND], wintypes.BOOL),
            "IsWindowVisible": ([wintypes.HWND], wintypes.BOOL),
            "IsIconic": ([wintypes.HWND], wintypes.BOOL),
            "GetAsyncKeyState": ([ctypes.c_int], ctypes.c_short),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.user32, name)
            function.argtypes, function.restype = arguments, result
        self.kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel32.OpenProcess.restype = wintypes.HANDLE
        self.kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        self.kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        self.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel32.CloseHandle.restype = wintypes.BOOL
        self.discovery_status = "等待星露谷游戏窗口"

    def set_dpi_awareness(self):
        # Only changes this process's coordinate interpretation.
        function = getattr(self.user32, "SetProcessDpiAwarenessContext", None)
        if function:
            function.argtypes, function.restype = [ctypes.c_void_p], wintypes.BOOL
            function(ctypes.c_void_p(-4))

    def process_id(self, handle):
        value = wintypes.DWORD()
        self.user32.GetWindowThreadProcessId(handle, ctypes.byref(value))
        return value.value

    def executable(self, process_id):
        handle = self.kernel32.OpenProcess(0x1000, False, process_id)
        if not handle:
            return ""
        try:
            buffer = ctypes.create_unicode_buffer(32768)
            length = wintypes.DWORD(len(buffer))
            if self.kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(length)):
                return os.path.basename(buffer.value).lower()
            return ""
        finally:
            self.kernel32.CloseHandle(handle)

    def foreground_game_window(self):
        """Bind the actual foreground HWND; a game window may have no caption."""
        handle = self.user32.GetForegroundWindow()
        if not handle:
            self.discovery_status = "当前没有可用的前台窗口"
            return None
        pid = self.process_id(handle)
        executable = self.executable(pid)
        if not executable:
            self.discovery_status = "无法读取前台程序身份，暂不绑定游戏窗口"
            return None
        if executable not in GAME_EXECUTABLES:
            self.discovery_status = f"当前前台程序为 {executable}，等待切回星露谷"
            return None
        if not self.user32.IsWindowVisible(handle) or self.user32.IsIconic(handle):
            self.discovery_status = "已找到星露谷进程，但窗口不可见或已最小化"
            return None
        rect = wintypes.RECT()
        if not self.user32.GetClientRect(handle, ctypes.byref(rect)) or rect.right <= 0 or rect.bottom <= 0:
            self.discovery_status = "已找到星露谷进程，等待可用的游戏画面窗口"
            return None
        length = self.user32.GetWindowTextLengthW(handle)
        title = ctypes.create_unicode_buffer(length + 1)
        self.user32.GetWindowTextW(handle, title, length + 1)
        self.discovery_status = f"已绑定星露谷前台窗口（PID {pid}）"
        return GameWindow(int(handle), pid, title.value or "Stardew Valley")

    def bound_window_exists(self, target):
        return bool(self.user32.IsWindow(target.handle) and
                    self.process_id(target.handle) == target.process_id)

    def foreground(self, target):
        return bool(self.bound_window_exists(target) and
                    self.user32.GetForegroundWindow() == target.handle and
                    not self.user32.IsIconic(target.handle))

    def modifiers_down(self):
        # Safety interlock only: suppress game input while a modifier is held.
        return any(self.user32.GetAsyncKeyState(k) & 0x8000 for k in (0x10, 0x11, 0x12, 0x5B, 0x5C))

    def client_box(self, target):
        if not self.bound_window_exists(target) or self.user32.IsIconic(target.handle):
            raise WindowUnavailable("game window closed or minimized")
        rect, origin = wintypes.RECT(), wintypes.POINT(0, 0)
        if not self.user32.GetClientRect(target.handle, ctypes.byref(rect)):
            raise WindowUnavailable("cannot read game window size")
        if not self.user32.ClientToScreen(target.handle, ctypes.byref(origin)):
            raise WindowUnavailable("cannot locate game window")
        if rect.right <= 0 or rect.bottom <= 0:
            raise WindowUnavailable("game window has no drawable area")
        return Box(origin.x, origin.y, rect.right, rect.bottom)
