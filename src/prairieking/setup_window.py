"""Compact, centered preflight UI. Only the Tk thread updates widgets."""
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from . import resource_path, setup_check as check
from .floating_panel import INK, PAPER, CARD, EDGE

SUBTLE = "#7c5b40"
OK_FG, OK_BG = "#2f6b3c", "#eef8e6"
WARN_FG, WARN_BG = "#8a5a05", "#fff7e0"
ERR_FG, ERR_BG = "#a33625", "#fdeeee"
PRI_BG, PRI_HOVER = "#5c8d36", "#4d782c"
SEC_HOVER = "#ecdcc1"

LABELS = {
    "系统与权限": "系统与权限",
    "星露谷物语": "游戏目录",
    "SMAPI": "SMAPI",
    "只读状态桥": "配套模组",
}


def inspect_setup(model_info):
    games = check.find_game_dirs()
    game = games[0] if games else None
    return game, check.run_checks(game, model_info)


def _short_detail(item):
    if item.name == "只读状态桥":
        return "已是最新" if item.status == "ok" else "缺失或需更新"
    if item.name == "SMAPI":
        return item.detail if item.status == "ok" else "未安装或版本过低（需 ≥ 4.0）"
    if item.name == "星露谷物语":
        return f"v{item.detail}" if item.status == "ok" else ("已定位" if item.status == "warn" else "未找到游戏目录")
    return item.detail


def _trim_path(path, limit=42):
    text = str(path) if path else "未检测到游戏目录，请点击右侧选择"
    return text if len(text) <= limit else text[:16] + "…" + text[-(limit - 17):]


class SetupWindow:
    def __init__(self, root, game, results, model_info, *, manual=False):
        self.game, self.model_info, self.manual = game, model_info, manual
        self.enter = self.busy = False
        self.cancel_btn = None
        self.window = w = tk.Toplevel(root, bg=INK, padx=2, pady=2)
        w.withdraw()
        w.title("Prairie King · 环境检查")
        w.resizable(False, False)
        w.protocol("WM_DELETE_WINDOW", self.close)
        self.body = tk.Frame(w, bg=PAPER, padx=20, pady=16, width=440)
        self.body.pack(fill="both", expand=True)
        self.icon = tk.PhotoImage(file=str(resource_path("assets", "ui", "gamepad.png"))).subsample(28)
        w.iconphoto(False, self.icon)
        self._style_progress()
        self.show(results)
        self._center()
        w.deiconify()
        w.grab_set()
        w.wait_window()

    def _style_progress(self):
        style = ttk.Style(self.window)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("PK.Horizontal.TProgressbar", troughcolor=CARD, background=PRI_BG,
                        bordercolor=EDGE, lightcolor=PRI_BG, darkcolor=PRI_BG, thickness=14)

    def _center(self):
        self.window.update_idletasks()
        width = max(440, self.window.winfo_reqwidth())
        height = self.window.winfo_reqheight()
        x = max(0, (self.window.winfo_screenwidth() - width) // 2)
        y = max(0, (self.window.winfo_screenheight() - height) // 2)
        self.window.geometry(f"{width}x{height}+{x}+{y}")

    def _clear(self, title, subtitle=""):
        for child in self.body.winfo_children():
            child.destroy()
        header = tk.Frame(self.body, bg=PAPER)
        header.pack(fill="x")
        tk.Label(header, image=self.icon, bg=PAPER).pack(side="left", padx=(0, 10))
        titles = tk.Frame(header, bg=PAPER)
        titles.pack(side="left", fill="x", expand=True)
        tk.Label(titles, text=title, bg=PAPER, fg=INK,
                 font=("Microsoft YaHei UI", 13, "bold")).pack(anchor="w")
        if subtitle:
            tk.Label(titles, text=subtitle, bg=PAPER, fg=SUBTLE,
                     font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(1, 0))
        tk.Frame(self.body, height=2, bg=EDGE).pack(fill="x", pady=(10, 12))

    def _btn(self, parent, text, command, *, primary=False, padx=14, pady=6):
        normal = PRI_BG if primary else CARD
        hover = PRI_HOVER if primary else SEC_HOVER
        fg = "#ffffff" if primary else INK
        widget = tk.Button(parent, text=text, command=command, bg=normal, fg=fg,
                           activebackground=hover, activeforeground=fg, relief="flat",
                           borderwidth=0, cursor="hand2", padx=padx, pady=pady,
                           font=("Microsoft YaHei UI", 10, "bold" if primary else "normal"))
        widget.bind("<Enter>", lambda _: widget.configure(bg=hover) if widget["state"] == "normal" else None)
        widget.bind("<Leave>", lambda _: widget.configure(bg=normal) if widget["state"] == "normal" else None)
        return widget

    def show(self, results, *, done=False):
        core = [r for r in results if r.name != "战术模型"]
        has_error = any(r.status == "error" for r in core)
        if done:
            title, sub = "补全完成", "环境已就绪，正在进入悬浮手柄…"
        elif has_error:
            title, sub = "发现缺失依赖", "补全前请先关闭《星露谷物语》"
        else:
            title, sub = "环境正常", "所有运行依赖均已就绪"
        self._clear(title, sub)

        # Compact single-row game directory bar
        dir_row = tk.Frame(self.body, bg=CARD, padx=10, pady=7)
        dir_row.pack(fill="x", pady=(0, 10))
        tk.Label(dir_row, text=_trim_path(self.game), bg=CARD, fg=INK,
                 font=("Microsoft YaHei UI", 9)).pack(side="left", fill="x", expand=True, anchor="w")
        if not done:
            self._btn(dir_row, "更改", self.change, padx=10, pady=2).pack(side="right")

        # Clean single-line cards for the 4 core checks
        for item in core:
            fg, bg, sym = {"ok": (OK_FG, OK_BG, "√"), "warn": (WARN_FG, WARN_BG, "!"),
                           "error": (ERR_FG, ERR_BG, "×")}[item.status]
            row = tk.Frame(self.body, bg=bg, padx=10, pady=6)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=f"{sym}  {LABELS.get(item.name, item.name)}", bg=bg, fg=fg,
                     font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")
            tk.Label(row, text=_short_detail(item), bg=bg, fg=fg,
                     font=("Microsoft YaHei UI", 9)).pack(side="right")

        # Quiet one-line strategy note (no scary warning)
        strategy = "当前策略：AI 模型" if (self.model_info and self.model_info[0]) else "当前策略：内置规则"
        tk.Label(self.body, text=strategy, bg=PAPER, fg=SUBTLE,
                 font=("Microsoft YaHei UI", 8)).pack(anchor="w", pady=(8, 10))

        if done:
            self._center()
            self.window.after(550, self.finish)
            return

        # Single horizontal action bar
        actions = tk.Frame(self.body, bg=PAPER)
        actions.pack(fill="x")
        if has_error:
            main_label = "选择游戏目录" if not self.game else "一键补全"
            self._btn(actions, main_label, self.fix if self.game else self.change, primary=True).pack(
                side="left", fill="x", expand=True)
            self._btn(actions, "跳过", self.finish).pack(side="left", padx=(8, 0))
            self._btn(actions, "手动指南", self.guide).pack(side="left", padx=(8, 0))
        else:
            self._btn(actions, "启动 SMAPI", self.launch, primary=True).pack(side="left", fill="x", expand=True)
            self._btn(actions, "重新检测", self.refresh).pack(side="left", padx=(8, 0))
            self._btn(actions, "关闭" if self.manual else "进入助手", self.finish).pack(side="left", padx=(8, 0))
        self._center()

    def guide(self):
        messagebox.showinfo("手动安装指南",
                            "1. 关闭游戏，从 smapi.io 下载并运行 Windows 安装器。\n"
                            "2. 将压缩包内的 PrairieKingStateBridge 文件夹复制到游戏 Mods 目录。\n"
                            "3. 回到此窗口重新检测，再用 SMAPI 启动游戏。",
                            parent=self.window)
        webbrowser.open(check.SITE)

    def refresh(self, *, auto_enter=False):
        if self.game is None:
            self.game, results = inspect_setup(self.model_info)
        else:
            results = check.run_checks(self.game, self.model_info)
        ok = not any(r.status == "error" for r in results if r.name != "战术模型")
        self.show(results, done=(auto_enter and ok and not self.manual))

    def change(self):
        path = filedialog.askdirectory(parent=self.window, mustexist=True)
        if path:
            self.game = Path(path)
            if (self.game / check.GAME).is_file():
                try:
                    check.save_game_dir(self.game)
                except (OSError, ValueError) as error:
                    messagebox.showwarning("无法记住目录", str(error), parent=self.window)
            self.refresh()

    def fix(self):
        if not self.game:
            self.change()
            return
        self._clear("正在补全依赖…", "请保持《星露谷物语》处于关闭状态")
        self.busy = True
        self.cancel = Event()
        messages = Queue()
        status = tk.Label(self.body, text="准备检查…", wraplength=400, bg=PAPER, fg=INK,
                          font=("Microsoft YaHei UI", 10))
        status.pack(anchor="w", pady=(4, 8))
        bar = ttk.Progressbar(self.body, maximum=100, style="PK.Horizontal.TProgressbar")
        bar.pack(fill="x", pady=(0, 14))
        actions = tk.Frame(self.body, bg=PAPER)
        actions.pack(fill="x")
        self.cancel_btn = self._btn(actions, "取消", self.close)
        self.cancel_btn.pack(side="left", fill="x", expand=True)
        self._btn(actions, "官网下载 SMAPI", lambda: webbrowser.open(check.SITE)).pack(side="left", padx=(8, 0))
        self._center()

        def worker():
            try:
                check.apply_fixes(self.game, lambda n, msg: messages.put((n, msg)), self.cancel)
            except Exception as error:
                messages.put((-1, str(error)))
            else:
                messages.put((101, ""))

        def poll():
            try:
                while True:
                    n, msg = messages.get_nowait()
                    if n in (-1, 101):
                        self.busy = False
                        self.cancel_btn = None
                        if n == 101:
                            self.refresh(auto_enter=True)
                        else:
                            self._clear("补全未完成", "可重试或通过官网手动安装")
                            tk.Label(self.body, text=msg, bg=ERR_BG, fg=ERR_FG, wraplength=400,
                                     justify="left", padx=12, pady=10,
                                     font=("Microsoft YaHei UI", 9)).pack(fill="x", pady=(0, 12))
                            row = tk.Frame(self.body, bg=PAPER)
                            row.pack(fill="x")
                            self._btn(row, "返回重检", self.refresh, primary=True).pack(side="left", fill="x", expand=True)
                            self._btn(row, "打开官网", lambda: webbrowser.open(check.SITE)).pack(side="left", padx=(8, 0))
                            self._btn(row, "跳过", self.finish).pack(side="left", padx=(8, 0))
                            self._center()
                        return
                    bar["value"] = n
                    status.configure(text=msg)
            except Empty:
                self.window.after(75, poll)

        Thread(target=worker, name="PrairieSetup").start()
        poll()

    def close(self):
        if self.busy:
            self.cancel.set()
            if self.cancel_btn is not None:
                self.cancel_btn.configure(text="正在取消…", state="disabled")
            self.window.title("Prairie King · 正在取消")
        else:
            self.window.destroy()

    def finish(self):
        self.enter = True
        self.close()

    def launch(self):
        try:
            check._closed()
            subprocess.Popen([str(self.game / check.SMAPI)], cwd=self.game)
        except (OSError, RuntimeError) as error:
            messagebox.showwarning("无法启动", str(error), parent=self.window)
            return
        self.finish()
