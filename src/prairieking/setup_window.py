"""Tk preflight. Only the Tk thread updates widgets."""
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from . import resource_path, setup_check as check
from .floating_panel import INK, PAPER, CARD, EDGE


def inspect_setup(model_info):
    games = check.find_game_dirs()
    game = games[0] if games else None
    return game, check.run_checks(game, model_info)


class SetupWindow:
    def __init__(self, root, game, results, model_info):
        self.game, self.model_info = game, model_info
        self.enter = self.busy = False
        self.window = w = tk.Toplevel(root, bg=INK, padx=3, pady=3)
        w.title("Prairie King · 环境检查")
        w.resizable(False, False)
        w.protocol("WM_DELETE_WINDOW", self.close)
        self.body = tk.Frame(w, bg=PAPER, padx=20, pady=16)
        self.body.pack()
        self.icon = tk.PhotoImage(file=str(resource_path("assets", "ui", "gamepad.png"))).subsample(19)
        w.iconphoto(False, self.icon)
        self.show(results)
        w.grab_set()
        w.wait_window()

    def page(self, title):
        for child in self.body.winfo_children():
            child.destroy()
        tk.Label(self.body, image=self.icon, text="  " + title, compound="left", bg=PAPER, fg=INK,
                 font=("Microsoft YaHei UI", 16, "bold")).pack(anchor="w")
        tk.Frame(self.body, height=3, width=470, bg=EDGE).pack(fill="x", pady=8)

    def button(self, title, command, primary=False):
        tk.Button(self.body, text=title, command=command, bg=INK if primary else CARD,
                  fg=PAPER if primary else INK, activebackground=EDGE, activeforeground=INK,
                  relief="flat", cursor="hand2", font=("Microsoft YaHei UI", 10), pady=4).pack(fill="x", pady=2)

    def show(self, results, ready=False):
        self.page("准备就绪" if ready else "检查游戏环境")
        tk.Label(self.body, text=str(self.game or "尚未找到游戏目录"), wraplength=460,
                 bg=PAPER, fg=INK, justify="left").pack(anchor="w")
        self.button("更改游戏目录…", self.change)
        for item in results:
            mark, color = {"ok": ("通过", "#326443"), "warn": ("提示", "#92550d"),
                           "error": ("待处理", "#a33625")}[item.status]
            tk.Label(self.body, text=f"【{mark}】{item.name}   {item.detail}", fg=color, bg=PAPER,
                     wraplength=460, justify="left", font=("Microsoft YaHei UI", 10)).pack(anchor="w", pady=4)
        if ready:
            self.button("进入悬浮手柄助手", self.finish, True)
            self.button("启动 SMAPI 并进入助手", self.launch)
        elif not any(r.status == "error" for r in results):
            self.button("继续", lambda: self.show(results, True), True)
        else:
            self.button("一键自动补全", self.fix, True)
            self.button("跳过检查，进入助手", self.finish)
        self.button("重新检测", self.refresh)
        self.button("手动安装指南", self.guide)

    def guide(self):
        messagebox.showinfo("手动安装", "1. 关闭游戏，从 smapi.io 下载并运行 Windows 安装器。\n"
            "2. 确认游戏目录，安装后回到这里点击一键自动补全，或将发布包内的 "
            "PrairieKingStateBridge 文件夹复制到游戏 Mods 目录。\n3. 重新检测，用 SMAPI 启动游戏。",
            parent=self.window)
        webbrowser.open(check.SITE)

    def refresh(self):
        if self.game is None:
            self.game, results = inspect_setup(self.model_info)
        else:
            results = check.run_checks(self.game, self.model_info)
        self.show(results, not any(r.status == "error" for r in results))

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
        self.page("补全游戏环境")
        self.busy = True
        self.cancel = Event()
        messages = Queue()
        status = tk.Label(self.body, text="准备检查…", wraplength=460, bg=PAPER, fg=INK)
        status.pack(pady=12)
        bar = ttk.Progressbar(self.body, maximum=100)
        bar.pack(fill="x", pady=12)
        self.button("取消后续步骤", self.close)
        self.button("浏览器下载 SMAPI", lambda: webbrowser.open(check.SITE))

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
                        if n == 101:
                            self.refresh()
                        else:
                            self.page("补全未完成")
                            tk.Label(self.body, text=msg, bg=PAPER, fg=INK, wraplength=460).pack(pady=12)
                            self.button("打开 SMAPI 官网", lambda: webbrowser.open(check.SITE), True)
                            self.button("返回检查清单", self.refresh)
                            self.button("跳过检查，进入助手", self.finish)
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
            self.window.title("正在取消 · 如已打开官方安装器，请先关闭它")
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
