"""Native always-on-top controls. Tk stays on the main thread."""

import base64
import ctypes
from ctypes import wintypes
import os
import tkinter as tk
import time

from .desktop_session import DesktopSession
from . import resource_path


INK = "#513018"
PAPER = "#fffdfa"
EDGE = "#f3e5cd"

# Five columns, seven rows; lowercase deliberately retains the sprite UI style.
GLYPHS = {
    "P": (30, 17, 17, 30, 16, 16, 16),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "a": (0, 0, 14, 1, 15, 17, 15),
    "c": (0, 0, 14, 16, 16, 16, 14),
    "d": (1, 1, 15, 17, 17, 17, 15),
    "e": (0, 0, 14, 17, 31, 16, 14),
    "g": (0, 15, 17, 17, 15, 1, 14),
    "i": (4, 0, 12, 4, 4, 4, 14),
    "k": (16, 16, 18, 20, 24, 20, 18),
    "n": (0, 0, 30, 17, 17, 17, 17),
    "o": (0, 0, 14, 17, 17, 17, 14),
    "p": (0, 30, 17, 17, 30, 16, 16),
    "r": (0, 0, 22, 25, 16, 16, 16),
    "s": (0, 0, 15, 16, 14, 1, 30),
    "t": (8, 8, 30, 8, 8, 9, 6),
    "u": (0, 0, 17, 17, 17, 17, 15),
    "v": (0, 0, 17, 17, 17, 10, 4),
    "y": (0, 17, 17, 17, 15, 1, 14),
    ".": (0, 0, 0, 0, 0, 12, 12),
    "?": (14, 17, 1, 2, 4, 0, 4),
    " ": (0, 0, 0, 0, 0, 0, 0),
}


def pixel_text(canvas, value, center_x, top, pixel, fill=INK, tag="lettering"):
    left = round(center_x - (len(value) * 6 - 1) * pixel / 2)
    for index, letter in enumerate(value):
        for row, bits in enumerate(GLYPHS[letter]):
            for column in range(5):
                if bits & (1 << (4 - column)):
                    x, y = left + (index * 6 + column) * pixel, top + row * pixel
                    canvas.create_rectangle(x, y, x + pixel, y + pixel,
                                            width=0, fill=fill, tags=tag)


def stepped(canvas, x, y, width, height, step, fill, tag):
    return canvas.create_polygon(
        x + step, y, x + width - step, y,
        x + width - step, y + step, x + width, y + step,
        x + width, y + height - step, x + width - step, y + height - step,
        x + width - step, y + height, x + step, y + height,
        x + step, y + height - step, x, y + height - step,
        x, y + step, x + step, y + step,
        fill=fill, outline="", tags=tag)


BG, CARD, TEXT = PAPER, "#f5e8d1", INK
TRANSPARENT = "#010203"

# Source pixels measured from the actual PNG, never from its preview display.
# These describe artwork geometry, independently of monitor size and DPI.
ARTWORK_SIZE = 1254
GAMEPAD_BUTTONS = {"up": (780, 908, 821, 946),
                   "down": (780, 992, 821, 1033),
                   "left": (731, 948, 773, 990),
                   "right": (824, 948, 865, 990),
                   "space": (655, 992, 700, 1021)}
DPAD_CELLS = {"w": (1, 0), "a": (0, 1), "s": (1, 2), "d": (2, 1)}
DPAD_BOUNDS = (424, 905, 552, 1036)
DPAD_IDLE = "#51435f"


def work_area(root):
    """Return the launcher monitor's usable rectangle, excluding the taskbar."""
    if os.name == "nt":
        class MonitorInfo(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("monitor", wintypes.RECT),
                        ("work", wintypes.RECT), ("flags", wintypes.DWORD)]

        api = ctypes.WinDLL("user32", use_last_error=True)
        api.MonitorFromRect.argtypes = [ctypes.POINTER(wintypes.RECT), wintypes.DWORD]
        api.MonitorFromRect.restype = wintypes.HANDLE
        api.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
        api.GetMonitorInfoW.restype = wintypes.BOOL
        x, y = root.winfo_x(), root.winfo_y()
        rect = wintypes.RECT(x, y, x + root.winfo_width(), y + root.winfo_height())
        info = MonitorInfo()
        info.size = ctypes.sizeof(info)
        handle = api.MonitorFromRect(ctypes.byref(rect), 2)
        if handle and api.GetMonitorInfoW(handle, ctypes.byref(info)):
            return info.work.left, info.work.top, info.work.right, info.work.bottom
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


def photo(image, width, height):
    import cv2

    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                         interpolation=cv2.INTER_NEAREST)
    ok, encoded = cv2.imencode(".png", resized)
    if not ok:
        raise ValueError("无法显示图像")
    return tk.PhotoImage(data=base64.b64encode(encoded).decode("ascii"))


class NativeOverlay:
    """Applies topmost/no-activate styles only to our own HWND."""

    def __init__(self, root, taskbar=True):
        self.root = root
        self.api = None
        if os.name != "nt":
            return
        self.api = ctypes.WinDLL("user32", use_last_error=True)
        self.api.GetAncestor.argtypes, self.api.GetAncestor.restype = [wintypes.HWND, wintypes.UINT], wintypes.HWND
        self.api.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_int, wintypes.UINT]
        self.api.SetWindowPos.restype = wintypes.BOOL
        suffix = "PtrW" if ctypes.sizeof(ctypes.c_void_p) == 8 else "W"
        get_style = getattr(self.api, "GetWindowLong" + suffix)
        set_style = getattr(self.api, "SetWindowLong" + suffix)
        get_style.argtypes, get_style.restype = [wintypes.HWND, ctypes.c_int], ctypes.c_ssize_t
        set_style.argtypes, set_style.restype = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t], ctypes.c_ssize_t
        self.handle = self.api.GetAncestor(root.winfo_id(), 2)
        style = get_style(self.handle, -20) | 0x08000000
        style = (style | 0x40000) & ~0x80 if taskbar else (style | 0x80) & ~0x40000
        ctypes.set_last_error(0)
        set_style(self.handle, -20, style)
        if ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())
        self.refresh()

    def refresh(self):
        if self.api:
            # Periodic reassertion also handles switching back from the game.
            if not self.api.SetWindowPos(self.handle, -1, 0, 0, 0, 0, 0x13 | 0x20):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            self.root.attributes("-topmost", True)


class FloatingPanel:
    """Floating controller with a confirmation bubble and context menu."""

    def __init__(self, root, session):
        self.root, self.session = root, session
        scale = max(1.0, float(root.tk.call("tk", "scaling")) / (96 / 72))
        self.dp = lambda value: round(value * scale)
        self.size = self.dp(200)
        self.closing = self.dragging = self.checking = False
        self.pressed = self.hovered = False
        self.drag_origin = None
        self.ignore_pointer_until = 0.0
        self.surface_generation = 0
        self.surface_action_done = False
        self.surface = self.surface_native = None
        self.surface_kind = None
        self.last_offer = self.current_offer = 0
        self.error_shown = False
        self.input_lit = frozenset()
        self.input_epoch = 0
        self.last_presses = {}
        self.pulse_until = {}
        root.withdraw()
        root.title("")
        root.overrideredirect(True)
        root.resizable(False, False)
        root.attributes("-topmost", True)
        transparent = TRANSPARENT
        root.configure(bg=transparent)
        if os.name != "nt":
            raise RuntimeError("当前版本支持 Windows。")
        root.attributes("-transparentcolor", transparent)
        import cv2
        import numpy as np

        path = resource_path("assets", "ui", "gamepad.png")
        self.icon_source = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if self.icon_source is None or self.icon_source.ndim != 3 or self.icon_source.shape[2] != 4:
            raise ValueError("缺少透明手柄图片 assets/ui/gamepad.png。")
        if self.icon_source.shape[:2] != (ARTWORK_SIZE, ARTWORK_SIZE):
            raise ValueError("图标素材与按键布局版本不一致，请使用配套的 assets/ui/gamepad.png。")
        # The Windows colour-key window needs hard transparency. Faint alpha
        # residue otherwise turns into visible dark flecks on light desktops.
        _, alpha = cv2.threshold(self.icon_source[:, :, 3], 127, 255, cv2.THRESH_BINARY)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(alpha, connectivity=8)
        if count <= 1:
            raise ValueError("手柄图片完全透明。")
        body = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        self.icon_source[:, :, 3] = np.where(labels == body, 255, 0).astype(np.uint8)
        visible_y, visible_x = np.nonzero(self.icon_source[:, :, 3] > 16)
        if not len(visible_x):
            raise ValueError("手柄图片完全透明。")
        self.icon_center = ((int(visible_x.min()) + int(visible_x.max()) + 1) / (2 * self.icon_source.shape[1]),
                            (int(visible_y.min()) + int(visible_y.max()) + 1) / (2 * self.icon_source.shape[0]))
        self.icon_png = None
        self.prepare_icon()
        root.iconphoto(True, self.picture)
        self.badge = tk.Canvas(root, bg=transparent, borderwidth=0, width=self.size, height=self.size,
                               highlightthickness=0, cursor="hand2")
        self.badge.pack(fill="both", expand=True)
        self.icon_item = self.badge.create_image(0, 0, image=self.picture, anchor="nw")
        # Erase the raster cross before drawing one consistent five-cell D-pad.
        self.dpad_background = self.badge.create_rectangle(0, 0, 0, 0, width=0, fill="#0c0c0c")
        self.dpad_center = self.badge.create_rectangle(0, 0, 0, 0, width=0, fill=DPAD_IDLE)
        self.button_items = {key: self.badge.create_rectangle(0, 0, 0, 0, state="hidden", width=0)
                             for key in (*DPAD_CELLS, *GAMEPAD_BUTTONS)}
        self.badge.bind("<ButtonPress-1>", self.press)
        self.badge.bind("<B1-Motion>", self.drag)
        self.badge.bind("<ButtonRelease-1>", self.release)
        self.badge.bind("<ButtonRelease-3>", self.open_context_menu)
        self.badge.bind("<Enter>", lambda event: self.icon_hover(True))
        self.badge.bind("<Leave>", lambda event: self.icon_hover(False))
        root.geometry(f"{self.size}x{self.size}+{max(0, root.winfo_screenwidth() - self.size - 24)}+24")
        root.update_idletasks()
        self.native = NativeOverlay(root)
        self.paint_icon()
        root.deiconify()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(70, self.poll)
        root.after(500, self.keep_topmost)

    def prepare_icon(self):
        import cv2

        source = self.icon_source
        if source is None:
            source = cv2.imdecode(self.icon_png, cv2.IMREAD_UNCHANGED)
        if source is None:
            raise ValueError("无法读取手柄图片。")
        if self.icon_png is None:
            ok, encoded = cv2.imencode(".png", source)
            if not ok:
                raise ValueError("无法缓存手柄图片。")
            self.icon_png = encoded
        self.icon_pictures = {"normal": photo(source, self.size, self.size),
                              "hover": photo(source, round(self.size * 1.035), round(self.size * 1.035)),
                              "pressed": photo(source, round(self.size * .94), round(self.size * .94))}
        self.picture = self.icon_pictures["normal"]
        # Keep lossless compressed bytes for rare resizes, not a full-resolution
        # RGBA array for the lifetime of the application.
        self.icon_source = None

    def paint_icon(self):
        state = "pressed" if self.pressed else "hover" if self.hovered else "normal"
        picture = self.icon_pictures[state]
        self.badge.itemconfigure(self.icon_item, image=picture)
        # The image and every overlay share one integer origin even when the
        # hover/pressed image has an odd number of pixels.
        left, top = (self.size - picture.width()) // 2, (self.size - picture.height()) // 2
        self.badge.coords(self.icon_item, left, top)

        def coordinates(bounds):
            x1, y1, x2, y2 = bounds
            return (left + round(x1 * picture.width() / ARTWORK_SIZE),
                    top + round(y1 * picture.height() / ARTWORK_SIZE),
                    left + round(x2 * picture.width() / ARTWORK_SIZE),
                    top + round(y2 * picture.height() / ARTWORK_SIZE))

        cell = max(1, round(min(picture.width(), picture.height()) * 43 / ARTWORK_SIZE))
        center_x = left + round(picture.width() * 487 / ARTWORK_SIZE)
        center_y = top + round(picture.height() * 971 / ARTWORK_SIZE)
        grid_x, grid_y = center_x - (3 * cell) // 2, center_y - (3 * cell) // 2
        x1, y1, x2, y2 = coordinates(DPAD_BOUNDS)
        # Include a one-display-pixel margin for nearest-neighbour sampling at
        # fractional DPI scales. No trace of the underlying cross may remain.
        self.badge.coords(self.dpad_background, min(x1, grid_x) - 1, min(y1, grid_y) - 1,
                          max(x2, grid_x + 3 * cell) + 1, max(y2, grid_y + 3 * cell) + 1)
        self.badge.coords(self.dpad_center, grid_x + cell, grid_y + cell,
                          grid_x + 2 * cell, grid_y + 2 * cell)
        for key, (column, row) in DPAD_CELLS.items():
            x, y = grid_x + column * cell, grid_y + row * cell
            self.badge.coords(self.button_items[key], x, y, x + cell, y + cell)
            self.badge.itemconfigure(self.button_items[key], state="normal",
                                    fill="#83ffe0" if key in self.input_lit else DPAD_IDLE)
        for key, (x1, y1, x2, y2) in GAMEPAD_BUTTONS.items():
            item = self.button_items[key]
            self.badge.coords(item, *coordinates((x1, y1, x2, y2)))
            self.badge.itemconfigure(item, state="normal" if key in self.input_lit else "hidden",
                                    fill="#fff29b")

    def update_input_feedback(self, view):
        now = time.monotonic()
        if view.input_epoch != self.input_epoch:
            self.input_epoch = view.input_epoch
            self.last_presses.clear()
            self.pulse_until.clear()
        fresh = 0 <= now - view.input_ack_at <= .2
        if not fresh:
            self.pulse_until.clear()
        else:
            for key, sequence in view.input_presses:
                if sequence > self.last_presses.get(key, 0):
                    self.last_presses[key] = sequence
                    self.pulse_until[key] = now + .14  # Keep short acknowledged taps visible.
        lit = frozenset((set(view.input_keys) | {key for key, until in self.pulse_until.items() if until > now})
                        if fresh else ())
        if lit != self.input_lit:
            self.input_lit = lit
            self.paint_icon()

    def icon_hover(self, hovered):
        self.hovered = hovered
        self.paint_icon()

    def press(self, event):
        if self.closing or self.surface is not None or time.monotonic() < self.ignore_pointer_until:
            self.drag_origin = None
            return
        self.dragging = False
        self.pressed = True
        self.paint_icon()
        self.drag_origin = event.x_root, event.y_root, self.root.winfo_x(), self.root.winfo_y()

    def drag(self, event):
        if self.drag_origin is None:
            return
        x, y, left, top = self.drag_origin
        dx, dy = event.x_root - x, event.y_root - y
        if self.dragging or dx * dx + dy * dy >= self.dp(6) ** 2:
            self.dragging = True
            l, t, r, b = work_area(self.root)
            nx = max(l, min(left + dx, r - self.size))
            ny = max(t, min(top + dy, b - self.size))
            self.root.geometry(f"{self.size}x{self.size}+{nx}+{ny}")

    def release(self, event):
        if self.drag_origin is None:
            return
        self.drag_origin = None
        dragged, self.dragging = self.dragging, False
        self.pressed = False
        self.paint_icon()
        view = self.session.view()
        self.update_input_feedback(view)
        if not dragged and (view.ready or view.suspected) and not view.controlling:
            self.ignore_pointer_until = time.monotonic() + .2
            self.session.command("request")

    def open_context_menu(self, event):
        if self.closing or self.checking or time.monotonic() < self.ignore_pointer_until or self.drag_origin is not None:
            return
        self.ignore_pointer_until = time.monotonic() + .2
        if self.surface_kind == "menu":
            self.hide_surface()
            return
        if self.surface_kind == "offer":
            self.last_offer = 0  # Restore a pending yes/no prompt after dismissing the menu.
        self.show_surface("menu")

    def button(self, parent, text, command):
        generation = self.surface_generation
        normal, hover, pressed = CARD, "#fff6e5", "#e8d7ba"
        foreground = TEXT
        state = {"inside": False, "pressed": False, "eligible": None}
        widget = tk.Button(parent, text=text, relief="flat", borderwidth=0, bg=normal, fg=foreground,
            activebackground=hover, activeforeground=foreground, font=("Microsoft YaHei UI", 10),
            padx=self.dp(16), pady=self.dp(9), cursor="hand2")

        def feedback(inside=None, down=None):
            if inside is not None:
                state["inside"] = inside
            if down is not None:
                state["pressed"] = down
            color = pressed if state["pressed"] and state["inside"] else hover if state["inside"] else normal
            widget.configure(bg=color, activebackground=color)

        def invoke():
            eligible = state["eligible"] is not False and time.monotonic() >= self.ignore_pointer_until
            state["eligible"] = None
            if not eligible:
                return
            if self.closing or self.surface_action_done or generation != self.surface_generation:
                return
            self.surface_action_done = True
            widget.configure(state="disabled")
            command()

        def press_feedback(event):
            state["eligible"] = time.monotonic() >= self.ignore_pointer_until
            feedback(inside=True, down=True)

        widget.configure(command=invoke)
        widget.bind("<Enter>", lambda event: feedback(inside=True))
        widget.bind("<Leave>", lambda event: feedback(inside=False))
        widget.bind("<ButtonPress-1>", press_feedback)
        widget.bind("<ButtonRelease-1>", lambda event: feedback(down=False))
        return widget

    def icon_anchor(self):
        normal = self.icon_pictures["normal"]
        x = self.root.winfo_x() + (self.size - normal.width()) // 2 + self.icon_center[0] * normal.width()
        y = self.root.winfo_y() + (self.size - normal.height()) // 2 + self.icon_center[1] * normal.height()
        return round(x), round(y)

    def offer_bubble(self, window, width, height, above, tail_x):
        """Draw the approved white pixel bubble with real mouse-operated buttons."""
        canvas = tk.Canvas(window, width=width, height=height, bg=TRANSPARENT,
                           borderwidth=0, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        unit = max(1, self.dp(1))
        tail, border = self.dp(12), max(2, self.dp(2))
        body_top = 0 if above else tail
        body_height = height - tail
        stepped(canvas, 0, body_top, width, body_height, self.dp(8), INK, "bubble")
        stepped(canvas, border, body_top + border, width - 2 * border,
                body_height - 2 * border, self.dp(7), EDGE, "bubble")
        inset = border + unit
        stepped(canvas, inset, body_top + inset, width - 2 * inset,
                body_height - 2 * inset, self.dp(6), PAPER, "bubble")
        # Reflect the tail when the bubble has to sit above the character.
        edge_y, sign = (body_height, 1) if above else (body_top, -1)
        center = max(self.dp(18), min(tail_x, width - self.dp(18)))
        for half, length, fill in ((self.dp(12), tail, INK), (self.dp(8), tail - border, PAPER)):
            points = []
            for dx, dy in ((-half, -border), (-half, 0), (-half//2, 0),
                           (-half//2, length//2), (-unit, length//2), (-unit, length),
                           (unit, length), (unit, length//2), (half//2, length//2),
                           (half//2, 0), (half, 0), (half, -border)):
                points.extend((center + dx, edge_y + sign * dy))
            canvas.create_polygon(*points, fill=fill, outline="")
        font_pixel = max(1, min(self.dp(2), (width - self.dp(20)) // 137))
        pixel_text(canvas, "Prairie King suspected.", width / 2, body_top + self.dp(17), font_pixel)
        pixel_text(canvas, "Take over?", width / 2, body_top + self.dp(39), font_pixel)

        generation = self.surface_generation
        button_width, button_height = self.dp(92), self.dp(32)
        gap, button_top = self.dp(18), body_top + self.dp(70)
        first = round((width - 2 * button_width - gap) / 2)
        buttons = []
        for index, (label, command) in enumerate((("yes", self.takeover), ("no", self.cancel))):
            x = first + index * (button_width + gap)
            tag = "decision_" + label
            stepped(canvas, x, button_top, button_width, button_height, self.dp(4), INK, tag)
            normal = "#edf4d3" if index == 0 else "#f8ecd9"
            face = stepped(canvas, x + border, button_top + border,
                           button_width - 2 * border, button_height - 2 * border,
                           self.dp(3), normal, tag)
            pixel_text(canvas, label, x + button_width / 2,
                       button_top + (button_height - 7 * font_pixel) // 2, font_pixel, tag=tag)
            buttons.append((x, button_top, x + button_width, button_top + button_height,
                            face, normal, command))
        pointer = {"hover": None, "down": None, "eligible": False}

        def locate(event):
            return next((i for i, b in enumerate(buttons)
                         if b[0] <= event.x < b[2] and b[1] <= event.y < b[3]), None)

        def repaint():
            for i, b in enumerate(buttons):
                color = ("#c9dfb3" if i == 0 else "#e4cea9") if pointer["down"] == i and pointer["hover"] == i else (
                    "#f6ffe6" if i == 0 else "#fff5e5") if pointer["hover"] == i else b[5]
                canvas.itemconfigure(b[4], fill=color)
            canvas.configure(cursor="hand2" if pointer["hover"] is not None else "arrow")

        def motion(event):
            pointer["hover"] = locate(event)
            repaint()

        def press(event):
            pointer.update(hover=locate(event), down=locate(event),
                           eligible=time.monotonic() >= self.ignore_pointer_until)
            repaint()

        def release(event):
            index, pointer["down"] = pointer["down"], None
            pointer["hover"] = locate(event)
            repaint()
            if (index is not None and pointer["hover"] == index and pointer["eligible"]
                    and not self.closing and not self.surface_action_done
                    and generation == self.surface_generation
                    and time.monotonic() >= self.ignore_pointer_until):
                self.surface_action_done = True
                buttons[index][6]()

        def leave(event):
            pointer["hover"] = None
            repaint()

        canvas.bind("<Motion>", motion)
        canvas.bind("<Leave>", leave)
        canvas.bind("<ButtonPress-1>", press)
        canvas.bind("<ButtonRelease-1>", release)

    def show_surface(self, kind, offer_id=0):
        if self.closing:
            return
        anchor_x, anchor_y = self.icon_anchor()
        self.pressed = self.hovered = self.dragging = False
        self.drag_origin = None
        self.paint_icon()
        self.surface_generation += 1
        self.surface_action_done = False
        self.session.set_interaction(True)
        if kind == "error":
            self.root.withdraw()
        if self.surface:
            self.surface.destroy()
        self.surface_kind, self.current_offer = kind, offer_id
        window = self.surface = tk.Toplevel(self.root)
        window.withdraw()
        window.title("")
        window.overrideredirect(True)
        window.resizable(False, False)
        window.attributes("-topmost", True)
        window.configure(bg=BG)
        window.protocol("WM_DELETE_WINDOW", self.hide_surface if kind == "menu" else self.cancel)
        left, top, right, bottom = work_area(self.root)
        margin = self.dp(12)
        width = min(self.dp(200 if kind == "menu" else 300), right - left - 2 * margin)
        x = max(left + margin, min(anchor_x - width // 2, right - width - margin))
        above = False
        if kind == "offer":
            height = self.dp(132)
            desired_y = self.root.winfo_y() + self.size + self.dp(4)
            above = desired_y + height > bottom - margin
            if above:
                desired_y = self.root.winfo_y() - height - self.dp(4)
            window.configure(bg=TRANSPARENT)
            window.attributes("-transparentcolor", TRANSPARENT)
            self.offer_bubble(window, width, height, above, anchor_x - x)
        else:
            body = tk.Frame(window, bg=BG, highlightthickness=1, highlightbackground=INK)
            body.pack(fill="both", expand=True)
        if kind == "menu":
            tk.Label(body, text=self.session.view().mode, bg=BG, fg=INK, wraplength=self.dp(175)).pack(pady=5)
            self.button(body, "环境检查", self.check_environment).pack(fill="x", padx=self.dp(5))
            self.button(body, "返回手柄", self.hide_surface).pack(fill="x", padx=self.dp(5), pady=2)
            self.button(body, "取消接管", self.cancel).pack(fill="x", padx=self.dp(5), pady=(self.dp(5), self.dp(3)))
            self.button(body, "退出", self.close).pack(fill="x", padx=self.dp(5), pady=(0, self.dp(5)))
        elif kind == "error":
            text = ("观察已停止。\n" + (self.session.view().error or "未知异常").splitlines()[0][:180]
                    + "\n\n详细错误已输出到运行终端。")
            tk.Label(body, text=text, bg=BG, fg=TEXT, wraplength=self.dp(230), justify="left",
                font=("Microsoft YaHei UI", 10), padx=self.dp(18), pady=self.dp(18)).pack(fill="x")
            row = tk.Frame(body, bg=BG)
            row.pack(fill="x", padx=self.dp(14), pady=(0, self.dp(14)))
            for column in range(2):
                row.grid_columnconfigure(column, weight=1, uniform="decisions")
            self.button(row, "退出", self.close).grid(row=0, column=0, columnspan=2, sticky="ew")
        window.update_idletasks()
        if kind == "menu":
            height = window.winfo_reqheight()
            desired_y = self.root.winfo_y() + self.size + self.dp(4)
            if desired_y + height > bottom - margin:
                desired_y = self.root.winfo_y() - height - self.dp(4)
        elif kind != "offer":
            height = window.winfo_reqheight()
            desired_y = anchor_y - height // 2
        y = max(top + margin, min(desired_y, bottom - height - margin))
        window.geometry(f"{width}x{height}+{x}+{y}")
        window.update_idletasks()
        self.surface_native = NativeOverlay(window, taskbar=(kind == "error"))
        window.deiconify()
        self.ignore_pointer_until = time.monotonic() + .2

    def check_environment(self):
        from .setup_window import SetupWindow, inspect_setup
        self.checking = True
        self.surface.withdraw()
        try:
            info = self.session.model_info()
            SetupWindow(self.root, *inspect_setup(info), info, manual=True)
        finally:
            self.checking = False
            self.hide_surface()

    def hide_surface(self, release=True):
        self.surface_generation += 1
        self.surface_action_done = True
        self.ignore_pointer_until = time.monotonic() + .2
        if self.surface:
            self.surface.destroy()
            self.surface = self.surface_native = None
        self.surface_kind = None
        if not self.closing and not self.root.winfo_ismapped():
            self.root.deiconify()
        if release:
            self.session.set_interaction(False)

    def takeover(self):
        offer_id = self.current_offer
        # Keep the interaction gate closed until the decision is queued.
        self.hide_surface(release=False)
        self.session.command("takeover", offer_id)

    def cancel(self):
        self.session.command("cancel")
        self.hide_surface()

    def keep_topmost(self):
        if not self.closing:
            if self.root.winfo_ismapped():
                self.native.refresh()
            if self.surface is not None:
                self.surface_native.refresh()
            self.root.after(500, self.keep_topmost)

    def poll(self):
        if self.checking:
            self.root.after(100, self.poll)
            return
        if self.closing:
            if self.session.finished.is_set():
                self.root.destroy()
            else:
                self.root.after(30, self.poll)
            return
        view = self.session.view()
        self.update_input_feedback(view)
        if view.error and not self.error_shown:
            self.error_shown = True
            self.show_surface("error")
        elif self.surface_kind == "offer" and view.offer_id == 0:
            self.hide_surface()
        elif (view.offer_id > self.last_offer and (view.ready or view.suspected)
              and self.surface is None and self.drag_origin is None):
            self.last_offer = view.offer_id
            self.show_surface("offer", view.offer_id)
        self.root.after(70, self.poll)

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.session.command("stop")
        self.root.withdraw()
        if self.surface:
            self.surface.withdraw()


def run_panel():
    from .windows import WindowsDesktop
    from .setup_window import SetupWindow, inspect_setup
    from .model_policy import desktop_policy

    WindowsDesktop().set_dpi_awareness()
    root = tk.Tk()
    root.withdraw()
    session = DesktopSession(desktop_policy())
    try:
        info = session.model_info()
        game, results = inspect_setup(info)
        if any(r.status == "error" for r in results) and not SetupWindow(root, game, results, info).enter:
            return 0
        FloatingPanel(root, session)
        root.after(50, session.start)
        root.mainloop()
    finally:
        session.command("stop")
        if session.thread.is_alive():
            session.thread.join(3)
        try:
            root.destroy()
        except tk.TclError:
            pass
    return 1 if session.view().error else 0
