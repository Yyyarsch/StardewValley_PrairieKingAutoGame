"""Bounded, latest-only read-only SMAPI state transport. No capture or keyboard API."""

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import json
import math
import os
import threading
import time

from .state import Box, Combat, Direction, GameState, Scene, Track, tracked_enemy


PIPE = r"\\.\pipe\PrairieKing.ReadOnlyState.v3"
MAX_PACKET = 262144


class BridgeUnavailable(RuntimeError):
    pass


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("State contains an invalid integer")
    return value


def number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("State contains an invalid coordinate or timing value")
    return value


@dataclass(frozen=True)
class Snapshot:
    instance: str
    encounter: int
    pid: int
    state: GameState
    active: bool
    battle: bool
    read_ms: float
    own_bullet_count: int
    error: str = ""
    phase: str = "battle"

    @property
    def run_key(self):
        return self.pid, self.instance, self.encounter

    @property
    def finished(self):
        return self.phase in ("victory", "game_over", "exited")

    @property
    def context(self):
        return (self.instance, self.encounter, self.state.width, self.state.height, self.state.obstacles)


class Decoder:
    """Validate schema, native clock, pipe-owner PID, order, and bounded objects."""

    def __init__(self):
        self.identity = None
        self.sequence = -1
        self.previous = None

    def decode(self, raw, server_pid, qpc_now, monotonic_now):
        if len(raw) > MAX_PACKET:
            raise ValueError("Bridge packet exceeds size limit")
        packet = json.loads(raw)
        if type(packet) is not dict or packet.get("protocol") != 3 or packet.get("read_only") is not True:
            raise ValueError("Expected read-only bridge protocol 3; update the installed mod to 0.4.1")
        pid = integer(packet.get("pid"), 1, 0xFFFFFFFF)
        if pid != server_pid:
            raise ValueError("State PID differs from Windows pipe owner")
        instance = packet.get("instance")
        if type(instance) is not str or len(instance) != 32 or any(c not in "0123456789abcdef" for c in instance):
            raise ValueError("Invalid bridge instance")
        identity = (pid, instance)
        if self.identity is not None and identity != self.identity:
            raise ValueError("Bridge identity changed during connection")
        sequence = integer(packet.get("sequence"), 1, 2**63 - 1)
        if sequence <= self.sequence:
            raise ValueError("Replayed or out-of-order state")
        stamp = integer(packet.get("stamp"), 1, 2**63 - 1)
        frequency = integer(packet.get("frequency"), 1, 10**12)
        age = qpc_now - stamp / frequency
        if not 0 <= age <= 1:
            raise ValueError("Bridge timestamp is future or older than one second")
        captured_at = monotonic_now - age
        if type(packet.get("active")) is not bool:
            raise ValueError("Missing active state")
        if not packet["active"]:
            detail = packet.get("error", "")
            if type(detail) is not str or len(detail) > 300:
                raise ValueError("Invalid bridge error detail")
            state = GameState(sequence, captured_at, 1, 1, Scene.UNKNOWN, None)
            result = Snapshot(instance, 0, pid, state, False, False, 0, 0, detail)
        else:
            phase = packet["phase"]
            phases = ("battle", "exit", "reward", "menu", "respawn", "transition", "victory", "game_over", "exited")
            if phase not in phases:
                raise ValueError("Unsupported game phase")
            encounter = integer(packet["encounter"], 1, 2**63 - 1)
            if phase not in ("battle", "exit", "reward"):
                state = GameState(sequence, captured_at, 1, 1, Scene.BLOCKED, None)
                result = Snapshot(instance, encounter, pid, state, True, False, 0, 0, phase=phase)
                self.identity, self.sequence, self.previous = identity, sequence, result
                return result
            capabilities = packet["capabilities"]
            if any(capabilities.get(k) is not True for k in
                   ("player", "enemies", "enemy_bullets", "pickups", "map", "coin_types_verified")):
                raise ValueError("Bridge has incomplete state capabilities")
            encounter = integer(packet["encounter"], 1, 2**63 - 1)
            world = packet["world"]
            tile = integer(world["tile"], 1, 256)
            width = integer(world["width"], tile, 4096)
            height = integer(world["height"], tile, 4096)
            if width % tile or height % tile:
                raise ValueError("Invalid tile map dimensions")

            def box(item, default_size=None):
                if type(item) is not dict:
                    raise ValueError("Missing entity bounds")
                # Projectiles and spawns can briefly cross the field boundary.
                x = number(item["x"], -tile * 2, width + tile * 2)
                y = number(item["y"], -tile * 2, height + tile * 2)
                w = number(item.get("width", default_size), 1, tile * 2)
                h = number(item.get("height", default_size), 1, tile * 2)
                return Box(x, y, w, h)

            flags = packet["flags"]
            if any(type(flags.get(k)) is not bool for k in ("menu", "over", "battle")):
                raise ValueError("Invalid battle flags")
            restart = integer(flags["restart"], -(2**31), 2**31 - 1)
            battle = flags["battle"] and not flags["menu"] and not flags["over"] and restart <= 0
            player = Track(0, "player", box(packet["player"]), 1.0)
            grid = packet["blocked"]
            cells = (width // tile) * (height // tile)
            if type(grid) is not list or len(grid) > cells or len(set(grid)) != len(grid):
                raise ValueError("Invalid map cells")
            obstacles = tuple(Box((integer(i, 0, cells - 1) % (width // tile)) * tile,
                                  (i // (width // tile)) * tile, tile, tile) for i in grid)
            combat_data = packet.get("combat")
            if type(combat_data) is not dict:
                raise ValueError("预测射击需要状态桥 0.4.1，请退出 SMAPI 后更新模组")
            raw_patterns = combat_data["patterns"]
            if type(raw_patterns) is not list or len(raw_patterns) != 8:
                raise ValueError("Invalid shooting patterns")
            patterns, seen_directions = [], set()
            for pattern in raw_patterns:
                direction = Direction((integer(pattern["dx"], -1, 1), integer(pattern["dy"], -1, 1)))
                if direction is Direction.STOP or direction in seen_directions:
                    raise ValueError("Duplicate or invalid shooting direction")
                seen_directions.add(direction)
                rays = pattern["rays"]
                if type(rays) is not list or not 1 <= len(rays) <= 24:
                    raise ValueError("Invalid shooting rays")
                patterns.append((direction, tuple((number(ray["ox"], -tile, tile * 2),
                                                    number(ray["oy"], -tile, tile * 2),
                                                    number(ray["vx"], -tile * 30, tile * 30),
                                                    number(ray["vy"], -tile * 30, tile * 30)) for ray in rays)))
            combat = Combat(number(combat_data["sprite_x"], -tile * 2, width + tile * 2),
                            number(combat_data["sprite_y"], -tile * 2, height + tile * 2),
                            number(combat_data["shot_wait_ms"], 0, 10000) / 1000,
                            number(combat_data["shot_interval_ms"], 20, 10000) / 1000,
                            integer(combat_data["damage"], 1, 10000),
                            number(combat_data["move_speed"], 0, tile * 30),
                            number(combat_data["diagonal_speed"], 0, tile * 30), tuple(patterns))
            shot_grid = packet["shot_blocked"]
            if type(shot_grid) is not list or len(shot_grid) > cells or len(set(shot_grid)) != len(shot_grid):
                raise ValueError("Invalid projectile blockers")
            shot_obstacles = tuple(Box((integer(i, 0, cells - 1) % (width // tile)) * tile,
                                      (i // (width // tile)) * tile, tile, tile) for i in shot_grid)
            destination, exit_direction = None, Direction.STOP
            if phase in ("exit", "reward"):
                if flags["menu"] or flags["over"] or restart > 0:
                    raise ValueError("Exit conflicts with terminal or menu flags")
                target = packet["exit"]
                destination = (number(target["x"], 0, width), number(target["y"], 0, height))
                dx, dy = integer(target["dx"], -1, 1), integer(target["dy"], -1, 1)
                exit_direction = Direction((dx, dy))
                if phase == "exit" and exit_direction is Direction.STOP:
                    raise ValueError("Exit has no verified crossing direction")
                extra = packet["transit_obstacles"]
                if type(extra) is not list or len(extra) > 33:
                    raise ValueError("Invalid merchant obstacles")
                obstacles += tuple(box(item) for item in extra)
            context = (pid, instance, encounter, width, height, obstacles)
            previous = self.previous
            dt = captured_at - previous.state.captured_at if previous else 0
            continuous = previous and (previous.pid, *previous.context) == context and 0 < dt < .4
            native = packet.get("native")
            # Optional model data must not invalidate an otherwise verified rule frame.
            if native is not None:
                from .real_observation import validate_native
                try:
                    validate_native(native)
                except (ValueError, KeyError, TypeError, OverflowError):
                    native = None
            prior_native = previous.state.native if continuous else None
            native_dt = dt
            if type(native) is dict and type(prior_native) is dict:
                current = native["scalars"]
                prior = prior_native["scalars"]
                if type(current) is not list or len(current) != 28 or type(prior) is not list or len(prior) != 28:
                    raise ValueError("Invalid native tracking clock")
                if current[2:4] == prior[2:4]:
                    native_dt = (number(current[12], 0, 1e8) - number(prior[12], 0, 1e8)) / 1000
                else:
                    native_dt = 0
            tracking = continuous and battle and previous.state.scene is Scene.BATTLE
            old = {t.identifier: t for t in previous.state.enemies} if tracking else {}

            def entities(name, kind, size):
                values = packet[name]
                if type(values) is not list or len(values) > 512:
                    raise ValueError("Entity collection exceeds limit")
                tracks, identifiers = [], set()
                for item in values:
                    identifier = integer(item["id"], -(2**31), 2**31 - 1)
                    if identifier in identifiers:
                        raise ValueError("Duplicate entity identity")
                    identifiers.add(identifier)
                    bounds = box(item, size)
                    vx = vy = 0.0
                    if kind == "bullet":
                        vx = number(item["motion_x_per_tick"], -tile * 2, tile * 2) * 60
                        vy = number(item["motion_y_per_tick"], -tile * 2, tile * 2) * 60
                    elif kind == "enemy":
                        health = integer(item.get("health", 1), 0, 100000)
                        native_kind = integer(item.get("kind", 0), -100, 100)
                        tracks.append(tracked_enemy(identifier, bounds, health, native_kind,
                                                    old.get(identifier), native_dt, tile))
                        continue
                    if kind == "coin" and integer(item["coin_value"], 0, 5) not in (1, 5):
                        continue
                    tracks.append(Track(identifier, kind, bounds, 1.0, vx, vy))
                return tuple(tracks)

            if continuous and previous.state.player is not None:
                before = previous.state.player.box.center
                vx = (player.box.center[0] - before[0]) / dt
                vy = (player.box.center[1] - before[1]) / dt
                if math.hypot(vx, vy) <= tile * 30:
                    player = Track(0, "player", player.box, 1.0, vx, vy)
            state = GameState(sequence, captured_at, width, height,
                              Scene.EXIT if destination else Scene.BATTLE if battle else Scene.BLOCKED, player,
                              entities("enemies", "enemy", tile),
                              entities("enemy_bullets", "bullet", max(2, tile / 6)), obstacles,
                              1.0 if battle or destination else 0.0, entities("pickups", "coin", tile),
                              destination, exit_direction, tile, combat, shot_obstacles, (pid, instance, encounter),
                              native=native)
            result = Snapshot(instance, encounter, pid, state, True, battle,
                              number(packet["read_ms"], 0, 1000),
                              integer(packet["own_bullet_count"], 0, 10000), phase=phase)
        self.identity, self.sequence, self.previous = identity, sequence, result
        return result


class LatestBridge:
    """Single bounded snapshot, read on one owner thread, cancellable without extra processes."""

    def __init__(self, notify=None):
        self._stop = threading.Event()
        self._notify = notify
        self._lock = threading.Lock()
        self._latest = None
        self._status = "等待 SMAPI 状态桥；请通过 SMAPI 启动游戏"
        self._thread = threading.Thread(target=self._run, name="PrairieStatePipe", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def view(self):
        with self._lock:
            return self._latest, self._status

    def _publish(self, snapshot, status):
        with self._lock:
            self._latest, self._status = snapshot, status
        if self._notify is not None:
            self._notify.set()

    def close(self):
        self._stop.set()
        self._thread.join(2)
        if self._thread.is_alive():
            raise BridgeUnavailable("State pipe reader did not close")

    def _read(self, api, handle, event, overlapped_type):
        """Wait for bytes, not a polling timer; retain native buffers until completion."""
        buffer = ctypes.create_string_buffer(65536)
        operation = overlapped_type()
        operation.hEvent = event
        received = wintypes.DWORD()
        pending = False
        if not api.ResetEvent(event):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not api.ReadFile(handle, buffer, len(buffer), None, ctypes.byref(operation)):
                code = ctypes.get_last_error()
                if code != 997:  # ERROR_IO_PENDING
                    raise ctypes.WinError(code)
                pending = True
                while True:
                    if self._stop.is_set():
                        raise BridgeUnavailable("State pipe reader is closing")
                    result = api.WaitForSingleObject(event, 50)
                    if result == 0:  # The I/O completed; no timer expiry on this path.
                        pending = False
                        break
                    if result != 258:  # WAIT_TIMEOUT only checks shutdown.
                        raise ctypes.WinError(ctypes.get_last_error())
            if not api.GetOverlappedResult(handle, ctypes.byref(operation), ctypes.byref(received), False):
                raise ctypes.WinError(ctypes.get_last_error())
            if not received.value:
                raise BridgeUnavailable("State pipe disconnected")
            return buffer.raw[:received.value]
        finally:
            if pending:
                api.CancelIoEx(handle, ctypes.byref(operation))
                # Cancellation is asynchronous. Do not free the OVERLAPPED or
                # byte buffer until the kernel has finished using them.
                api.GetOverlappedResult(handle, ctypes.byref(operation), ctypes.byref(received), True)

    def _run(self):
        handle = None
        event = None
        try:
            if os.name != "nt":
                raise BridgeUnavailable("SMAPI state transport currently requires Windows x64")
            api = ctypes.WinDLL("kernel32", use_last_error=True)
            class Overlapped(ctypes.Structure):
                _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                            ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                            ("hEvent", wintypes.HANDLE)]
            signatures = {
                "CreateFileW": ([wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                 wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE], wintypes.HANDLE),
                "GetNamedPipeServerProcessId": ([wintypes.HANDLE, ctypes.POINTER(wintypes.ULONG)], wintypes.BOOL),
                "ReadFile": ([wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                              ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(Overlapped)], wintypes.BOOL),
                "CreateEventW": ([ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
                "ResetEvent": ([wintypes.HANDLE], wintypes.BOOL),
                "WaitForSingleObject": ([wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
                "GetOverlappedResult": ([wintypes.HANDLE, ctypes.POINTER(Overlapped),
                                         ctypes.POINTER(wintypes.DWORD), wintypes.BOOL], wintypes.BOOL),
                "CancelIoEx": ([wintypes.HANDLE, ctypes.POINTER(Overlapped)], wintypes.BOOL),
                "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
                "QueryPerformanceCounter": ([ctypes.POINTER(ctypes.c_longlong)], wintypes.BOOL),
                "QueryPerformanceFrequency": ([ctypes.POINTER(ctypes.c_longlong)], wintypes.BOOL),
            }
            for name, (args, restype) in signatures.items():
                getattr(api, name).argtypes, getattr(api, name).restype = args, restype
            frequency = ctypes.c_longlong()
            if not api.QueryPerformanceFrequency(ctypes.byref(frequency)) or frequency.value <= 0:
                raise BridgeUnavailable("Windows performance clock unavailable")
            while not self._stop.is_set():
                handle = api.CreateFileW(PIPE, 0x80000000, 0, None, 3, 0x40000000, None)  # FILE_FLAG_OVERLAPPED
                if handle == ctypes.c_void_p(-1).value:
                    handle = None
                    self._publish(None, "等待 SMAPI 状态桥；请安装新版桥并通过 SMAPI 启动游戏")
                    self._stop.wait(.25)
                    continue
                try:
                    pid = wintypes.ULONG()
                    if not api.GetNamedPipeServerProcessId(handle, ctypes.byref(pid)):
                        raise ctypes.WinError(ctypes.get_last_error())
                    event = api.CreateEventW(None, True, False, None)
                    if not event:
                        raise ctypes.WinError(ctypes.get_last_error())
                    decoder, pending = Decoder(), bytearray()
                    while not self._stop.is_set():
                        pending.extend(self._read(api, handle, event, Overlapped))
                        while b"\n" in pending:
                            end = pending.index(b"\n")
                            raw = bytes(pending[:end])
                            del pending[:end + 1]
                            now = time.monotonic()
                            qpc = ctypes.c_longlong()
                            if not api.QueryPerformanceCounter(ctypes.byref(qpc)):
                                raise BridgeUnavailable("Windows performance clock unavailable")
                            # Native QPC defines the shared C#/Python source clock.
                            # Sampling monotonic first makes the converted age conservative.
                            result = decoder.decode(raw, pid.value, qpc.value / frequency.value, now)
                            self._publish(result, "状态桥异常：" + result.error if result.error else "已连接 SMAPI 只读状态桥")
                        if len(pending) > MAX_PACKET:
                            raise BridgeUnavailable("State pipe packet exceeds buffer limit")
                except (OSError, ValueError, KeyError, TypeError, BridgeUnavailable) as error:
                    self._publish(None, "状态桥不可用：" + str(error))
                    self._stop.wait(.25)
                finally:
                    if event:
                        api.CloseHandle(event)
                        event = None
                    api.CloseHandle(handle)
                    handle = None
        except Exception as error:
            self._publish(None, "状态桥读取失败：" + str(error))
        finally:
            if handle:
                api.CloseHandle(handle)
