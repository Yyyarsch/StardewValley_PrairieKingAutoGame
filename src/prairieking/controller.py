"""Only this module can send keys. No mouse, focus switching, or arbitrary text API."""

import ctypes
from ctypes import wintypes
from collections import deque
import multiprocessing
import os
import time
from queue import Empty, Full

from .windows import WindowUnavailable, GAME_EXECUTABLES, WindowsDesktop
from .safety import Conditions, Permit, SafetyGate
from .state import Action, Direction


class ActionExpired(RuntimeError):
    """A transient deadline miss; release owned keys and await a newer state."""


def keys_for(action):
    if type(action) is not Action or type(action.move) is not Direction or type(action.aim) is not Direction:
        raise ValueError("Only finite direction actions are accepted")
    if type(action.use_item) is not bool:
        raise ValueError("Only boolean item actions are accepted")
    keys = set()
    for direction, mapping in ((action.move, (("a", "d"), ("w", "s"))),
                               (action.aim, (("left", "right"), ("up", "down")))):
        dx, dy = direction.value
        for value, pair in ((dx, mapping[0]), (dy, mapping[1])):
            if value:
                keys.add(pair[0 if value < 0 else 1])
    if action.use_item:
        keys.add("space")
    return keys


class Win32Keyboard:
    SCANS = {"w": (0x11, False), "a": (0x1E, False), "s": (0x1F, False),
             "d": (0x20, False), "up": (0x48, True), "down": (0x50, True),
             "left": (0x4B, True), "right": (0x4D, True), "space": (0x39, False)}

    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("Windows input only")

        class KeyboardInput(ctypes.Structure):
            _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                        ("dwExtraInfo", wintypes.WPARAM)]

        class MouseInput(ctypes.Structure):
            # Required only to give INPUT the correct ABI size; never constructed/sent.
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                        ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("dwExtraInfo", wintypes.WPARAM)]

        class HardwareInput(ctypes.Structure):
            _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD),
                        ("wParamH", wintypes.WORD)]

        class Payload(ctypes.Union):
            _fields_ = [("ki", KeyboardInput), ("mi", MouseInput), ("hi", HardwareInput)]

        class Input(ctypes.Structure):
            _anonymous_ = ("payload",)
            _fields_ = [("type", wintypes.DWORD), ("payload", Payload)]

        self._input_type, self._keyboard_type = Input, KeyboardInput
        self._api = ctypes.WinDLL("user32", use_last_error=True)
        self._api.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int]
        self._api.SendInput.restype = wintypes.UINT
        self._source_sequence = None
        self._source_time = None
        self._deadline = None
        self.last_receipt = None
        self.receipts = deque(maxlen=16)
        self.sent_count = 0

    def begin_action(self, permit, action):
        self._source_sequence = permit.sequence
        self._source_time = permit.captured_at
        self._deadline = permit.captured_at + min(.05, action.valid_for)

    def send(self, key, down):
        if key not in self.SCANS:
            raise ValueError("Key outside game whitelist")
        now = time.monotonic()
        if down and (self._deadline is None or self._source_time is None
                     or not self._source_time <= now < self._deadline):
            raise ActionExpired("状态超过 50 毫秒，未发送新按键")
        scan, extended = self.SCANS[key]
        flags = 0x0008 | (0x0001 if extended else 0) | (0 if down else 0x0002)
        event = self._input_type(type=1)
        event.ki = self._keyboard_type(0, scan, flags, 0, 0)
        if self._api.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise RuntimeError("SendInput failed; input disabled (check desktop/integrity level)")
        self.sent_count += 1
        completed = time.monotonic()
        latency_ms = (completed - self._source_time) * 1000 if self._source_time is not None else None
        self.last_receipt = {"key": key, "down": down, "source_sequence": self._source_sequence,
                             "completed_at": completed, "latency_ms": latency_ms, "send_input_result": 1,
                             "within_deadline": not down or completed < self._deadline}
        self.receipts.append(self.last_receipt)
        if down and completed >= self._deadline:
            # The OS call may finish after the deadline despite a fresh precheck.
            # Undo the press; never count this as meeting the latency target.
            self.send(key, False)  # A failed release is fatal, not a transient miss.
            raise ActionExpired(f"按键回执耗时 {latency_ms:.2f} 毫秒，超过 50 毫秒；已释放")
        # No console I/O here: a slow IDE terminal must not delay the next key
        # in the same movement/shooting action. The parent prints worker receipts.


class KeyLatch:
    def __init__(self, backend):
        self.backend = backend
        self.held = set()
        self.sent_count = 0
        self.press_sequences = {}

    def apply(self, action):
        desired = keys_for(action)
        for key in sorted(self.held - desired):
            self.backend.send(key, False)
            self.sent_count += 1
            self.held.remove(key)
        for key in sorted(desired - self.held):
            # Include uncertain/partially failed presses in subsequent cleanup.
            self.held.add(key)
            self.backend.send(key, True)
            self.sent_count += 1
            self.press_sequences[key] = self.sent_count

    def release(self):
        errors = []
        for key in sorted(self.held.copy()):
            try:
                self.backend.send(key, False)
                self.sent_count += 1
                self.held.remove(key)
            except Exception as error:
                errors.append(error)
        if errors:
            raise RuntimeError("Could not release all managed keys") from errors[0]


class GuardedActuator:
    """Short observation leases expire even when the state provider stops sending."""

    def __init__(self, backend):
        self.latch, self.gate = KeyLatch(backend), SafetyGate()
        self.armed = False
        self.expired_count = 0
        self._expired_sequence = -1

    def step(self, action, permit, conditions, now, toggle=False):
        reason = self.gate.check(action, permit, conditions, now)
        if reason:
            self.armed = False
            self.latch.release()
            return "DISARMED: " + reason
        if permit.sequence <= self._expired_sequence:
            self.armed = False
            self.latch.release()
            return "PAUSED: 等待比超时状态更新的数据"
        if toggle:
            self.armed = not self.armed
        if not self.armed:
            self.latch.release()
            return "DISARMED: confirm yes below the gamepad"
        if hasattr(self.latch.backend, "begin_action"):
            self.latch.backend.begin_action(permit, action)
        try:
            self.latch.apply(action)
        except ActionExpired as error:
            self.armed = False
            self._expired_sequence = permit.sequence
            self.expired_count += 1
            self.latch.release()
            return "PAUSED: " + str(error)
        return "ARMED"


def run_input_worker(connection, statuses, target, client_size, input_permitted=None):
    actuator = None
    # Telemetry must never block expiry checks or process shutdown.
    statuses.cancel_join_thread()

    def report(status):
        try:
            statuses.put_nowait(status)
            return True
        except Full:
            return False

    try:
        desktop = WindowsDesktop()
        desktop.set_dpi_awareness()
        if (not desktop.bound_window_exists(target)
                or desktop.executable(target.process_id) not in GAME_EXECUTABLES):
            raise RuntimeError("Refusing input: target is not a bound Stardew Valley process")
        actuator = GuardedActuator(Win32Keyboard())
        action = permit = None
        last_sequence = -1
        last_status = None
        last_report_at = 0.0
        parent = multiprocessing.parent_process()
        while parent is not None and parent.is_alive():
            button_desired = None
            if connection.poll(0.01):
                # Bound draining so a busy producer cannot starve safety checks.
                for _ in range(32):
                    message = connection.recv()
                    if message == "close":
                        return
                    if message is None:
                        action = permit = None
                        actuator.armed = False
                        button_desired = None
                    elif (type(message) is tuple and len(message) == 3
                          and type(message[0]) is Action and type(message[1]) is Permit
                          and type(message[2]) is bool
                          and message[1].sequence > last_sequence):
                        action, permit, button_desired = message
                        last_sequence = permit.sequence
                    else:
                        action = permit = None
                        actuator.armed = False
                        button_desired = None
                    if not connection.poll():
                        break
            bound = desktop.bound_window_exists(target)
            geometry = False
            if bound:
                try:
                    box = desktop.client_box(target)
                    geometry = (box.width, box.height) == tuple(client_size)
                except WindowUnavailable:
                    pass  # Minimize/restore is recoverable; revoke the lease meanwhile.
            actual_foreground = desktop.foreground(target)
            if not bound or not actual_foreground or not geometry:
                actuator.armed = False
                actuator.latch.release()
                report("STOPPED: game focus, window identity or geometry changed")
                return
            foreground = actual_foreground and (input_permitted is None or input_permitted.is_set())
            conditions = Conditions(foreground, bound, geometry,
                                    desktop.modifiers_down())
            status = actuator.step(action, permit, conditions, time.monotonic(),
                                   toggle=button_desired is not None and actuator.armed != button_desired)
            telemetry = (status, getattr(actuator.latch.backend, "sent_count", actuator.latch.sent_count), tuple(sorted(actuator.latch.held)),
                         tuple(sorted(actuator.latch.press_sequences.items())),
                         getattr(actuator.latch.backend, "last_receipt", None),
                         tuple(getattr(actuator.latch.backend, "receipts", ())), actuator.expired_count)
            reported_at = time.monotonic()
            if telemetry != last_status or reported_at - last_report_at >= .05:
                if report(telemetry + (reported_at,)):
                    last_status = telemetry
                    last_report_at = reported_at
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        try:
            report("STOPPED: " + str(error))
        except (EOFError, OSError):
            pass
    finally:
        if actuator:
            # Retry release on errors; never synthesize keys outside the owned set.
            for _ in range(3):
                try:
                    actuator.latch.release()
                    break
                except RuntimeError:
                    time.sleep(0.01)
        connection.close()


class LiveController:
    def __init__(self, target, client_size, input_permitted=None):
        context = multiprocessing.get_context("spawn")
        child_connection, self._connection = context.Pipe(duplex=False)
        self._statuses = context.Queue(maxsize=8)
        self._process = context.Process(target=run_input_worker,
                                        args=(child_connection, self._statuses, target, client_size, input_permitted),
                                        name="PrairieKingInputWatchdog", daemon=True)
        self._status = "DISARMED: starting input watchdog"
        self.sent_count = 0
        self.held_keys = ()
        self.press_sequences = ()
        self.ack_at = 0.0
        self.last_receipt = None
        self.receipts = ()
        self.expired_count = 0
        self._process.start()
        child_connection.close()

    @property
    def status(self):
        try:
            while True:
                message = self._statuses.get_nowait()
                if isinstance(message, tuple):
                    (self._status, self.sent_count, self.held_keys, self.press_sequences,
                     self.last_receipt, self.receipts, self.expired_count, self.ack_at) = message
                else:
                    self._status = message
        except Empty:
            pass
        if not self._process.is_alive() and not self._status.startswith("STOPPED"):
            self._status = "STOPPED: input watchdog exited"
        return self._status

    def _send(self, message):
        if not self._process.is_alive():
            raise RuntimeError(self.status)
        try:
            self._connection.send(message)
        except (BrokenPipeError, EOFError, OSError) as error:
            raise RuntimeError("Input watchdog disconnected") from error

    def submit(self, action, state):
        # Action, source lease and authorization arrive atomically at the worker.
        self._send((action, Permit.from_state(state), True))

    def invalidate(self):
        if self._process.is_alive():
            self._send(None)

    def close(self):
        try:
            if self._process.is_alive():
                try:
                    self._connection.send("close")
                except (BrokenPipeError, EOFError, OSError):
                    pass
                self._process.join(2)
                if self._process.is_alive():
                    raise RuntimeError("Input watchdog has not exited; game input lease will expire independently.")
        finally:
            self._connection.close()
            self._statuses.close()
            self._statuses.join_thread()
