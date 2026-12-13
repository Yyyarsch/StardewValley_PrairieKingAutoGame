"""Automatic observation; keyboard output exists only after explicit takeover."""

from dataclasses import dataclass, replace
import multiprocessing
import sys
from queue import Empty, Queue
import threading
import time
import traceback

from .bridge import LatestBridge
from .windows import WindowUnavailable, WindowsDesktop
from .controller import LiveController
from .model_policy import PolicyUnavailable, desktop_policy
from .policy import RulePolicy
from .state import Scene


MAX_FRAME_AGE = .05
MAX_OFFER_AGE = .25


@dataclass(frozen=True)
class PanelState:
    mode: str = ""
    input_keys: tuple = ()
    input_presses: tuple = ()
    input_ack_at: float = 0.0
    input_epoch: int = 0
    suspected: bool = False
    ready: bool = False
    controlling: bool = False
    offer_id: int = 0
    frame_age_ms: float = 0.0
    state_ms: float = 0.0
    state_parts: str = ""
    status: str = "等待 SMAPI 游戏状态"
    error: str = ""
    done: bool = False


class DesktopSession:
    def __init__(self, initial_policy=None):
        self.initial_policy = initial_policy
        self.stop = threading.Event()
        self.finished = threading.Event()
        self.wake = threading.Event()
        self.control_gate = multiprocessing.get_context("spawn").Event()
        self.commands = Queue()
        self._lock = threading.Lock()
        self._view = PanelState()
        self._interacting = False
        self._revision = 0
        self._reported_status = None
        self._reported_at = 0.0
        self.thread = threading.Thread(target=self._run, name="PrairieObservation", daemon=True)

    def model_info(self):
        policy, description = self.initial_policy
        current = self.view().mode
        version = policy.document["engine"]["game_version"] if hasattr(policy, "document") else ""
        return ("" if current and current != description else version, current or description)

    def start(self):
        self.thread.start()
        return self

    def command(self, name, value=None):
        if name not in ("takeover", "resume", "cancel", "request", "stop"):
            raise ValueError("Unknown product command")
        with self._lock:
            self._revision += 1
            self.control_gate.clear()
            if name in ("takeover", "resume"):
                self._interacting = False
            if name == "stop":
                self.stop.set()
            else:
                self.commands.put((name, value))
            self.wake.set()

    def set_interaction(self, blocked):
        with self._lock:
            self._interacting = blocked
            self._revision += 1
            self.control_gate.clear()
            self.wake.set()

    def view(self):
        with self._lock:
            return self._view

    def _publish(self, force_report=False, **values):
        with self._lock:
            self._view = replace(self._view, **values)
        status = values.get("status")
        now = time.monotonic()
        if (status and (force_report or (status != self._reported_status and now - self._reported_at >= 1))
                and sys.stdout is not None):
            # Diagnostic text stays in the existing console; no file or screen
            # capture is written, and no developer controls appear in the UI.
            try:
                timing = f"（状态读取 {self._view.state_ms:.2f} 毫秒）" if self._view.state_ms else ""
                timing += self._view.state_parts
                print("[草原之王] " + status + timing, flush=True)
            except (OSError, UnicodeError):
                pass
            self._reported_status, self._reported_at = status, now

    def _report_failure(self, error):
        """Keep the original exception visible without writing a log file."""
        self.control_gate.clear()
        summary = f"{type(error).__name__}: {error}"
        previous = self.view().error
        self._publish(error=(previous + "；" + summary if previous else summary),
                      status="观察异常，已停止按键输出：" + summary, force_report=True)
        stream = sys.stderr if sys.stderr is not None else sys.stdout
        if stream is not None:
            try:
                traceback.print_exception(type(error), error, error.__traceback__, file=stream)
                stream.flush()
            except (OSError, UnicodeError):
                pass

    def _run(self):
        source = controller = None
        controller_context = None
        context = offered = approved = declined = None
        authorized = False
        approved_after = 0.0
        offer_id = serial = epoch = 0
        last_packet = None
        last_submitted = -1
        last_receipt_at = 0.0
        reported_keys = set()
        reported_expiries = 0
        awaiting_recovery = False
        reported_bridge_error = ""
        movement_origin = None
        firing_origin = None
        movement_proven = firing_proven = False

        def feedback():
            nonlocal last_receipt_at, movement_origin, firing_origin
            if controller is None:
                return
            controller.status  # Only worker receipts may light up buttons.
            self._publish(input_keys=controller.held_keys, input_presses=controller.press_sequences,
                          input_ack_at=controller.ack_at, input_epoch=epoch)
            for receipt in controller.receipts:
                if receipt["completed_at"] <= last_receipt_at:
                    continue
                last_receipt_at = receipt["completed_at"]
                if (receipt["down"] and receipt["send_input_result"] == 1
                        and receipt.get("within_deadline", True)):
                    key = receipt["key"]
                    if key not in reported_keys:
                        reported_keys.add(key)
                        self._publish(status=f"SendInput 返回 1：{key} 按下；状态序号 {receipt['source_sequence']}；"
                                      f"采集到成功注入 {receipt['latency_ms']:.2f} 毫秒", force_report=True)
                    baseline = history.get(receipt["source_sequence"])
                    if baseline:
                        if key in ("w", "a", "s", "d") and not movement_proven and movement_origin is None:
                            movement_origin = (baseline, receipt["completed_at"])
                        if key in ("up", "down", "left", "right") and not firing_proven and firing_origin is None:
                            firing_origin = (baseline, receipt["completed_at"])

        def pause():
            self.control_gate.clear()
            if controller is not None:
                controller.invalidate()
            self._publish(controlling=False, input_keys=(), input_presses=(), input_ack_at=0.0)

        def suspend():
            nonlocal controller, controller_context, last_submitted
            self.control_gate.clear()
            if controller is not None:
                previous, controller = controller, None
                previous.close()
            controller_context, last_submitted = None, -1
            self._publish(controlling=False, input_keys=(), input_presses=(), input_ack_at=0.0)

        def revoke(reason):
            nonlocal controller, authorized, approved, approved_after, last_submitted
            self.control_gate.clear()
            if authorized or controller is not None:
                self._publish(status="已解除接管：" + reason, force_report=True)
            authorized, approved, approved_after, last_submitted = False, None, 0.0, -1
            suspend()

        history = {}
        try:
            desktop = WindowsDesktop()
            desktop.set_dpi_awareness()
            self._publish(status="状态桥 v8.2 / 协议 3；模型推理扩展需要模组 0.4.2", force_report=True)
            policy, policy_description = self.initial_policy or desktop_policy()
            self._publish(mode=policy_description, status=policy_description, force_report=True)
            source = LatestBridge(notify=self.wake).start()
            while not self.stop.is_set():
                self.wake.clear()
                while True:
                    try:
                        name, value = self.commands.get_nowait()
                    except Empty:
                        break
                    if name == "cancel":
                        declined = context
                        revoke("用户选择 no 或取消")
                        offer_id = 0
                        self._publish(offer_id=0)
                    elif name == "request" and not authorized:
                        declined = None
                        if context is not None and self.view().ready:
                            serial += 1
                            offer_id, offered = serial, context
                            self._publish(offer_id=offer_id)
                    elif name == "resume" and not authorized:
                        declined = None
                        if context is not None and self.view().ready:
                            approved, authorized, approved_after = context, True, time.monotonic()
                            offer_id = 0
                            self._publish(offer_id=0, status="已收到继续接管，等待确认后的新状态；尚未发送按键", force_report=True)
                    elif (name == "takeover" and type(value) is int and value == offer_id
                          and offer_id and offered == context and self.view().ready):
                        approved, authorized, approved_after = offered, True, time.monotonic()
                        offer_id = 0
                        self._publish(offer_id=0, status="已收到 yes，等待确认后的新状态；尚未发送按键", force_report=True)
                if self.stop.is_set():
                    break
                feedback()
                with self._lock:
                    revision, interacting = self._revision, self._interacting
                snapshot, bridge_status = source.view()
                target = desktop.foreground_game_window()
                if target is None:
                    suspend()
                    offered = None
                    offer_id = 0
                    self._publish(ready=False, suspected=False, offer_id=0,
                                  status=desktop.discovery_status)
                    self.wake.wait(.02)
                    continue
                if snapshot is None or snapshot.pid != target.process_id:
                    suspend()
                    offered = None
                    offer_id = 0
                    self._publish(ready=False, suspected=False, offer_id=0,
                                  status=bridge_status if snapshot is None else "状态桥不属于当前星露谷进程，未输出按键")
                    self.wake.wait(.02)
                    continue
                if snapshot.error:
                    suspend()
                    offered = None
                    offer_id = 0
                    self._publish(ready=False, suspected=False, offer_id=0,
                                  status="状态桥异常：" + snapshot.error,
                                  force_report=snapshot.error != reported_bridge_error)
                    reported_bridge_error = snapshot.error
                    self.wake.wait(.05)
                    continue
                reported_bridge_error = ""
                state = snapshot.state
                age = time.monotonic() - state.captured_at
                if not 0 <= age <= MAX_OFFER_AGE:
                    pause()
                    self._publish(ready=False, status="状态已过期，等待新状态；未使用旧状态输出按键")
                    self.wake.wait(.004)
                    continue
                if not snapshot.active:
                    revoke("已退出草原之王，本局授权结束")
                    context = offered = None
                    offer_id = 0
                    self._publish(ready=False, suspected=False, offer_id=0,
                                  status="状态桥已连接，等待草原之王正式战斗")
                    self.wake.wait(.01)
                    continue
                current = snapshot.run_key
                if current != context:
                    revoke("已进入另一局草原之王")
                    history.clear()
                    context, offered, offer_id = current, None, 0
                    movement_origin = firing_origin = None
                    movement_proven = firing_proven = False
                    self._publish(offer_id=0)
                if snapshot.finished or snapshot.phase == "menu":
                    revoke("本局已结束" if snapshot.finished else "返回小游戏菜单")
                    declined = context if snapshot.finished else declined
                    offered, offer_id = None, 0
                    self._publish(ready=False, suspected=False, offer_id=0,
                                  status="本局已结束，已停止按键" if snapshot.finished else "等待开始草原之王")
                    self.wake.wait(.05)
                    continue
                if state.scene not in (Scene.BATTLE, Scene.EXIT):
                    pause()
                    self._publish(ready=False, suspected=False, offer_id=0,
                                  status="本局授权保留，等待滚屏、商人或复活结束" if authorized else "等待可控制的游戏阶段")
                    offer_id = 0
                    self.wake.wait(.05)
                    continue
                try:
                    client = desktop.client_box(target)
                except WindowUnavailable:
                    suspend()
                    self.wake.wait(.02)
                    continue
                binding = (target.handle, target.process_id, client.width, client.height)
                if controller is not None and binding != controller_context:
                    suspend()
                self._publish(ready=True, suspected=True, frame_age_ms=age * 1000,
                              state_ms=snapshot.read_ms,
                              state_parts=f" [阶段 {snapshot.phase} / 传输至处理 {age * 1000:.2f} 毫秒 / 敌人 {len(state.enemies)} / 金币 {len(state.coins)}]")
                identity = (snapshot.instance, state.sequence)
                if identity != last_packet:
                    last_packet = identity
                    history[state.sequence] = snapshot
                    if len(history) > 32:
                        del history[next(iter(history))]
                    if movement_origin and not movement_proven:
                        baseline, sent_at = movement_origin
                        before = baseline.state.player.box.center
                        after = state.player.box.center
                        if state.captured_at >= sent_at and before != after:
                            movement_proven = True
                            self._publish(status=f"桥回读：角色位置已变化 {before} → {after}（按键发送后的游戏状态）", force_report=True)
                    if firing_origin and not firing_proven:
                        baseline, sent_at = firing_origin
                        if (state.captured_at >= sent_at
                                and snapshot.own_bullet_count > baseline.own_bullet_count):
                            firing_proven = True
                            self._publish(status="桥回读：玩家子弹数量增加（方向键发送后的游戏状态）", force_report=True)
                if not authorized:
                    if declined != context and not offer_id:
                        serial += 1
                        offer_id, offered = serial, context
                        self._publish(offer_id=offer_id, status="已读取正式战斗，等待确认接管", force_report=True)
                    self.wake.wait(.01)
                    continue
                if interacting:
                    pause()
                    self.wake.wait(.05)
                    continue
                if approved != context:
                    revoke("确认的小游戏局次已变化")
                    continue
                if state.captured_at < approved_after or not 0 <= age < MAX_FRAME_AGE:
                    pause()
                    self._publish(status="已确认接管，等待 50 毫秒内的新状态")
                    self.wake.wait(.05)
                    continue
                if controller is None:
                    # Only this run's yes and a fresh controllable state allow a worker.
                    controller = LiveController(target, (client.width, client.height), self.control_gate)
                    controller_context = binding
                    epoch += 1
                    last_receipt_at = 0.0
                    reported_keys.clear()
                    reported_expiries = 0
                    awaiting_recovery = False
                    self._publish(status="正在启动按键进程；启动后只处理最新状态", force_report=True)
                    continue  # Never reuse a state across process startup.
                status = controller.status
                if status.startswith("STOPPED"):
                    if "focus, window identity or geometry changed" in status:
                        suspend()
                        self._publish(status="窗口条件变化，已释放按键；本局授权保留")
                        continue
                    revoke(status)
                    declined = context
                    self._publish(status=status, force_report=True)
                    continue
                if "starting input watchdog" in status:
                    self.wake.wait(.05)
                    continue
                misses = getattr(controller, "expired_count", 0)
                if misses > reported_expiries:
                    reported_expiries = misses
                    awaiting_recovery = True
                    self._publish(status=f"按键超时暂停（累计 {misses} 次）：已释放，保留 yes，等待新状态", force_report=True)
                if awaiting_recovery and status == "ARMED":
                    awaiting_recovery = False
                    self._publish(status="已收到更新状态并恢复接管，无需再次点击 yes", force_report=True)
                if state.sequence == last_submitted:
                    self.wake.wait(.05)
                    continue
                try:
                    action = replace(policy.choose(state), valid_for=MAX_FRAME_AGE)
                except PolicyUnavailable as error:
                    pause()
                    policy = RulePolicy()
                    policy_description = f"{error}，已切换纯规则模式"
                    self._publish(mode=policy_description, status=policy_description, force_report=True)
                    self.wake.wait(.05)
                    continue
                with self._lock:
                    valid = (revision == self._revision and not self._interacting
                             and self.commands.empty() and not self.stop.is_set()
                             and 0 <= time.monotonic() - state.captured_at < MAX_FRAME_AGE)
                    if valid:
                        self.control_gate.set()
                        controller.submit(action, state)
                        last_submitted = state.sequence
                if not valid:
                    pause()
                    continue
                sent = controller.sent_count
                self._publish(controlling=status == "ARMED", force_report=time.monotonic() - self._reported_at >= 1,
                              status=(f"正在接管，Windows 已成功接收 {sent} 次按下/释放事件；{policy_description}" if sent
                                      else "已提交最新动作，等待 Windows 成功发送回执"))
                self.wake.wait(.05)
        except Exception as error:
            self._report_failure(error)
        finally:
            self.control_gate.clear()
            for resource in (controller, source):
                if resource is not None:
                    try:
                        resource.close()
                    except Exception as error:
                        self._report_failure(error)
            self._publish(ready=False, controlling=False, offer_id=0, input_keys=(),
                          input_presses=(), input_ack_at=0, done=True)
            self.finished.set()
