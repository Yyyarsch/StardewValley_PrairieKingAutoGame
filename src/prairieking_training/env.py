"""Gymnasium client for actual original-game processes. No simulator or fallback."""

import json
import math
import socket
import struct
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from prairieking.real_observation import DIRECTIONS, OBSERVATION_SIZE, bounded, encode_frame, stack_frames
from prairieking.policy import RulePolicy
from prairieking.state import Box, Combat, CombatPreference, Direction, GameState, Scene, Track

STALL_REQUESTS = 1200
EVENT_KEYS = frozenset({
    "life_lost", "kills", "damage_dealt", "stage_cleared", "coin_value", "items_picked", "items_used",
    "missed_coin_value", "missed_items", "kill_latency_sum", "seconds", "victory", "game_over", "pre_final_boss",
})

class RuleController:
    """Adapt actual native fields to the same rules used by the desktop."""

    def __init__(self, command_seconds=.05):
        self.command_seconds = command_seconds
        self.reset()

    def reset(self):
        self.policy = RulePolicy()
        self.previous = None
        self.last_reason = "waiting for original state"

    def state(self, raw):
        guide = raw.get("guidance")
        if type(guide) is not dict:
            raise ValueError("Missing original rule guidance")
        width, height = raw["width"], raw["height"]
        if width % 16 or height != width:
            raise ValueError("Unsupported original rule map")
        tile = width // 16
        now = raw["scalars"][12] / 1000
        old = {} if self.previous is None else {t.identifier: t for t in self.previous.enemies}
        dt = 0 if self.previous is None else now - self.previous.captured_at

        def value(v):
            return bounded(v, -100000, 100000)

        def cells(name):
            indices = guide[name]
            if (type(indices) is not list or len(indices) > 256 or len(set(indices)) != len(indices)
                    or any(type(i) is not int or not 0 <= i < 256 for i in indices)):
                raise ValueError("Invalid original rule collision map")
            return tuple(Box(i % 16 * tile, i // 16 * tile, tile, tile) for i in indices)

        enemies = []
        for item in raw["enemies"]:
            w, h = item["width"], item["height"]
            box = Box(item["x"] - w / 2, item["y"] - h / 2, w, h)
            vx = vy = 0.0
            prior = old.get(item["id"])
            if prior is not None and 0 < dt <= .3:
                vx, vy = (box.center[0] - prior.box.center[0]) / dt, (box.center[1] - prior.box.center[1]) / dt
                if math.hypot(vx, vy) > tile * 12:
                    vx = vy = 0.0
                elif prior.vx or prior.vy:
                    vx, vy = .5 * (vx + prior.vx), .5 * (vy + prior.vy)
            enemies.append(Track(item["id"], "enemy", box, 1, vx, vy, item["health"]))
        bullets = tuple(Track(b["id"], "bullet", Box(b["x"], b["y"], max(2, tile / 6), max(2, tile / 6)),
                              1, b["dx"] * 60, b["dy"] * 60) for b in raw["enemy_bullets"])
        coins = tuple(Track(p["id"], "coin", Box(p["x"] - tile / 2, p["y"] - tile / 2, tile, tile), 1)
                      for p in raw["pickups"] if p["value"] in (1, 5))
        profile = guide["combat"]
        patterns = []
        if type(profile["patterns"]) is not list or len(profile["patterns"]) != 8:
            raise ValueError("Missing original rule shooting profile")
        for pattern in profile["patterns"]:
            direction = Direction((pattern["dx"], pattern["dy"]))
            rays = pattern["rays"]
            if direction is Direction.STOP or not 1 <= len(rays) <= 24:
                raise ValueError("Invalid original rule shooting rays")
            patterns.append((direction, tuple(tuple(value(r[k]) for k in ("ox", "oy", "vx", "vy")) for r in rays)))
        if len({d for d, _ in patterns}) != 8:
            raise ValueError("Duplicated rule shooting directions")
        combat = Combat(value(profile["sprite_x"]), value(profile["sprite_y"]),
            bounded(profile["shot_wait_ms"], 0, 10000) / 1000,
            bounded(profile["shot_interval_ms"], 20, 10000) / 1000,
            bounded(profile["damage"], 1, 10000), bounded(profile["move_speed"], 0, tile * 30),
            bounded(profile["diagonal_speed"], 0, tile * 30), tuple(patterns))
        phase = guide["phase"]
        scene = Scene.EXIT if phase in ("exit", "reward") else Scene.BATTLE if phase == "battle" else Scene.BLOCKED
        destination, exit_direction = None, Direction.STOP
        obstacles = cells("blocked")
        if scene is Scene.EXIT:
            target = guide["exit"]
            destination = value(target["x"]), value(target["y"])
            exit_direction = Direction((target["dx"], target["dy"]))
            transit = guide["transit_obstacles"]
            if type(transit) is not list or len(transit) > 33:
                raise ValueError("Invalid original shop obstacles")
            obstacles += tuple(Box(*(value(o[k]) for k in ("x", "y", "width", "height"))) for o in transit)
        result = GameState(0, now, width, height, scene,
            Track(0, "player", Box(*raw["player"]), 1), tuple(enemies), bullets, obstacles,
            1, coins, destination, exit_direction, tile, combat, cells("shot_blocked"), ("original",), native=raw)
        self.previous = result
        return result

    def choose(self, raw, preference=CombatPreference.BALANCED):
        state = self.state(raw)
        # The game is paused between RPCs: prediction uses native game time,
        # not SSH latency or the cloud host's wall clock.
        action = self.policy.choose(state, age=0.0, command_seconds=self.command_seconds, preference=preference)
        self.last_reason = action.reason
        return np.array([DIRECTIONS.index(action.move), DIRECTIONS.index(action.aim), int(action.use_item)], dtype=np.int64), state


class OriginalConnection:
    def __init__(self, port, timeout=30):
        if type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError("Configure the original training adapter's local or SSH-forwarded port")
        self.socket = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            self.hello = self.request({"op": "hello"})
        except BaseException:
            self.socket.close()
            raise
        if (self.hello.get("protocol") != 1 or self.hello.get("origin") != "stardew-original"
                or len(self.hello.get("game_sha256", "")) != 64
                or self.hello.get("input_mode") != "native-buttons-v1"
                or self.hello.get("guidance") != "rule-policy-v1"
                or self.hello.get("event_schema") != "native-events-v2"
                or self.hello.get("stop_rule") != "before-final-boss-defeat-v1"):
            self.close()
            raise ValueError("Update PrairieKingTraining to 0.2.0; damage, stage and final-boss receipts are required")

    def receive(self, size):
        pieces = bytearray()
        while len(pieces) < size:
            piece = self.socket.recv(size - len(pieces))
            if not piece:
                raise ConnectionError("Original game disconnected; training stopped without a substitute environment")
            pieces.extend(piece)
        return bytes(pieces)

    def request(self, document):
        raw = json.dumps(document, separators=(",", ":")).encode("utf-8")
        self.socket.sendall(struct.pack("<I", len(raw)) + raw)
        size = struct.unpack("<I", self.receive(4))[0]
        if not 2 <= size <= 1048576:
            raise ValueError("Invalid original-game response size")
        result = json.loads(self.receive(size))
        if type(result) is not dict:
            raise RuntimeError("Original adapter returned an invalid response")
        if "error" in result:
            raise RuntimeError("Original adapter: " + str(result.get("error", "invalid response")))
        return result

    def close(self):
        self.socket.close()


def validate_events(events):
    if (type(events) is not dict or events.keys() != EVENT_KEYS
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in events.values())):
        raise ValueError("Incomplete original-engine event report")
    if any(events[key] % 1 for key in ("damage_dealt", "stage_cleared")):
        raise ValueError("Native damage and stage receipts must be nonnegative integers")


def input_receipt(packet, action, ticks):
    """Validate original-engine readback; these counters do not affect reward."""
    receipt = packet.get("input")
    if type(receipt) is not dict or receipt.get("action") != [int(v) for v in action]:
        raise ValueError("Original action receipt is missing or belongs to another action")
    for key in ("input_ticks", "move_ticks", "aim_ticks", "moved_ticks", "shots_observed"):
        maximum = ticks * 512 if key == "shots_observed" else ticks
        if type(receipt.get(key)) is not int or not 0 <= receipt[key] <= maximum:
            raise ValueError("Invalid original input counter: " + key)
    for key in ("before", "after"):
        point = receipt.get(key)
        if (type(point) is not list or len(point) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)):
            raise ValueError("Invalid original position readback")
    return receipt


class NavigationProgress:
    """Bounded native progress evidence; elapsed requests alone are not a stall."""

    def __init__(self, raw):
        self.key = None
        self.cells, self.closest = set(), {}
        self.idle_steps = 0
        self.observe(raw, raw, {})

    def observe(self, before, raw, events):
        scalars, old_scalars = raw["scalars"], before["scalars"]
        phase = raw["guidance"]["phase"]
        key = (*scalars[2:4], phase)
        advanced = key != self.key
        if advanced:
            self.key = key
            self.cells.clear()
            self.closest.clear()
        x, y, w, h = raw["player"]
        x, y = x + w / 2, y + h / 2
        tile = raw["width"] / 16
        cell = tuple(max(0, min(15, int(v // tile))) for v in (x, y))
        advanced |= cell not in self.cells
        self.cells.add(cell)
        advanced |= any(value > 0 for name, value in events.items() if name not in ("seconds", "kill_latency_sum"))
        advanced |= (scalars[:2] != old_scalars[:2]
                     or scalars[7:10] != old_scalars[7:10]
                     or raw["held_item"] != before["held_item"])
        advanced |= 0 <= scalars[11] < old_scalars[11]  # Native respawn countdown.
        if phase == "battle":
            advanced |= 0 <= scalars[4] < old_scalars[4]  # Native wave countdown.
        old_health = {e["id"]: e["health"] for e in before["enemies"]}
        advanced |= any(e["health"] < old_health.get(e["id"], e["health"]) for e in raw["enemies"])
        for name in ("pickups", "store"):
            advanced |= {(e["id"], e["kind"]) for e in raw[name]} != {
                (e["id"], e["kind"]) for e in before[name]}
        goals = {(name, e["id"], e["x"], e["y"])
                 for name in ("pickups", "store") for e in raw[name]}
        destination = raw["guidance"].get("exit")
        if destination is not None:
            goals.add(("exit", None, destination["x"], destination["y"]))
        closest = {}
        for goal in goals:
            _, _, gx, gy = goal
            distance = math.hypot(x - gx, y - gy)
            previous = self.closest.get(goal, math.inf)
            advanced |= distance < previous - .5
            closest[goal] = min(previous, distance)
        self.closest = closest  # Only currently present, bounded native goals.
        self.idle_steps = 0 if advanced else self.idle_steps + 1


class NavigationStalled(RuntimeError):
    """The original game remains active but navigation made no progress."""


class OriginalGameEnv(gym.Env):
    metadata = {"render_modes": []}  # Original game owns its actual window/graphics.

    def __init__(self, settings, weights, index=0, check_resources=None):
        super().__init__()
        self.settings, self.weights = settings, weights
        self.check_resources = check_resources
        self.connection = OriginalConnection(settings["ports"][index], settings["timeout"])
        self.sequence = -1
        self.finished = True
        self.episode_limit = None
        self.episodes_started = 0
        self.parked = False
        self.navigation_stalled = False
        self.battle_progress = None
        self.levels = set()
        self.progression = RuleController(settings["action_repeat"] / 60)
        self.action_space = spaces.Discrete(len(CombatPreference))
        self.observation_space = spaces.Box(-1, 1, shape=(OBSERVATION_SIZE,), dtype=np.float32)

    def read(self, packet):
        if (packet.get("protocol") != 1 or packet.get("origin") != "stardew-original"
                or packet.get("instance") != self.connection.hello["instance"]
                or type(packet.get("sequence")) is not int or packet["sequence"] <= self.sequence
                or type(packet.get("terminated")) is not bool):
            raise ValueError("Original-game identity, ordering or terminal state mismatch")
        self.sequence = packet["sequence"]
        frame = encode_frame(packet["state"])
        if type(packet["state"].get("guidance")) is not dict:
            raise ValueError("Original rule profile is missing")
        self.raw = packet["state"]
        self.levels.add((int(self.raw["scalars"][2]), int(self.raw["scalars"][3])))
        if len(self.levels) > 256:
            raise ValueError("Original level history exceeds its bound")
        return frame

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Real resets always start a new original game")
        if (not self.navigation_stalled and self.episode_limit is not None
                and self.episodes_started >= self.episode_limit):
            if not self.finished:
                raise RuntimeError("Cannot reset a live game to end the training session")
            self.parked = True
            return stack_frames(self.frame), {"session_padding": True}
        self.levels = set()
        self.room_key = None
        self.room_elapsed_seconds = 0.0
        self.last_shop_reason = None
        internal_seed = int(self.np_random.integers(0, 2**31))
        packet = self.connection.request({"op": "reset", "seed": internal_seed})
        validate_events(packet.get("events"))
        self.frame = self.read(packet)
        self.progression.reset()
        if not self.navigation_stalled:
            self.episodes_started += 1
        self.navigation_stalled = False
        self.battle_progress = None
        self.steps, self.finished, self.total_reward = 0, False, 0.0
        self.episode_events = dict.fromkeys(EVENT_KEYS, 0)
        self.episode_reward_terms = dict.fromkeys(self.weights, 0.0)
        return stack_frames(self.frame), {"origin": "stardew-original", "scenario_seed": internal_seed}

    def set_episode_limit(self, episodes):
        if self.episodes_started or type(episodes) is not int or not 1 <= episodes <= 20:
            raise ValueError("Configure session episode count before its first reset")
        self.episode_limit = episodes

    def allow_next_episode(self):
        """Release the terminal pause only after the trainer saved its update."""
        if not self.finished or not self.parked or self.episode_limit != self.episodes_started:
            raise RuntimeError("Save the completed episode before requesting its next reset")
        self.episode_limit += 1
        self.parked = False

    def time_cost_units(self, before, seconds):
        """Integrate a bounded increasing per-room cost in native game time."""
        key = tuple(before["scalars"][2:4])
        if getattr(self, "room_key", None) != key:
            self.room_key, self.room_elapsed_seconds = key, 0.0
        if before["guidance"]["phase"] not in ("battle", "exit", "reward"):
            return 0.0  # Waiting for a forced animation cannot speed up a room.
        scale = self.settings["time_cost_scale_seconds"]
        maximum = self.settings["time_cost_max_multiplier"]
        cap = scale * (maximum - 1)

        def integral(t):
            rising = min(t, cap)
            return rising + rising * rising / (2 * scale) + max(0, t - cap) * maximum

        start = self.room_elapsed_seconds
        self.room_elapsed_seconds += seconds
        return integral(self.room_elapsed_seconds) - integral(start)

    def _raise_stall(self, progress, position, reason):
        self.navigation_stalled = True
        raise NavigationStalled(
            f"Original progression stalled: no native progress for {progress.idle_steps} requests; "
            f"phase={self.raw['guidance']['phase']}; level={self.raw['scalars'][2:4]}; "
            f"position={position}; reason={reason}")

    def _step_original(self, action):
        ticks = self.settings["action_repeat"]
        packet = self.connection.request({"op": "step", "action": action.tolist(), "ticks": ticks})
        validate_events(packet.get("events"))
        frame = self.read(packet)
        return packet, frame, input_receipt(packet, action, ticks)

    def step(self, preference):
        if self.parked:
            # Finish the PPO buffer without advancing/resetting the native game.
            # These rows are removed from the buffer before optimization.
            return stack_frames(self.frame), 0.0, True, False, {"session_padding": True}
        if self.finished or self.navigation_stalled:
            raise RuntimeError("Original episode ended; reset is required")
        if isinstance(preference, bool) or not isinstance(preference, (int, np.integer)):
            raise ValueError("Expected a rule preference index")
        preference = CombatPreference(preference)
        before = self.raw
        action, _ = self.progression.choose(before, preference)
        rule_reason = self.progression.last_reason
        packet, frame, receipt = self._step_original(action)
        events = dict(packet["events"])
        if (not packet["terminated"] and before["guidance"]["phase"] == "battle"
                and self.raw["guidance"]["phase"] == "battle"):
            if self.battle_progress is None:
                self.battle_progress = NavigationProgress(before)
            self.battle_progress.observe(before, self.raw, events)
            if self.battle_progress.idle_steps >= STALL_REQUESTS:
                self._raise_stall(self.battle_progress, receipt["after"], rule_reason)
        else:
            self.battle_progress = None
        time_units = self.time_cost_units(before, events["seconds"])
        navigation_steps = 0
        progress = None
        last_navigation_log = time.monotonic()
        # The same rules control exits and transitions with balanced priorities.
        while not packet["terminated"] and self.raw["guidance"]["phase"] != "battle":
            if progress is None:
                progress = NavigationProgress(self.raw)
            if self.check_resources is not None:
                self.check_resources()
            navigation, _ = self.progression.choose(self.raw)
            shop_reason = self.progression.last_reason
            if type(shop_reason) is str and shop_reason.startswith("shop ") and shop_reason != getattr(self, "last_shop_reason", None):
                print(f"[RL shop] {shop_reason}", flush=True)
                self.last_shop_reason = shop_reason
            before = self.raw
            packet, frame, navigation_input = self._step_original(navigation)
            time_units += self.time_cost_units(before, packet["events"]["seconds"])
            for key in events:
                events[key] += packet["events"][key]
            navigation_steps += 1
            progress.observe(before, self.raw, packet["events"])
            waiting = not packet["terminated"] and self.raw["guidance"]["phase"] != "battle"
            stalled = waiting and progress.idle_steps >= STALL_REQUESTS
            if time.monotonic() - last_navigation_log >= 5 or stalled:
                detail = {"phase": self.raw["guidance"]["phase"], "level": self.raw["scalars"][2:4],
                          "native_requests": navigation_steps, "no_progress_requests": progress.idle_steps,
                          "position": navigation_input["after"], "destination": self.raw["guidance"].get("exit"),
                          "action": navigation.tolist(), "reason": self.progression.last_reason,
                          "moved_ticks": navigation_input["moved_ticks"],
                          "pickups": [{k: p[k] for k in ("kind", "x", "y", "remaining_ms")}
                                      for p in self.raw["pickups"][:3]]}
                print(f"[RL navigation] {detail}", flush=True)
                last_navigation_log = time.monotonic()
            if stalled:
                if (detail["phase"] == "exit" and self.raw["scalars"][17]
                        and self.progression.policy.shop.skip_stalled_purchase()):
                    print("[RL shop] No progress toward the selected upgrade; follow the verified exit", flush=True)
                    progress = NavigationProgress(self.raw)
                    continue
                self._raise_stall(progress, detail["position"], detail["reason"])
        observation = stack_frames(frame, None if navigation_steps else self.frame)
        self.frame = frame
        self.steps += 1
        terms = {key: weight * events[key] for key, weight in self.weights.items()}
        terms["seconds"] = self.weights["seconds"] * time_units
        reward = float(sum(terms.values()))
        self.total_reward += reward
        for key, value in terms.items():
            self.episode_reward_terms[key] += value
        for key, value in events.items():
            self.episode_events[key] += value
        terminated = packet["terminated"]
        reason = packet.get("terminal_reason")
        if terminated and reason not in ("game_over", "before_final_boss_defeat"):
            raise RuntimeError("Unexpected original ending; final-boss stop guard must be checked")
        truncated = False
        self.finished = terminated or truncated
        info = {**events, "reward_terms": terms, "origin": "stardew-original", "input": receipt,
                "preference": preference.name, "rule_reason": rule_reason,
                "navigation_steps": navigation_steps, "terminal_reason": reason,
                "room_elapsed_seconds": self.room_elapsed_seconds,
                "level": list(max(self.levels))}
        if self.finished:
            drops = self.episode_events["items_picked"] + self.episode_events["missed_items"]
            info["episode"] = {"r": self.total_reward, "l": self.steps,
                               "reward_terms": self.episode_reward_terms.copy(),
                               "time_limit": False, "terminal_reason": reason, "levels": sorted(self.levels),
                               "item_pickup_rate": self.episode_events["items_picked"] / drops if drops else None,
                               **self.episode_events}
        return observation, reward, terminated, truncated, info

    def close(self):
        self.connection.close()
