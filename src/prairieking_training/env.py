"""Gymnasium client for actual original-game processes. No simulator or fallback."""

from collections import Counter, deque
import json
import math
import socket
import struct
import sys
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from prairieking.real_observation import (BOSS_WAVES, DIRECTIONS, OBSERVATION_SIZE, RESIDUAL_SIZE,
    WallClock, bounded, encode_observation, pressure_features, validate_native)
from prairieking.policy import RulePolicy, stationary_contact
from prairieking.state import Box, Combat, Direction, GameState, Scene, TacticalAction, TacticalContext, Track, tracked_velocity

STALL_REQUESTS = 1200
DEATH_CATEGORIES = ("route_blunder", "freeze_or_item", "corner_trap", "center_overwhelmed")
TRACE_ANCHORS = (3000, 2000, 1500, 1000, 600, 300, 150, 50)
BUTTONS = ("0", "U", "D", "L", "R", "UL", "UR", "DL", "DR")
EVENT_KEYS = frozenset({
    "life_lost", "kills", "damage_dealt", "stage_cleared", "coin_value", "items_picked", "items_used",
    "missed_coin_value", "missed_items", "kill_latency_sum", "seconds", "victory", "game_over", "pre_final_boss",
})
OUTCOME_TERMS = ("life_lost", "first_life_lost_penalty", "game_over", "pre_final_boss", "victory", "deathless_bonus",
                 "stage_deathless_bonus", "stage_loot_bonus", "stage_speed_bonus", "stage_dps_bonus", "clear_polish_bonus")

class RuleController:
    """Adapt actual native fields to the same rules used by the desktop."""

    def __init__(self, command_seconds=.05, *, params=None, dps_aim=False, residual=False):
        self.residual = residual
        self.dps_aim = dps_aim
        self.params = params
        self.command_seconds = command_seconds
        self.reset()

    def reset(self):
        self.policy = RulePolicy(params=self.params)
        self.previous = None
        self.last_aim_target_id = None
        self.last_reason = "waiting for original state"

    def state(self, raw):
        validate_native(raw)
        guide = raw.get("guidance")
        if type(guide) is not dict:
            raise ValueError("Missing original rule guidance")
        width, height = raw["width"], raw["height"]
        if width % 16 or height != width:
            raise ValueError("Unsupported original rule map")
        tile = width // 16
        now = raw["scalars"][12] / 1000
        phase = guide["phase"]
        continuous = (phase == "battle" and self.previous is not None and self.previous.scene is Scene.BATTLE
                      and self.previous.native["scalars"][2:4] == raw["scalars"][2:4])
        old = {t.identifier: t for t in self.previous.enemies} if continuous else {}
        dt = (raw["scalars"][12] - self.previous.native["scalars"][12]) / 1000 if continuous else 0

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
            # Native Rectangle.Center uses integer division for odd widths.
            box = Box(item["x"] - w // 2, item["y"] - h // 2, w, h)
            vx, vy = tracked_velocity(box, old.get(item["id"]), dt, tile)
            enemies.append(Track(item["id"], "enemy", box, 1, vx, vy, item["health"], item["kind"]))
        bullets = tuple(Track(b["id"], "bullet", Box(b["x"], b["y"], max(2, tile / 4), max(2, tile / 4)),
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
        if phase not in ("battle", "exit", "reward", "shop", "transition", "respawn", "menu",
                         "victory", "game_over", "exited"):
            raise ValueError("Invalid rule guidance phase")
        scene = Scene.BATTLE if phase == "battle" else Scene.BLOCKED
        destination, exit_direction = None, Direction.STOP
        obstacles = cells("blocked")
        target = guide["exit"]
        if phase in ("exit", "reward", "shop") and target is not None:
            scene = Scene.EXIT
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

    def plan(self, state):
        # The game is paused between RPCs: prediction uses native game time,
        # not SSH latency or the cloud host's wall clock.
        options = {"residual": True} if self.residual else {}
        return self.policy.plan(state, age=0.0, command_seconds=self.command_seconds, **options)

    def choose(self, decision, tactic=TacticalAction.BALANCED):
        if self.residual:
            action = self.policy.residual_action(self.previous, decision, tactic,
                                                 command_seconds=self.command_seconds, dps_aim=self.dps_aim)
        elif self.dps_aim:
            action = self.policy.tactical_action(self.previous, decision, tactic, command_seconds=self.command_seconds)
        else:
            action = decision.action_for(tactic)
        self.last_reason = action.reason
        self.last_aim_target_id = action.aim_target_id
        return [DIRECTIONS.index(action.move), DIRECTIONS.index(action.aim), int(action.use_item)]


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
    if any(events[key] % 1 for key in ("damage_dealt", "stage_cleared", "life_lost")):
        raise ValueError("Native damage, stage and life loss receipts must be nonnegative integers")


def input_receipt(packet, action, ticks):
    """Validate original-engine readback before using observed shots in stage scoring."""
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


def _likely_cause(state):
    """Infer from the last visible boxes. The adapter only confirms the loss."""
    player = state.player.box
    x, y = player.center

    def closest(tracks):
        best = math.inf, math.inf, None
        for track in tracks:
            box = track.box
            tx, ty = box.center
            gap = math.hypot(max(0, abs(tx - x) - (player.width + box.width) / 2),
                             max(0, abs(ty - y) - (player.height + box.height) / 2))
            ttc = stationary_contact(player, track, .12)
            if (ttc, gap) < best[:2]:
                best = ttc, gap, track
        return best

    bullet_ttc, bullet_gap, _ = closest(state.bullets)
    enemy_ttc, enemy_gap, enemy = closest(state.enemies)
    enemy_cause = f"enemy_{int(enemy.native_kind)}" if enemy else "unknown"
    # A missing prediction is infinity, never an equal-time impact.
    if (bullet_ttc <= .12 or bullet_gap <= 24) and (
            bullet_ttc <= min(.12, enemy_ttc) or bullet_gap <= enemy_gap):
        return "bullet"
    if enemy_ttc <= .12 or enemy_gap <= 24:
        return enemy_cause
    if min(bullet_gap, enemy_gap) <= 80:
        return "bullet" if bullet_gap <= enemy_gap else enemy_cause
    return "unknown"


def _edge(state):
    x, y = state.player.box.center
    return min(x, y, state.width - x, state.height - y)


def _routing(reason):
    return "route around" in reason or "recovery" in reason


def _loss_category(window, recent, edge, wall_ms, now, routed, missed_item):
    """Ordered diagnostic heuristics. Mark spatial fallbacks when history is inconclusive."""
    if recent:
        reversal = window[-1]["reverse_ms" if routed else "route_reverse_ms"]
        if (now - reversal <= 1000
                or sum(sd for sd, _ in recent) >= 2 * len(recent)):
            return "route_blunder", False
        if any(frozen for _, frozen in recent) or missed_item:
            return "freeze_or_item", False
        if recent[-1][0] <= 1:
            if edge >= 140:
                return "center_overwhelmed", False
            if wall_ms >= 1000 or any(now - f["time"] >= 1000 and f["edge"] >= 160 for f in window):
                return "corner_trap", False
    return ("corner_trap" if edge < 140 else "center_overwhelmed"), True


def _loss_trace(window, now):
    trace = []
    used = set()
    for anchor in TRACE_ANCHORS:
        if not window or (anchor != 50 and anchor > now - window[0]["time"] + 16):
            continue
        frame = min(window, key=lambda f: abs(now - f["time"] - anchor))
        age = now - frame["time"]
        if age in used:
            continue
        used.add(age)
        x, y = frame["pos"]
        move, aim, use = frame["action"]
        q = "/".join(map(str, frame["q"]))
        trace.append(f"-{age}ms ({x},{y}) e={round(frame['edge'])} sd={frame['sd']} ttc={frame['ttc']} "
                     f"q={q} m={BUTTONS[move]} a={BUTTONS[aim]} u={use} rl={frame['rl']}")
    return trace


class OriginalGameEnv(gym.Env):
    residual = False
    metadata = {"render_modes": []}  # Original game owns its actual window/graphics.

    def __init__(self, settings, weights, index=0, check_resources=None, *, gamma=.998, baseline=False,
                 expected_engine=None, rule_params=None, schema=7):
        self.residual = schema == 8
        super().__init__()
        self.settings, self.weights, self.gamma = settings, weights, gamma
        self.baseline = baseline
        self.check_resources = check_resources
        self.connection = OriginalConnection(settings["ports"][index], settings["timeout"])
        if expected_engine is not None and any(self.connection.hello.get(key) != value
                                                for key, value in expected_engine.items()):
            self.connection.close()
            raise ConnectionError("Original adapter changed after the worker preflight")
        self.sequence = -1
        self.finished = True
        self.navigation_stalled = False
        self.progress = None
        self.levels = set()
        self.progression = RuleController(settings["action_repeat"] / 60, params=rule_params, residual=self.residual and not baseline,
                                          dps_aim=not baseline and weights.get("stage_dps_bonus", 0) > 0)
        self.action_space = (spaces.Box(-1, 1, shape=(5,), dtype=np.float32) if self.residual
                             else spaces.Discrete(len(TacticalAction)))
        size = RESIDUAL_SIZE if self.residual else OBSERVATION_SIZE
        self.observation_space = spaces.Box(-1, 1, shape=(size,), dtype=np.float32)

    def read(self, packet):
        if (packet.get("protocol") != 1 or packet.get("origin") != "stardew-original"
                or packet.get("instance") != self.connection.hello["instance"]
                or type(packet.get("sequence")) is not int or packet["sequence"] <= self.sequence
                or type(packet.get("terminated")) is not bool):
            raise ValueError("Original-game identity, ordering or terminal state mismatch")
        self.sequence = packet["sequence"]
        self.raw = packet["state"]
        self.state = self.progression.state(self.raw)
        self.decision = None if packet["terminated"] else self.progression.plan(self.state)
        if self.residual:
            wall_ms = self.wall_clock.update(self.state)
            if packet["terminated"] or self.baseline or self.decision.residual is not None:
                self.pressure = pressure_features(self.state, wall_ms)
        self.levels.add(tuple(int(v) for v in self.raw["scalars"][2:4]))
        if len(self.levels) > 256:
            raise ValueError("Original level history exceeds its bound")

    def _observation(self):
        context = self.decision.context if self.decision is not None else TacticalContext()
        return encode_observation(self.state, context, pressure=self.pressure if self.residual else None)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Real resets always start a new original game")
        self.levels = set()
        self._reset_stage()
        self.room_key = None
        self.room_elapsed_seconds = 0.0
        self.last_shop_reason = None
        self.last_navigation_log = time.monotonic()
        internal_seed = int(self.np_random.integers(0, 2**31))
        packet = self.connection.request({"op": "reset", "seed": internal_seed})
        validate_events(packet.get("events"))
        self.progression.reset()
        self.wall_clock = WallClock()
        self.native_ms = 0.
        self.loss_events = []
        self.read(packet)
        self.navigation_stalled = False
        self.progress = NavigationProgress(self.raw)
        self.steps, self.finished, self.policy_return = 0, False, 0.0
        self.episode_events = dict.fromkeys(EVENT_KEYS, 0)
        self._reset_combat_stats()
        self._deaths(reset=True)
        self.episode_reward_terms = dict.fromkeys((*self.weights, "danger_shaping"), 0.0)
        packet, _ = self._advance_rules(packet)
        if packet["terminated"]:
            self._raise_stall(self.progress, self.state.player.box.center,
                              "episode ended before any effective tactical decision")
        return self._observation(), {"origin": "stardew-original", "scenario_seed": internal_seed}

    def time_cost_units(self, before, seconds):
        """Integrate a bounded increasing per-room cost in native game time."""
        key = tuple(before["scalars"][2:4])
        if getattr(self, "room_key", None) != key:
            self.room_key, self.room_elapsed_seconds = key, 0.0
        phase = before["guidance"]["phase"]
        wave, wave_timer = before["scalars"][3:5]
        if phase not in ("battle", "exit", "reward") or (
                phase == "battle" and wave not in BOSS_WAVES and wave_timer > 0):
            return 0.0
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
        enemies = [(enemy["id"], enemy["kind"], enemy["health"], enemy["x"], enemy["y"])
                   for enemy in self.raw["enemies"][:8]]
        raise NavigationStalled(
            f"Original progression stalled: no native progress for {progress.idle_steps} requests; "
            f"phase={self.raw['guidance']['phase']}; level={self.raw['scalars'][2:4]}; "
            f"position={position}; reason={reason}; enemies(id,kind,hp,x,y)={enemies}; "
            f"exit={self.raw['guidance'].get('exit')}")

    def _reset_stage(self):
        self.stage_damage = self.stage_shots_observed = 0
        self.stage_combat_seconds = 0.0
        self.stage_life_lost = self.stage_items_picked = self.stage_missed_items = 0
        self.stage_seconds = 0.0

    def _account(self, before, events, receipt):
        if getattr(self, "stage_seconds", None) is None:
            self._reset_stage()
        if before["guidance"]["phase"] == "battle":
            self.stage_damage += events["damage_dealt"]
            self.stage_shots_observed += receipt["shots_observed"]
            self.stage_combat_seconds += events["seconds"]
        self.stage_life_lost += events["life_lost"]
        self.stage_items_picked += events["items_picked"]
        self.stage_missed_items += events["missed_items"]
        self.stage_seconds += events["seconds"]
        totals = self.episode_events
        for key, value in events.items():
            totals[key] += value

        terms = {key: weight * events.get(key, 0.0) for key, weight in self.weights.items()}
        if (events["life_lost"] and totals["life_lost"] == events["life_lost"]
                and "first_life_lost_penalty" in self.weights):
            terms["first_life_lost_penalty"] = self.weights["first_life_lost_penalty"]
        terms["seconds"] = self.weights["seconds"] * self.time_cost_units(before, events["seconds"])
        if events["stage_cleared"] > 0:
            if self.stage_life_lost == 0:
                terms["stage_deathless_bonus"] = self.weights["stage_deathless_bonus"] * events["stage_cleared"]
                drops = self.stage_items_picked + self.stage_missed_items
                if drops and "stage_loot_bonus" in terms:
                    terms["stage_loot_bonus"] = self.weights["stage_loot_bonus"] * self.stage_items_picked / drops
                if "stage_speed_bonus" in terms:
                    terms["stage_speed_bonus"] = self.weights["stage_speed_bonus"] * max(0, 1 - self.stage_seconds / 90)
                if "stage_dps_bonus" in terms:
                    efficiency = min(1, self.stage_damage / self.stage_shots_observed) if self.stage_shots_observed else 0
                    rate = min(1, self.stage_damage / (8 * max(1, self.stage_combat_seconds)))
                    terms["stage_dps_bonus"] = self.weights["stage_dps_bonus"] * (.6 * efficiency + .4 * rate)
            self._reset_stage()
        if events["pre_final_boss"] or events["victory"]:
            if totals["life_lost"] == 0:
                terms["deathless_bonus"] = self.weights["deathless_bonus"]
            if "clear_polish_bonus" in terms:
                drops = totals["items_picked"] + totals["missed_items"]
                pickup = totals["items_picked"] / drops if drops else 0.0
                polish = .6 * pickup + .4 * max(0, 1 - totals["seconds"] / 1500)
                terms["clear_polish_bonus"] = self.weights["clear_polish_bonus"] * polish / (1 + totals["life_lost"])
        for key, value in terms.items():
            self.episode_reward_terms[key] += value
        return terms

    def _reset_combat_stats(self):
        self.combat_stats = Counter(dps_aim_changes=0, dps_shots_observed=0,
                                    **{"route_bullet:0-4": 0, "route_bullet:2-8": 0})
        self.last_firing_target = None

    def _record_combat(self, before, decision, events, receipt):
        # Classify by the phase that consumed the command, including the last hit.
        if before["guidance"]["phase"] != "battle":
            self.last_firing_target = None
            return
        stats = self.combat_stats
        stats["seconds"] += events["seconds"]
        stats["damage"] += events["damage_dealt"]
        stats["shots_observed"] += receipt["shots_observed"]
        world, wave = before["scalars"][2:4]
        if world == 1 and 9 <= wave <= 11:
            stats["grave_seconds"] += events["seconds"]
            stats["grave_damage"] += events["damage_dealt"]
            stats["grave_kills"] += events["kills"]
            stats["grave_latency"] += events["kill_latency_sum"]
        target = decision.context.firing_target_id if receipt["action"][1] else None
        if (self.progression.last_aim_target_id is not None and receipt["action"][1]
                and receipt["input_ticks"] and receipt["aim_ticks"]):
            target = self.progression.last_aim_target_id
            stats["dps_aim_changes"] += 1
            stats["dps_shots_observed"] += receipt["shots_observed"]
        if target is not None and self.last_firing_target is not None:
            stats["target_pairs"] += 1
            stats["target_switches"] += int(target != self.last_firing_target)
        self.last_firing_target = target

    def _deaths(self, *, reset=False):
        if reset or getattr(self, "episode_deaths", None) is None:
            self.episode_deaths = {"by_stage": {}, "by_cause": {}, "flags": {}, "first": None, "last": None,
                                   "by_category": dict.fromkeys(DEATH_CATEGORIES, 0)}
            self._loss_window = deque(maxlen=60)
            self._recent_loss = deque(maxlen=3)
            self._loss_stage = None
        return self.episode_deaths

    def _remember_decision(self, tactic, receipt, end_ms):
        """Record compact pre-command context, including rule-only steps inside a PPO action."""
        first_pending = self._deaths()["first"] is None
        stage = tuple(self.raw["scalars"][2:4])
        now = round(self.raw["scalars"][12])
        window = self._loss_window
        if (self.state.scene is not Scene.BATTLE or self._loss_stage != stage
                or window and not 0 < now - window[-1]["time"] <= 150):
            window.clear()
            self._recent_loss.clear()
            self._loss_stage = stage
            if self.state.scene is not Scene.BATTLE:
                return
        while window and end_ms - window[0]["time"] > 3000:
            window.popleft()
        context = self.decision.context
        sd = sum(gap > 0 for gap in context.clearance)
        move = receipt["action"][0]
        close = context.threat_distance <= self.state.player.box.radius or context.threat_ttc <= .2
        self._recent_loss.append((sd, close and not move))
        x, y = self.state.player.box.center
        edge = _edge(self.state)
        q = [0] * 4
        if first_pending:
            for enemy in self.state.enemies:
                ex, ey = enemy.box.center
                q[2 * (ey >= y) + (ex >= x)] += 1
        previous = window[-1] if window else None
        route = _routing(self.progression.last_reason)
        reverse_ms = route_reverse_ms = -math.inf
        if previous:
            reverse_ms, route_reverse_ms = previous["reverse_ms"], previous["route_reverse_ms"]
            dx, dy = DIRECTIONS[previous["action"][0]].value
            if move and DIRECTIONS[move].value == (-dx, -dy):
                reverse_ms = now
                if route or previous["route"]:
                    route_reverse_ms = now
        # Keep one sample per 50ms bucket but observe every reversal and STOP.
        if previous and now // 50 == previous["time"] // 50:
            window.pop()
        window.append({
            "time": now, "end": end_ms, "pos": (round(x), round(y)), "edge": edge, "q": q, "sd": sd,
            "wall_start": previous["wall_start"] if previous and edge < 140 and previous["edge"] < 140 else now,
            "route": route, "reverse_ms": reverse_ms, "route_reverse_ms": route_reverse_ms,
            "ttc": round(context.threat_ttc * 1000) if math.isfinite(context.threat_ttc) else "-",
            "rl": (("R" if self.residual else "BALK"[tactic.movement_mode])
                   if self.decision.rl_effective and tactic is not None else "-"),
            "action": tuple(receipt["action"]),
        })

    def _record_loss(self, before, state, decision, reason, count):
        deaths = self._deaths()
        stage = f"{int(before['scalars'][2])}-{int(before['scalars'][3])}"
        cause = _likely_cause(state)
        for group, key in (("by_stage", stage), ("by_cause", cause)):
            deaths[group][key] = deaths[group].get(key, 0) + count
        tags = []
        if decision is not None and sum(g > 0 for g in decision.context.clearance) <= 1:
            tags.append("trap")
            self.combat_stats["trap:" + cause] += count
        if RulePolicy._can_use_item(before) and before["held_item"] in (2, 3, 4, 5, 6, 7, 9, 10):
            tags.append(f"item:{before['held_item']}")
        if _routing(reason):
            tags.append("route")
            if cause == "bullet" and stage in ("0-4", "2-8"):
                self.combat_stats["route_bullet:" + stage] += count
        if decision is not None and not decision.rl_effective:
            tags.append("rule")
        for tag in tags:
            key = tag.partition(":")[0]
            deaths["flags"][key] = deaths["flags"].get(key, 0) + count
        x, y = state.player.box.center
        window = self._loss_window
        edge = _edge(state)
        now = window[-1]["end"] if window else 0
        wall_ms = now - window[-1]["wall_start"] if window and edge < 140 else 0
        missed = (window and window[-1]["sd"] <= 1 and not window[-1]["action"][2]
                  and before["held_item"] in (2, 3, 4, 7, 9, 10) and RulePolicy._can_use_item(before))
        category, fallback = _loss_category(window, self._recent_loss, edge, wall_ms, now, "route" in tags, missed)
        deaths["by_category"][category] += count

        if fallback:
            deaths["flags"]["inferred"] = deaths["flags"].get("inferred", 0) + count
        if deaths["first"] is None:
            deaths["first"] = {
                "stage": stage, "cause": cause, "category": category, "flags": tags + (["inferred"] if fallback else []),
                "phase": before["guidance"]["phase"], "pos": [round(x), round(y)], "edge": round(edge),
                "edge_3s_ago": round(window[0]["edge"]) if window and now - window[0]["time"] >= 2950 else None,
                "wall_ms": wall_ms, "rl_ratio": round(sum(f["rl"] != "-" for f in window) / len(window), 3) if window else 0,
                "trace": _loss_trace(window, now),
            }
        window.clear()
        self._recent_loss.clear()
        suffix = f" [{','.join(tags)}]" if tags else ""
        deaths["last"] = f"{stage} {cause} ({round(x)},{round(y)}){suffix}"
        return category

    def _step_original(self, tactic):
        before = self.raw
        action = self.progression.choose(self.decision, tactic)
        ticks = self.settings["action_repeat"]
        if self.check_resources is not None:
            self.check_resources()
        packet = self.connection.request({"op": "step", "action": action, "ticks": ticks})
        events = packet.get("events")
        validate_events(events)
        receipt = input_receipt(packet, action, ticks)
        before_state, before_decision = self.state, self.decision
        rule_reason = self.progression.last_reason
        self._remember_decision(tactic, receipt, round(before["scalars"][12] + events["seconds"] * 1000))
        self._record_combat(before, before_decision, events, receipt)
        if self.residual:
            self.native_ms += events["seconds"] * 1000
        self.read(packet)
        terms = self._account(before, events, receipt)
        if events["life_lost"]:
            category = self._record_loss(before, before_state, before_decision, rule_reason, int(events["life_lost"]))
            if self.residual:
                debit = terms["life_lost"] + terms.get("first_life_lost_penalty", 0.)
                self.loss_events.append((round(self.native_ms), category, debit, tuple(before["scalars"][2:4])))
        self.progress.observe(before, self.raw, events)
        return packet, receipt, terms

    def _advance_rules(self, packet, credit=None, starting_wave=None):
        """Park only at a live frame where the policy can change native input."""
        count = 0
        left_battle = False
        automatic_tactic = None if self.baseline or self.residual else TacticalAction.BALANCED
        while not packet["terminated"] and (
                self.state.scene is not Scene.BATTLE or not self.baseline and (
                    self.decision.residual is None if self.residual else not self.decision.rl_effective)):
            before = self.raw
            phase = before["guidance"]["phase"]
            left_battle |= phase != "battle"
            packet, receipt, terms = self._step_original(automatic_tactic)
            count += 1
            if credit is not None:
                if not left_battle:
                    for name, value in terms.items():
                        credit[name] += value
                else:
                    # Native animations can delay stage and episode settlement.
                    for name in OUTCOME_TERMS:
                        if name in terms:
                            credit[name] += terms[name]
                    if phase != "battle" and before["scalars"][3] == starting_wave:
                        credit["stage_cleared"] += terms["stage_cleared"]
            reason = self.progression.last_reason
            if reason.startswith("shop ") and reason != self.last_shop_reason:
                print(f"[RL shop] {reason}", file=sys.stderr, flush=True)
                self.last_shop_reason = reason
            self._check_progress(packet, receipt, reason, count)
        return packet, count

    def _check_progress(self, packet, receipt, reason, automatic_requests=0):
        stalled = (not packet["terminated"] and self.progress.idle_steps >= STALL_REQUESTS)
        now = time.monotonic()
        phase = self.raw["guidance"]["phase"]
        if stalled or automatic_requests and now - self.last_navigation_log >= 5:
            print(f"[RL navigation] phase={phase}; level={self.raw['scalars'][2:4]}; "
                  f"automatic_requests={automatic_requests}; no_progress_requests={self.progress.idle_steps}; "
                  f"position={receipt['after']}; action={receipt['action']}; reason={reason}", file=sys.stderr, flush=True)
            self.last_navigation_log = now
        if stalled:
            if (phase in ("exit", "shop") and self.raw["scalars"][17]
                    and self.progression.policy.shop.skip_stalled_purchase()):
                print("[RL shop] No progress toward the selected upgrade; skip this offer", file=sys.stderr, flush=True)
                self.progress = NavigationProgress(self.raw)
                self.decision = self.progression.plan(self.state)
            else:
                self._raise_stall(self.progress, receipt["after"], reason)

    def _danger_potential(self):
        context = self.decision.context
        if self.residual:
            pressure = self.pressure
            # Closest approach to the current position over the next two seconds.
            x, y = self.state.player.box.center
            closing = 0.
            for enemy in self.state.enemies:
                ex, ey = enemy.box.center
                dx, dy = ex - x, ey - y
                vx, vy = enemy.vx, enemy.vy
                approach = -(dx * vx + dy * vy)
                if approach > 0:
                    t = min(2., approach / (vx * vx + vy * vy))
                    gap = math.hypot(dx + vx * t, dy + vy * t)
                    closing += max(0., 1 - gap / 160) * (1 - t / 2)
            surround = min(1., pressure[11] + closing / 3)
            trapped = sum(gap > 0 for gap in context.clearance) <= 1
            # Pressure grows before contact and during the first two seconds along a wall.
            wall = max(pressure[9], (1 - pressure[8]) * (.5 + .5 * pressure[10]))
            return -.05 * min(1., .45 * wall + .35 * surround + .20 * trapped)
        if not math.isfinite(context.threat_distance):
            return 0.0
        if (sum(gap > 0 for gap in context.clearance) <= 1
                or context.threat_distance < max(1, self.state.tile_size) / 3 or context.threat_ttc <= .10):
            return -.05
        return 0.0

    def step(self, tactic):
        if self.finished or self.navigation_stalled:
            raise RuntimeError("Original episode ended; reset is required")
        if self.baseline:
            if tactic is not None:
                raise ValueError("The rule baseline does not take a tactical action")
        elif self.residual:
            tactic = np.asarray(tactic, dtype=np.float32)
            if not self.action_space.contains(tactic):
                raise ValueError("Expected five bounded residual controls")
        else:
            if isinstance(tactic, bool) or not isinstance(tactic, (int, np.integer)):
                raise ValueError("Expected a tactical action index")
            tactic = TacticalAction(tactic)
        previous_events = self.episode_events.copy()
        starting_wave = self.raw["scalars"][3]
        start_potential = self._danger_potential()
        if self.residual:
            self.loss_events = []
            stage = tuple(self.raw["scalars"][2:4])
            start_ms, edge = round(self.native_ms), _edge(self.state)
        packet, receipt, credit = self._step_original(tactic)
        if self.residual:
            entering = (not self.loss_events and self.state.scene is Scene.BATTLE
                        and _edge(self.state) < min(edge, 160) and receipt["moved_ticks"] > 0)
        rule_reason = self.progression.last_reason
        self._check_progress(packet, receipt, rule_reason)
        packet, automatic_requests = self._advance_rules(packet, credit, starting_wave)
        terminated = packet["terminated"]
        reason = packet.get("terminal_reason")
        if terminated and reason not in ("game_over", "before_final_boss_defeat", "victory"):
            raise RuntimeError("Unexpected original ending; final-boss stop guard must be checked")
        potential = 0.0 if terminated else self._danger_potential()
        shaping = max(-.05, min(.05, self.gamma * potential - start_potential))
        credit["danger_shaping"] = shaping
        self.episode_reward_terms["danger_shaping"] += shaping
        reward = float(sum(credit.values()))
        self.policy_return += reward
        self.steps += 1
        self.finished = terminated
        events = {key: value - previous_events[key] for key, value in self.episode_events.items()}
        info = {**events, "reward_terms": credit, "origin": "stardew-original", "input": receipt,
                "tactic": "RULE_BASELINE" if self.baseline else tactic.round(3).tolist() if self.residual else tactic.name,
                "rule_reason": rule_reason, "navigation_steps": automatic_requests,
                "terminal_reason": reason, "room_elapsed_seconds": self.room_elapsed_seconds,
                "level": list(max(self.levels))}
        if self.residual and not self.baseline:
            info["guidance"] = dict(time_ms=start_ms, stage=stage, wall_entering=entering,
                                    effective=receipt["input_ticks"] > 0,
                                    stage_hard=stage[1] in BOSS_WAVES or stage in ((1, 9), (1, 10), (1, 11)),
                                    deathless_focus="first_life_lost_penalty" in self.weights,
                                    first_loss=bool(credit.get("first_life_lost_penalty")),
                                    losses=self.loss_events)
        if terminated:
            drops = self.episode_events["items_picked"] + self.episode_events["missed_items"]
            info["episode"] = {"r": float(sum(self.episode_reward_terms.values())), "l": self.steps,
                               "policy_return": self.policy_return, "reward_terms": self.episode_reward_terms.copy(),
                               "time_limit": False, "terminal_reason": reason, "levels": sorted(self.levels),
                               "deaths": self._deaths().copy(), "combat_stats": dict(self.combat_stats),
                               "item_pickup_rate": self.episode_events["items_picked"] / drops if drops else None,
                               **self.episode_events}
        return self._observation(), reward, terminated, False, info

    def close(self):
        self.connection.close()
