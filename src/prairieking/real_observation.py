"""Single-frame tactical features shared by training and desktop inference."""

import math

import numpy as np

from .state import Direction, Scene, TacticalAction

SCHEMA = "prairieking.tactical.v2"
DIRECTIONS = tuple(Direction)  # Native input protocol order.
BOSS_WAVES = (4, 8, 12)
OBSERVATION_SIZE = 24 + 16 + 8 * 7 + 8 * 5 + 4 * 7
PHASES = ("battle", "exit", "menu", "respawn", "transition", "victory", "game_over", "reward", "shop")


def bounded(value, low, high, *, field="numeric field"):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid original-game {field}: expected a finite number in [{low}, {high}]")
    return value


def validate_native(raw):
    """Check the unchanged native protocol before constructing tactical state."""
    if (type(raw) is not dict or raw.get("origin") != "stardew-original"
            or raw.get("schema") != 1 or raw.get("phase") not in PHASES):
        raise ValueError("Expected original Stardew Valley state")
    for key in ("width", "height"):
        if type(raw[key]) is not int:
            raise ValueError("Invalid original field dimensions")
        bounded(raw[key], 1, 4096)
    for key, size, low, high in (("player", 4, -8192, 8192), ("scalars", 28, -1e8, 1e8),
                                  ("effects", 11, 0, 2**31 - 1)):
        values = raw[key]
        if type(values) is not list or len(values) != size:
            raise ValueError(f"Incomplete original {key}")
        for value in values:
            bounded(value, low, high, field=key)
    for size in raw["player"][2:]:
        bounded(size, 1, 512, field="player size")
    if type(raw["held_item"]) is not int or not -1 <= raw["held_item"] <= 10:
        raise ValueError("Invalid held-item type")
    for key in ("enemies", "enemy_bullets", "pickups", "store"):
        entities = raw[key]
        if type(entities) is not list or len(entities) > 512:
            raise ValueError(f"Invalid original {key}")
        for e in entities:
            if type(e) is not dict or type(e.get("id")) is not int:
                raise ValueError(f"Invalid original {key} identity")
            for axis in ("x", "y"):
                bounded(e[axis], -8192, 8192, field=key + " position")
            if key == "enemies":
                for axis in ("width", "height"):
                    bounded(e[axis], 1, 512, field="enemy size")
                bounded(e["health"], 0, 100000, field="enemy health")
                bounded(e["kind"], -100, 100, field="enemy kind")
            elif key == "enemy_bullets":
                for axis in ("dx", "dy"):
                    bounded(e[axis], -1000, 1000, field="projectile velocity")
            elif key == "pickups":
                bounded(e["remaining_ms"], -(2**31), 2**31 - 1, field="pickup remaining_ms")
                bounded(e["kind"], -100, 100, field="pickup kind")
                if e["value"] not in (0, 1, 5):
                    raise ValueError("Invalid original coin value")
            else:
                bounded(e["kind"], 0, 100, field="shop kind")
                bounded(e["price"], 0, 10000, field="shop price")


RESIDUAL_SIZE = OBSERVATION_SIZE + 12
RESIDUAL_ACTIONS = ("delta_safety", "delta_aim", "delta_loot", "quadrant_steer", "use_item")


class WallClock:
    """Track uninterrupted edge exposure in native milliseconds on both clients."""
    key = None
    last = start = 0

    def update(self, state):
        if state.scene is not Scene.BATTLE or state.player is None:
            self.key = None
            return 0
        x, y = state.player.box.center
        scalars = state.native["scalars"]
        now = scalars[12]
        key = (state.run_key, *scalars[2:4])
        if min(x, y, state.width - x, state.height - y) >= 160:
            self.key = None
            return 0
        if key != self.key or now < self.last:
            self.start = now
        self.key, self.last = key, now
        return min(2000, now - self.start)


def pressure_features(state, wall_ms):
    x, y = state.player.box.center
    counts, closing = [0] * 4, [0.] * 4
    close = 0
    for enemy in state.enemies:
        ex, ey = enemy.box.center
        dx, dy = ex - x, ey - y
        distance = math.hypot(dx, dy)
        q = 2 * (dy >= 0) + (dx >= 0)
        counts[q] += 1
        close += distance < 160
        if distance:
            closing[q] -= (enemy.vx * dx + enemy.vy * dy) / distance
    speed = (state.tile_size or 48) * 12
    edge_x, edge_y = max(0, min(x, state.width - x)), max(0, min(y, state.height - y))
    corner = max(0, 1 - edge_x / 160) * max(0, 1 - edge_y / 160)
    return [*(min(1., n / 8) for n in counts),
            *(max(-1., min(1., v / max(n, 1) / speed)) for n, v in zip(counts, closing)),
            min(1., min(edge_x, edge_y) / 160), corner, min(1., wall_ms / 2000), min(1., close / 8)]


def encode_observation(state, context, *, pressure=None):
    """Encode a GameState and the geometry from the rules that will act on it."""
    raw = state.native
    scalars, effects = raw["scalars"], raw["effects"]
    x, y = state.player.box.center
    w, h = state.width, state.height
    tile = state.tile_size or min(w, h) / 16
    # Spread can be read from the native shot pattern. Wheel produces eight
    # sets of rays, weapon spread produces three rays in each set.
    rays = max((len(rays) for _, rays in state.combat.shot_patterns), default=0) if state.combat else 0
    spread = rays > (8 if effects[2] > 0 else 1)
    player = [
        2 * x / w - 1, 2 * y / h - 1, x / w, (w - x) / w, y / h, (h - y) / h,
        scalars[0] / 10, scalars[1] / 100, scalars[2] / 2, scalars[3] / 12,
        scalars[3] in BOSS_WAVES, scalars[4] / 80000,
        scalars[9] / 3, scalars[7] / 6, scalars[8] / 3, spread,
        scalars[10] / 3000, raw["held_item"] / 10,
        effects[2] / 15000, effects[3] / 15000, scalars[20], effects[6] / 15000,
        effects[7] / 15000, max(effects[9], effects[10]) / 15000,
    ]
    geometry = [
        context.attack_mode, context.clear_hit, *(gap / (2 * tile) for gap in context.clearance),
        min(1, context.threat_distance / (4 * tile)), min(1, context.threat_ttc / .25),
        len(state.enemies) / 32, len(state.bullets) / 32, len(context.loot) / 16,
        sum(gap > 0 for gap in context.clearance) / 8,
    ]

    def relative(track):
        tx, ty = track.box.center
        return [1, (tx - x) / w, (ty - y) / h]

    def nearest(tracks):
        return sorted(tracks, key=lambda t: (math.dist(t.box.center, (x, y)), t.identifier))[:8]

    enemies = [relative(t) + [t.vx / (tile * 12), t.vy / (tile * 12),
                              (t.health or 0) / 100, t.native_kind / 10] for t in nearest(state.enemies)]
    bullets = [relative(t) + [t.vx / (tile * 12), t.vy / (tile * 12)] for t in nearest(state.bullets)]
    # Coin value and drop category fit in two fields: normal, coin, strong, life.
    loot = [relative(p.track) + [p.remaining_ms / 15000, p.value / 5,
            1.0 if p.kind == 8 else .5 if p.strong else 0.0 if p.value else -1.0, p.reachable]
            for p in context.loot[:4]]
    values = np.zeros(OBSERVATION_SIZE if pressure is None else RESIDUAL_SIZE, dtype=np.float32)
    if pressure is not None:
        values[OBSERVATION_SIZE:] = pressure
    values[:40] = player + geometry
    for offset, width, rows in ((40, 7, enemies), (96, 5, bullets), (136, 7, loot)):
        for index, row in enumerate(rows):
            start = offset + index * width
            values[start:start + width] = row
    np.clip(values, -1, 1, out=values)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite tactical observation")
    return values


def metadata(schema=7):
    if schema == 8:
        return {"schema": "prairieking.tactical.v3", "shape": [RESIDUAL_SIZE], "dtype": "float32",
                "residual_actions": list(RESIDUAL_ACTIONS), "origin": "stardew-original"}
    if schema != 7:
        raise ValueError("Unknown tactical schema")
    return {"schema": SCHEMA, "shape": [OBSERVATION_SIZE], "dtype": "float32",
            "tactical_actions": [action.name for action in TacticalAction], "origin": "stardew-original"}
