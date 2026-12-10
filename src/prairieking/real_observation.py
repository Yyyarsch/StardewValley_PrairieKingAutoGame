"""Encode observed original-game fields only. Contains no game simulation."""

import math
import numpy as np

from .state import CombatPreference, Direction

SCHEMA = "prairieking.original.v1"
DIRECTIONS = tuple(Direction)
PHASES = ("battle", "exit", "menu", "respawn", "transition", "victory", "game_over", "reward", "shop")
FRAME_SIZE = 728
OBSERVATION_SIZE = FRAME_SIZE * 2


def bounded(value, low, high, *, field="numeric field"):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid original-game {field}: expected a finite number in [{low}, {high}]")
    return value


def encode_frame(raw):
    if (type(raw) is not dict or raw.get("origin") != "stardew-original"
            or raw.get("schema") != 1 or raw.get("phase") not in PHASES):
        raise ValueError("Expected original Stardew Valley state; simulated states are unsupported")
    width, height = bounded(raw["width"], 1, 4096), bounded(raw["height"], 1, 4096)
    player = raw["player"]
    if type(player) is not list or len(player) != 4:
        raise ValueError("Missing original player bounds")
    px, py, pw, ph = (bounded(v, -8192, 8192) for v in player)
    cx, cy = px + pw / 2, py + ph / 2
    scalars = raw["scalars"]
    if type(scalars) is not list or len(scalars) != 28:
        raise ValueError("Incomplete original-game scalar fields")
    values = np.zeros(FRAME_SIZE, dtype=np.float32)
    scales = (20, 200, 10, 20, 120000, 10000, 1000, 100, 10, 10, 15000, 15000,
              3600000, 512, 512, 512, 512, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
    values[:4] = (cx / width, cy / height, pw / width, ph / height)
    values[4:32] = [bounded(v, -10000000, 10000000) / scale for v, scale in zip(scalars, scales)]
    tiles = raw["tiles"]
    if type(tiles) is not list or len(tiles) != 256:
        raise ValueError("Expected the original 16x16 map")
    values[32:288] = [bounded(tile, 0, 100) / 10 for tile in tiles]
    offset = 288
    for name, count, stride in (("enemies", 16, 7), ("enemy_bullets", 16, 5),
                                 ("own_bullets", 16, 5), ("pickups", 16, 6), ("store", 8, 5)):
        entities = raw[name]
        if type(entities) is not list or len(entities) > 512 or any(type(e) is not dict for e in entities):
            raise ValueError("Invalid bounded original-game entity list")
        for entity in entities:
            for key in ("x", "y"):
                bounded(entity[key], -8192, 8192)
        nearest = sorted(entities, key=lambda e: ((e["x"] - cx)**2 + (e["y"] - cy)**2, e["id"]))[:count]
        for index, entity in enumerate(nearest):
            row = [1, (entity["x"] - cx) / width, (entity["y"] - cy) / height]
            if name == "enemies":
                row += [bounded(entity["width"], 1, 512) / width,
                        bounded(entity["height"], 1, 512) / height,
                        bounded(entity["kind"], -100, 100) / 10, bounded(entity["health"], 0, 100000) / 100]
            elif name in ("enemy_bullets", "own_bullets"):
                row += [bounded(entity["dx"], -1000, 1000) / 8, bounded(entity["dy"], -1000, 1000) / 8]
            elif name == "pickups":
                kind = bounded(entity["kind"], -100, 100)
                # Native duration is an Int32 game field. Boss rewards may
                # outlive ordinary drops; a one-million-ms cap is not part of
                # the original contract. Clamp only the normalized feature,
                # leaving the native duration/expiry and reward events intact.
                duration = bounded(entity["remaining_ms"], -(2**31), 2**31 - 1,
                                   field=f"pickup remaining_ms (kind={kind})")
                row += [kind / 10,
                        max(-1.0, min(1.0, duration / 15000)),
                        bounded(entity["value"], 0, 5) / 5]
            else:
                row += [bounded(entity["kind"], -100, 100) / 20, bounded(entity["price"], 0, 10000) / 100]
            values[offset + index * stride:offset + (index + 1) * stride] = row
        offset += count * stride
    effects = raw["effects"]
    if type(effects) is not list or len(effects) != 11:
        raise ValueError("Missing original effect timers")
    values[696:707] = [bounded(v, 0, 1000000) / 15000 for v in effects]
    held = raw["held_item"]
    if type(held) is not int or not -1 <= held <= 10:
        raise ValueError("Invalid held-item type")
    values[707 + held + 1] = 1
    values[719 + PHASES.index(raw["phase"])] = 1
    if not np.isfinite(values).all():
        raise ValueError("Non-finite original-game features")
    return np.clip(values, -1, 1)


def stack_frames(frame, previous=None):
    return np.concatenate((frame, frame if previous is None else previous)).astype(np.float32)


def metadata():
    return {"schema": SCHEMA, "shape": [OBSERVATION_SIZE], "frame_size": FRAME_SIZE,
            "dtype": "float32", "frame_history": 2, "rule_preferences": [p.name for p in CombatPreference],
            "origin": "stardew-original"}
