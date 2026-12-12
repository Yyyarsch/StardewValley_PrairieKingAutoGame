"""Typed observations and actions; this module has no desktop permissions."""

from dataclasses import dataclass
from enum import Enum, IntEnum
import math


RULE_PARAM_BOUNDS = {
    "close_threat_weight": (.04, .40),
    "closing_speed_weight": (0., .12),
    "crowd_radius": (150., 320.),
    "crowd_weight": (.10, .50),
    "swarm_edge_weight": (.05, .50),
    "swarm_center_weight": (0., .35),
    "balanced_near_loot": (0., .70),
    "bullet_gap_weight": (.20, 1.),
}


@dataclass(frozen=True)
class RuleParams:
    close_threat_weight: float = .1764
    closing_speed_weight: float = .0279
    crowd_radius: float = 223.5
    crowd_weight: float = .2638
    swarm_edge_weight: float = .22
    swarm_center_weight: float = .0026
    balanced_near_loot: float = .4141
    bullet_gap_weight: float = .4347

    def __post_init__(self):
        for key, (low, high) in RULE_PARAM_BOUNDS.items():
            value = getattr(self, key)
            if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
                raise ValueError(f"Invalid rule parameter: {key}")

    def to_dict(self):
        return {key: getattr(self, key) for key in RULE_PARAM_BOUNDS}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.keys() != RULE_PARAM_BOUNDS.keys():
            raise ValueError("Expected exactly eight rule parameters")
        return cls(**data)


class Direction(Enum):
    STOP = (0, 0)
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)
    UP_LEFT = (-1, -1)
    UP_RIGHT = (1, -1)
    DOWN_LEFT = (-1, 1)
    DOWN_RIGHT = (1, 1)

    @property
    def unit(self):
        x, y = self.value
        length = math.hypot(x, y) or 1.0
        return x / length, y / length


class Scene(Enum):
    UNKNOWN = "unknown"
    BATTLE = "battle"
    EXIT = "exit"
    BLOCKED = "blocked"


class TacticalAction(IntEnum):
    """Low two bits choose movement, high bit requests item use."""

    BALANCED = 0
    AGGRESSIVE_AIM = 1
    PRIORITY_LOOT = 2
    KITE_CENTER = 3
    BALANCED_USE_NOW = 4
    AGGRESSIVE_AIM_USE_NOW = 5
    PRIORITY_LOOT_USE_NOW = 6
    KITE_CENTER_USE_NOW = 7

    @property
    def movement_mode(self):
        return TacticalAction(self & 3)

    @property
    def use_now(self):
        return bool(self & 4)


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("A box must have positive dimensions")

    @property
    def center(self):
        return self.x + self.width / 2, self.y + self.height / 2

    @property
    def radius(self):
        return math.hypot(self.width, self.height) / 2


@dataclass(frozen=True)
class Track:
    identifier: int
    kind: str
    box: Box
    confidence: float
    vx: float = 0.0
    vy: float = 0.0
    health: int | None = None
    native_kind: int = 0
    aim_velocity: tuple[float, float] | None = None


def tracked_velocity(box, previous, elapsed, tile):
    if previous is None or not 0 < elapsed <= .3:
        return 0.0, 0.0
    x, y = box.center
    px, py = previous.box.center
    vx, vy = (x - px) / elapsed, (y - py) / elapsed
    return (vx, vy) if math.hypot(vx, vy) <= tile * 12 else (0.0, 0.0)


def tracked_enemy(identifier, box, health, kind, previous, elapsed, tile):
    vx, vy = tracked_velocity(box, previous, elapsed, tile)
    aim = (vx, vy)
    # Only shot prediction may lag. Stops, starts and reversals reset the filter.
    if previous is not None and kind >= 0 and previous.native_kind == kind:
        ax, ay = previous.aim_velocity or (previous.vx, previous.vy)
        if vx * previous.vx + vy * previous.vy > 0 and vx * ax + vy * ay > 0:
            aim = (.65 * vx + .35 * ax, .65 * vy + .35 * ay)
    return Track(identifier, "enemy", box, 1, vx, vy, health, kind, aim)


@dataclass(frozen=True)
class Pickup:
    track: Track
    kind: int
    value: int
    remaining_ms: int
    reachable: bool

    @property
    def strong(self):
        return self.kind in (2, 3, 4, 5, 7, 9, 10)


@dataclass(frozen=True)
class Combat:
    sprite_x: float
    sprite_y: float
    shot_wait: float
    shot_interval: float
    damage: int
    move_speed: float
    diagonal_speed: float
    shot_patterns: tuple = ()  # (Direction, ((offset_x, offset_y, vx, vy), ...))


@dataclass(frozen=True)
class GameState:
    sequence: int
    captured_at: float
    width: int
    height: int
    scene: Scene
    player: Track | None
    enemies: tuple[Track, ...] = ()
    bullets: tuple[Track, ...] = ()
    obstacles: tuple[Box, ...] = ()
    confidence: float = 0.0
    coins: tuple[Track, ...] = ()
    destination: tuple[float, float] | None = None
    exit_direction: Direction = Direction.STOP
    tile_size: int = 0
    combat: Combat | None = None
    shot_obstacles: tuple[Box, ...] = ()
    run_key: tuple = ()
    native: dict | None = None


@dataclass(frozen=True)
class Action:
    move: Direction = Direction.STOP
    aim: Direction = Direction.STOP
    valid_for: float = 0.12
    reason: str = "observe"
    use_item: bool = False

    def __post_init__(self):
        if type(self.move) is not Direction or type(self.aim) is not Direction:
            raise ValueError("Actions accept Direction enums, never arbitrary keys")
        if type(self.use_item) is not bool:
            raise ValueError("Item use must be a boolean")
        if not math.isfinite(self.valid_for) or not 0 < self.valid_for <= 0.2:
            raise ValueError("Action lifetime must be in (0, 0.2] seconds")


@dataclass(frozen=True)
class TacticalContext:
    attack_mode: bool = False
    clear_hit: bool = False
    # In Direction iteration order, excluding STOP. -inf means a rejected move.
    clearance: tuple[float, ...] = (-math.inf,) * 8
    threat_distance: float = math.inf
    threat_ttc: float = math.inf
    loot: tuple[Pickup, ...] = ()
    firing_target_id: int | None = None


@dataclass(frozen=True)
class TacticalDecision:
    actions: tuple[Action, ...]
    context: TacticalContext = TacticalContext()
    baseline: Action | None = None

    def action_for(self, tactic):
        if tactic is None:
            return self.baseline if self.baseline is not None else self.actions[0]
        return self.actions[int(tactic)] if len(self.actions) > 1 else self.actions[0]

    @property
    def rl_effective(self):
        return len({(action.move, action.aim, action.use_item) for action in self.actions}) > 1
