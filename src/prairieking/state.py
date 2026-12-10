"""Typed observations and actions; this module has no desktop permissions."""

from dataclasses import dataclass
from enum import Enum, IntEnum
import math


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


class CombatPreference(IntEnum):
    BALANCED = 0
    AIM = 1
    LOOT = 2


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
    own_bullets: tuple[Track, ...] | None = None
    battle_elapsed: float | None = None
    loot_phase: bool = False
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
