"""Fail-closed checks shared by the input worker and offline self-tests."""

from dataclasses import dataclass
import math

from .state import Action, Direction, Scene


@dataclass(frozen=True)
class Permit:
    sequence: int
    captured_at: float
    scene: Scene
    confidence: float

    @classmethod
    def from_state(cls, state):
        return cls(state.sequence, state.captured_at, state.scene, state.confidence)


@dataclass(frozen=True)
class Conditions:
    foreground: bool
    bound: bool = True
    geometry_valid: bool = True
    modifiers: bool = False
    emergency: bool = False


class SafetyGate:
    def check(self, action, permit, conditions, now):
        if conditions.emergency:
            return "emergency stop key"
        if not conditions.bound:
            return "bound game window is gone"
        if not conditions.foreground:
            return "game lost focus"
        if not conditions.geometry_valid:
            return "window size changed"
        if conditions.modifiers:
            return "physical modifier key is down"
        if type(action) is not Action or type(permit) is not Permit:
            return "no valid observation/action"
        if type(action.move) is not Direction or type(action.aim) is not Direction:
            return "action outside whitelist"
        if type(action.use_item) is not bool:
            return "item action outside whitelist"
        if not all(math.isfinite(v) for v in (now, action.valid_for, permit.captured_at, permit.confidence)):
            return "non-finite observation/action"
        if not 0 < action.valid_for <= 0.2:
            return "invalid action lifetime"
        age = now - permit.captured_at
        if age < 0 or age > min(0.2, action.valid_for):
            return "frame/action expired"
        if permit.scene not in (Scene.BATTLE, Scene.EXIT):
            return "controllable game phase not confirmed"
        if not 0.93 <= permit.confidence <= 1.0:
            return "recognition not confident"
        return None
