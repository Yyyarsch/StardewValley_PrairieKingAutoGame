"""A small, inspectable starter policy; not a complete Prairie King strategy."""

import math
import time
from dataclasses import replace

from .state import Action, Box, CombatPreference, Direction, Scene, Track
from .navigation import ShopDecision, exit_action, firing_destination
from .ballistics import alignment_error, solutions


class RulePolicy:
    def __init__(self, move_speed=140.0, horizon=0.25):
        if not math.isfinite(move_speed) or move_speed <= 0:
            raise ValueError("Move speed must be finite and positive")
        if not math.isfinite(horizon) or not 0 < horizon <= 1:
            raise ValueError("Prediction horizon must be in (0, 1]")
        self.move_speed = move_speed
        self.horizon = horizon
        self.target_id = None
        self.keep_until = 0.0
        self.run_key = None
        self.firing_goal = None
        self.firing_target = None
        self.next_firing_search = 0.0
        self._reset_recovery()
        self.shop = ShopDecision()

    def _reset_recovery(self):
        self.idle_decisions = 0
        self.last_position = self.previous_distinct_position = None
        self.enemy_health = {}
        self.escape_move = Direction.STOP
        self.escape_steps = 0

    def choose(self, state, *, age=None, command_seconds=.05, preference=CombatPreference.BALANCED):
        if not math.isfinite(command_seconds) or not 0 < command_seconds <= .2:
            raise ValueError("Native command duration must be between 0 and 200ms")
        clearing = state.scene is Scene.EXIT
        if state.scene is not Scene.BATTLE or state.player is None or not state.enemies:
            self._reset_recovery()
        if state.scene not in (Scene.BATTLE, Scene.EXIT) or state.player is None:
            return Action(reason="waiting for a unique player and battle anchor")
        player = state.player
        x, y = player.box.center
        threats = state.enemies + state.bullets
        use_item = self._use_held_item(state)
        loot = list(state.coins)
        native = state.native if type(state.native) is dict else {}
        held = native.get("held_item", -1)
        for item in native.get("pickups", ()):
            kind = item.get("kind")
            if (type(kind) is not int or not 2 <= kind <= 10
                    or not clearing and held >= 2 and kind != 8):
                continue
            distance = math.dist((item["x"], item["y"]), (x, y))
            speed = state.combat.move_speed if state.combat is not None else self.move_speed
            if not clearing and item.get("remaining_ms", 0) < distance / max(1, speed) * 1000:
                continue
            tile = state.tile_size or max(player.box.width, player.box.height)
            loot.append(Track(item["id"], "item", Box(item["x"] - tile / 2, item["y"] - tile / 2, tile, tile), 1))
        coin = min(loot, key=lambda item: math.dist(item.box.center, player.box.center), default=None)
        if clearing:
            self.target_id = None
            if coin is None:
                return self.shop.choose(state, command_seconds=command_seconds) or exit_action(state)
            # Progression rewards can change rooms on contact. Collect ordinary
            # drops first, without crossing one on the way to another pickup.
            tile = state.tile_size or max(player.box.width, player.box.height)
            progression = tuple(Box(p["x"] - tile / 2, p["y"] - tile / 2, tile, tile)
                                for p in native.get("pickups", ()) if p.get("kind") in (-1, -2, -3))
            state = replace(state, obstacles=state.obstacles + progression)
        if not threats and coin is None:
            return Action(reason="no visible threats or reachable loot", use_item=use_item)
        if not threats and coin is not None and state.tile_size:
            route = exit_action(replace(state, destination=coin.box.center, exit_direction=Direction.STOP))
            return replace(route, valid_for=command_seconds, use_item=use_item,
                           reason=("collect remaining drops before exit; " if clearing else "safe loot path; ") + route.reason)

        if self.run_key != state.run_key:
            self.run_key, self.target_id = state.run_key, None
            self.firing_goal = self.firing_target = None
            self.next_firing_search = 0.0
            self._reset_recovery()
        position = x, y
        last_position = self.last_position
        stationary = last_position is not None and math.dist(position, last_position) < 1
        oscillating = (not stationary and self.previous_distinct_position is not None
                       and math.dist(position, self.previous_distinct_position) < 1)
        health = {enemy.identifier: enemy.health for enemy in state.enemies}
        damage_or_kill = self.enemy_health.keys() - health.keys() or any(
            current < old for identifier, current in health.items()
            if current is not None and (old := self.enemy_health.get(identifier)) is not None)
        if damage_or_kill:
            self.idle_decisions = self.escape_steps = 0
        elif stationary or oscillating:
            self.idle_decisions += 1
        else:
            self.idle_decisions = 0
        if not stationary:
            self.previous_distinct_position = last_position
        self.last_position = position
        self.enemy_health = health
        age = max(0.0, min(.05, time.monotonic() - state.captured_at)) if age is None else age
        if not math.isfinite(age) or not 0 <= age <= .05:
            raise ValueError("Policy state age must be between 0 and 50ms")
        shots = solutions(state, age, preferred=self.target_id)
        aim = Direction.STOP
        target = None
        selected = None
        if shots:
            selected = max(shots, key=lambda shot: shot.utility)
            previous = next((s for s in shots if s.target.identifier == self.target_id), None)
            following_route = self.firing_goal is not None and self.firing_target == self.target_id
            if (previous is not None and previous.hit == selected.hit
                    and (following_route or state.captured_at < self.keep_until and previous.utility >= selected.utility - 12)):
                selected = previous
            if selected.target.identifier != self.target_id:
                self.target_id, self.keep_until = selected.target.identifier, state.captured_at + .18
            target = selected.target
            # Do not keep firing through a confirmed wall while lining up.
            aim = selected.direction if selected.hit else Direction.STOP
        attack_mode = target is not None and all(
            math.hypot(x - threat.box.center[0] - threat.vx * t,
                       y - threat.box.center[1] - threat.vy * t)
            - player.box.radius - threat.box.radius > 2 * player.box.radius
            for threat in threats for t in (0.0, self.horizon / 2, self.horizon))

        # The native player can legally touch a wall. Extra planning padding
        # must not invalidate that starting position for EVERY direction.
        # Permit leaving/sliding within existing padding, never entering it
        # more deeply. Use each bounding-box axis, not the larger dimension.
        movement_clearance = 3
        margin_x = player.box.width / 2 + movement_clearance
        margin_y = player.box.height / 2 + movement_clearance
        wall_limits = []
        for obstacle in state.obstacles:
            left, right = obstacle.x - margin_x, obstacle.x + obstacle.width + margin_x
            top, bottom = obstacle.y - margin_y, obstacle.y + obstacle.height + margin_y
            initial_depth = min(x - left, right - x, y - top, bottom - y)
            wall_limits.append((left, right, top, bottom, max(0.0, initial_depth)))
        min_x, max_x = min(x, margin_x), max(x, state.width - margin_x)
        min_y, max_y = min(y, margin_y), max(y, state.height - margin_y)

        def score(direction, motion_time=None, priority=CombatPreference.BALANCED):
            dx, dy = direction.unit
            if state.combat is not None:
                speed = state.combat.move_speed if 0 in direction.value else state.combat.diagonal_speed * math.sqrt(2)
            else:
                speed = self.move_speed
            clearance = float("inf")
            future_clearance = float("inf")
            motion_time = self.horizon if motion_time is None else motion_time
            for fraction in (0.0, 0.5, 1.0):
                t = self.horizon * fraction
                # A short navigation command stops for the remainder of the
                # risk horizon. Threats are still predicted for the full .25s.
                travel = min(t, motion_time)
                px = x + dx * speed * travel
                py = y + dy * speed * travel
                if not (min_x <= px <= max_x and min_y <= py <= max_y):
                    return -float("inf")
                for left, right, top, bottom, allowed_depth in wall_limits:
                    if min(px - left, right - px, py - top, bottom - py) > allowed_depth + 1e-7:
                        return -float("inf")
                for threat in threats:
                    tx, ty = threat.box.center
                    distance = math.hypot(px - tx - threat.vx * t,
                                          py - ty - threat.vy * t)
                    gap = distance - player.box.radius - threat.box.radius
                    clearance = min(clearance, gap)
                    if fraction == 1.0:
                        future_clearance = min(future_clearance, gap)
            endpoint_x = x + dx * speed * motion_time
            endpoint_y = y + dy * speed * motion_time
            edge = min(endpoint_x, endpoint_y, state.width - endpoint_x,
                       state.height - endpoint_y)
            coin_distance = math.dist((endpoint_x, endpoint_y), coin.box.center) if coin is not None else 0.0
            if not threats:
                return -coin_distance  # Pick up remaining coins after the last enemy dies.
            # A small preference for open space; collision clearance dominates.
            safety_score = clearance + future_clearance * 0.3 + min(edge, 80) * 0.08
            if attack_mode:
                if clearance <= player.box.radius:
                    return -float("inf")
                if priority != CombatPreference.BALANCED and clearance < 2 * player.box.radius:
                    return -float("inf")
                # With room to manoeuvre, line up shots rather than endlessly
                # retreating while firing between the eight supported directions.
                miss = alignment_error(state, selected, (endpoint_x - x, endpoint_y - y), age)
                aim_weight = 1.4 if priority == CombatPreference.AIM else .8
                loot_weight = 1.2 if priority == CombatPreference.LOOT else .6
                return safety_score * .15 - miss * aim_weight - coin_distance * loot_weight
            return safety_score

        move = max(Direction, key=score)
        blocked = score(move) == -float("inf")
        if blocked:
            move = Direction.STOP
        if (attack_mode and selected.hit and not blocked and self.idle_decisions < 10
                and preference != CombatPreference.BALANCED and (preference != CombatPreference.LOOT or coin is not None)):
            candidates = {d: score(d, priority=preference) for d in Direction}
            preferred_move = max(candidates, key=candidates.get)
            if candidates[preferred_move] > -float("inf"):
                move = preferred_move
        # Alignment alone can prefer standing on a ray which a fence blocks.
        # Reposition using actual projectile blockers, rather than waiting for
        # a stationary final enemy to walk into a reachable firing line.
        routing = False
        escaping = False
        if attack_mode and oscillating and self.idle_decisions >= 10 and not self.escape_steps:
            # Leave the repeated segment sideways when possible. Recheck
            # clearance before following this direction on each observation.
            dx, dy = x - last_position[0], y - last_position[1]
            candidates = []
            for direction in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT):
                mx, my = direction.value
                away = mx * dx + my * dy
                if away < 0:
                    continue
                safety = score(direction, command_seconds)
                if safety != -float("inf"):
                    candidates.append((away, -safety, direction))
            if candidates:
                _, _, self.escape_move = min(candidates, key=lambda candidate: candidate[:2])
                self.escape_steps = 3
                self.idle_decisions = 0
                self.next_firing_search = 0.0
        if self.escape_steps:
            if attack_mode and score(self.escape_move, command_seconds) != -float("inf"):
                move, blocked, escaping = self.escape_move, False, True
                self.escape_steps -= 1
            else:
                self.escape_steps = 0
        if not escaping and attack_mode and not selected.hit:
            if self.firing_target != target.identifier:
                self.firing_goal = None
                self.firing_target = target.identifier
            if self.firing_goal is not None and math.dist((x, y), self.firing_goal) < 6:
                self.firing_goal = None
            if self.firing_goal is None and state.captured_at >= self.next_firing_search:
                self.firing_goal = firing_destination(state, target, age)
                self.next_firing_search = state.captured_at + .5
            if self.firing_goal is not None:
                # Plan with the same wall clearance that the command validator
                # uses, so a rejected corner step cannot reverse local steering.
                route = exit_action(replace(state, destination=self.firing_goal, exit_direction=Direction.STOP),
                                    clearance=movement_clearance)
                # Follow one short command before re-reading the native state;
                # requiring a straight .25s path rejects valid corner turns.
                if route.move is not Direction.STOP and score(route.move, command_seconds) != -float("inf"):
                    move, blocked, routing = route.move, False, True
        else:
            self.firing_goal = None
        # Ten unchanged native observations (~0.5s at the default cadence)
        # trigger active rule recovery.
        recovering = False
        if self.idle_decisions >= 10 and target is not None:
            safe_moves = [d for d in Direction if d is not Direction.STOP and score(d) != -float("inf")]
            if move is Direction.STOP and safe_moves:
                move = max(safe_moves, key=score)
                blocked = False
            recovering = move is not Direction.STOP
        # Cooldown may let the player move before the shot is actually spawned.
        if target is not None and state.combat is not None:
            wait = max(0.0, state.combat.shot_wait - age)
            mx, my = move.value
            speed = state.combat.diagonal_speed if mx and my else state.combat.move_speed
            shift_time = min(wait, .05)
            shifted = solutions(replace(state, enemies=(target,)), age,
                                shift=(mx * speed * shift_time, my * speed * shift_time)) if shift_time and move is not Direction.STOP else ()
            if shifted:
                aim = shifted[0].direction if shifted[0].hit else Direction.STOP
        reason = ("all movement candidates rejected by collision/safety checks" if blocked else
                  "route around blockers to a clear firing position" if routing else
                  "predictive 8-way fire / 0.25s avoidance / safe loot")
        if recovering:
            reason = "idle recovery: active safe movement; " + reason
        if escaping:
            reason = "oscillation recovery: move out of repeated path; " + reason
        if routing:
            reason += "; " + route.reason
        if aim is Direction.STOP:
            reason += "; no predicted clear hit"
        return Action(move, aim, valid_for=command_seconds if routing or escaping else .12,
                      reason=reason, use_item=use_item)

    @staticmethod
    def _use_held_item(state):
        native = state.native
        if type(native) is not dict or type(native.get("held_item")) is not int:
            return False
        kind = native["held_item"]
        effects, scalars = native.get("effects"), native.get("scalars")
        if not 2 <= kind <= 10 or type(effects) is not list or len(effects) != 11 or type(scalars) is not list or len(scalars) != 28:
            return False
        if scalars[11] > 0 or scalars[22] > 0:  # death/pickup animation
            return False
        if kind == 8:  # Extra life, if a game version stores it instead of applying it immediately.
            return True
        threats = state.enemies + state.bullets
        gap = min((math.dist(state.player.box.center, t.box.center) - state.player.box.radius - t.box.radius
                   for t in threats), default=float("inf"))
        urgent = gap < state.player.box.radius * 2
        if kind == 9:  # Teleport/confusion: reserve it for immediate danger.
            return urgent and scalars[10] <= 0
        if kind == 4:  # Screen nuke: enough enemies, or immediate danger.
            return bool(state.enemies) and (len(state.enemies) >= 3 or urgent)
        if effects[kind] > 0 or kind == 5 and scalars[20] > 0:
            return False
        return bool(state.enemies)  # Timed weapon/speed/zombie buffs during combat.
