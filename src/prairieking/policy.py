"""A small, inspectable starter policy; not a complete Prairie King strategy."""

import math
import time
from dataclasses import replace
from itertools import product

from .state import Action, Box, Direction, Pickup, RuleParams, Scene, TacticalAction, TacticalContext, TacticalDecision, Track
from .navigation import (BULLET_WARNING, SHOP_CONTACT, ShopDecision, boss_position_cost, can_hit_from, closest_distance,
                         exit_action, firing_destination, has_firing_clearance)
from .ballistics import alignment_error, overlap_time, solutions

BULLET_DODGE = .35
BULLET_HORIZON = .55
BOSS_REPLAN_INTERVAL = .15


def contact_box(player, threat):
    """Bounds for the threat's centre relative to the player's centre."""
    width, height = player.width + threat.width, player.height + threat.height
    return Box(-width / 2, -height / 2, width, height)


def contact_time(rx, ry, vx, vy, bounds, duration):
    # overlap_time uses a strict upper bound. Include the last native tick.
    hit = overlap_time(rx, ry, vx, vy, bounds, limit=math.nextafter(duration, math.inf))
    return math.inf if hit is None else hit


def stationary_contact(player, threat, duration):
    x, y = player.center
    tx, ty = threat.box.center
    return contact_time(tx - x, ty - y, threat.vx, threat.vy, contact_box(player, threat.box), duration)


def _contact_during_step(player, threat, vx, vy, duration, horizon):
    """Check both holding position and taking one command, then stopping."""
    x, y = player.center
    tx, ty = threat.box.center
    rx, ry = tx - x, ty - y
    bounds = contact_box(player, threat.box)
    if contact_time(rx, ry, threat.vx, threat.vy, bounds, horizon) <= horizon:
        return True
    dx, dy = threat.vx - vx, threat.vy - vy
    if contact_time(rx, ry, dx, dy, bounds, duration) <= duration:
        return True
    # Both windows are whole native ticks. Keep the last one inside the contact test.
    remaining = (round(horizon * 60) - round(duration * 60)) / 60
    return contact_time(rx + dx * duration, ry + dy * duration, threat.vx, threat.vy, bounds, remaining) <= remaining


def _bullet_sweep(bullets, vx, vy, motion_time):
    """Minimum short and full gaps while moving, then standing at the endpoint."""
    short_gap = full_gap = math.inf
    travel = min(motion_time, BULLET_HORIZON)
    for rx, ry, bx, by, radius, bounds in bullets:
        start = 0.0
        for dx, dy, end in ((bx - vx, by - vy, travel), (bx, by, BULLET_HORIZON)):
            duration = end - start
            if duration <= 0:
                continue
            ttc = start + contact_time(rx, ry, dx, dy, bounds, duration)
            gap = closest_distance(rx, ry, dx, dy, duration) - radius
            full_gap = min(full_gap, gap, 0.0 if ttc <= BULLET_HORIZON else math.inf)
            if start < BULLET_DODGE:
                if end > BULLET_DODGE:
                    gap = closest_distance(rx, ry, dx, dy, BULLET_DODGE - start) - radius
                short_gap = min(short_gap, gap, 0.0 if ttc <= BULLET_DODGE else math.inf)
            rx, ry = rx + dx * duration, ry + dy * duration
            start = end
    return short_gap, full_gap


class RulePolicy:
    def __init__(self, move_speed=140.0, horizon=0.25, *, params=None):
        self.params = RuleParams() if params is None else params
        if not math.isfinite(move_speed) or move_speed <= 0:
            raise ValueError("Move speed must be finite and positive")
        if not math.isfinite(horizon) or not 0 < horizon <= 1:
            raise ValueError("Prediction horizon must be in (0, 1]")
        self.move_speed = move_speed
        self.horizon = horizon
        self.run_key = None
        self._reset_recovery()
        self.shop = ShopDecision()

    def _reset_recovery(self):
        self._reset_battle_recovery()
        self._reset_exit_recovery()

    def _reset_battle_recovery(self):
        self.target_id = self.firing_goal = self.firing_target = None
        self.keep_until = self.next_firing_search = 0.0
        self.attack_target_id, self.attack_keep_until = None, 0.0
        self.idle_decisions = 0
        self.last_position = self.previous_distinct_position = None
        self.enemy_health = {}
        self.escape_move = Direction.STOP
        self.escape_steps = 0
        self.last_move = Direction.STOP
        self.blocked_firing_goals = set()
        self.firing_route_cells = set()
        self.goal_closest = math.inf
        self.goal_stalled = 0
        self.no_damage_steps = 0
        self.distant_goal = None
        self.distant_index = 0
        self.distant_positions = set()
        self.distant_idle = 0

    def _reset_exit_recovery(self):
        self.exit_anchor = self.exit_last_position = None
        self.exit_travel_x = self.exit_travel_y = 0.0
        self.exit_escape_order = None
        self.exit_last_move = self.exit_escape_move = Direction.STOP
        self.exit_stuck_steps = self.exit_escape_steps = self.exit_escape_index = 0

    def _recover_exit(self, state, action, command_seconds, progression=(), safe_move=None):
        if action.reason.endswith(SHOP_CONTACT):
            self._reset_exit_recovery()
            return action

        box = state.player.box
        position = box.center
        displacement = math.dist(position, self.exit_anchor) if self.exit_anchor else 0
        if self.exit_anchor is None or displacement >= 24:
            self._reset_exit_recovery()
            self.exit_anchor = position
        else:
            self.exit_stuck_steps = min(self.exit_stuck_steps + 1, 6)
            self.exit_travel_x += abs(position[0] - self.exit_last_position[0])
            self.exit_travel_y += abs(position[1] - self.exit_last_position[1])
            # Six desktop snapshots may span just six ticks (18 px), not
            # the 18 ticks of six training requests. Don't interrupt a clean leg.
            if (self.exit_stuck_steps >= 6 and displacement >= 6
                    and math.dist(position, self.exit_last_position) >= 1
                    and displacement >= .9 * (self.exit_travel_x + self.exit_travel_y)):
                self._reset_exit_recovery()
                self.exit_anchor = position

        speed = state.combat.move_speed if state.combat is not None else self.move_speed
        distance = speed * command_seconds

        def can_escape(direction):
            if safe_move is not None and not safe_move(direction):
                return False
            dx, dy = direction.value
            x, y = box.x + dx * distance, box.y + dy * distance
            return not any(min(box.x, x) < p.x + p.width and max(box.x, x) + box.width > p.x
                           and min(box.y, y) < p.y + p.height and max(box.y, y) + box.height > p.y
                           for p in progression)

        if self.exit_escape_steps and not can_escape(self.exit_escape_move):
            self.exit_escape_steps = 0
        if self.exit_stuck_steps >= 6 and not self.exit_escape_steps:
            stationary = math.dist(position, self.exit_last_position) < 1
            if self.exit_escape_order is None:
                # Try crossing the repeated path first. Keep the order through blocked retries.
                if self.exit_travel_y > self.exit_travel_x + 1:
                    self.exit_escape_order = (Direction.LEFT, Direction.RIGHT, Direction.DOWN, Direction.UP)
                elif self.exit_travel_x > self.exit_travel_y + 1:
                    self.exit_escape_order = (Direction.DOWN, Direction.UP, Direction.LEFT, Direction.RIGHT)
                else:
                    self.exit_escape_order = (Direction.DOWN, Direction.LEFT, Direction.RIGHT, Direction.UP)
            directions = self.exit_escape_order
            for offset in range(len(directions)):
                index = (self.exit_escape_index + offset) % len(directions)
                direction = directions[index]
                if (stationary and direction is self.exit_last_move) or not can_escape(direction):
                    continue
                self.exit_escape_move = direction
                self.exit_escape_steps = 6
                self.exit_escape_index = (index + 1) % len(directions)
                self.exit_stuck_steps = 0
                break
        if self.exit_escape_steps:
            self.exit_escape_steps -= 1
            action = replace(action, move=self.exit_escape_move, valid_for=command_seconds,
                             reason=f"exit recovery {self.exit_escape_move.name.lower()}; {action.reason}")

        self.exit_last_position, self.exit_last_move = position, action.move
        return action

    def choose(self, state, *, age=None, command_seconds=.05, tactic=None):
        return self.plan(state, age=age, command_seconds=command_seconds).action_for(tactic)

    def _distant_route(self, state, clearance, command_seconds, geometry):
        position = state.player.box.center
        tile = state.tile_size
        if self.distant_goal is not None:
            cell = tuple(int(value // (tile / 8)) for value in position)
            self.distant_idle = self.distant_idle + 1 if cell in self.distant_positions else 0
            self.distant_positions.add(cell)
            if math.dist(position, self.distant_goal) <= tile / 5 or self.distant_idle >= 20:
                self.distant_goal = None

        def route_to(goal):
            route = exit_action(replace(state, destination=goal, exit_direction=Direction.STOP),
                                clearance=clearance)
            metrics = geometry(route.move, command_seconds)
            return (route if route.move is not Direction.STOP and metrics is not None
                    and metrics[0] > 0 and metrics[4] > 0 else None)

        if self.distant_goal is not None:
            return route_to(self.distant_goal)

        points = ((.5, .5), (.25, .25), (.75, .25), (.75, .75), (.25, .75))
        for _ in points:
            fx, fy = points[self.distant_index]
            self.distant_index = (self.distant_index + 1) % len(points)
            goal = fx * state.width, fy * state.height
            if math.dist(position, goal) < 3 * tile:
                continue
            route = route_to(goal)
            if route is not None:
                self.distant_goal = goal
                self.distant_positions.clear()
                self.distant_idle = 0
                return route
        return None

    def tactical_action(self, state, decision, tactic, *, command_seconds):
        """Refine a selected PPO shot without changing which frames require a decision."""
        action = decision.action_for(tactic)
        if tactic is None or tactic.movement_mode is not TacticalAction.AGGRESSIVE_AIM:
            return action
        return self._refine_aim(state, decision, action, command_seconds)

    def _refine_aim(self, state, decision, action, command_seconds):
        context = decision.context
        if (not context.attack_mode or not context.clear_hit or action.aim is Direction.STOP
                or state.combat is None or state.combat.shot_wait > command_seconds
                or sum(gap > 0 for gap in context.clearance) <= 1
                or all(other.move is action.move for other in decision.actions)):
            return action

        player = state.player.box
        mx, my = action.move.value
        speed = state.combat.diagonal_speed if mx and my else state.combat.move_speed
        vx, vy = mx * speed, my * speed
        for enemy in state.enemies:
            gap = math.dist(player.center, enemy.box.center) - player.radius - enemy.box.radius
            if gap <= 3.5 * player.radius or _contact_during_step(player, enemy, vx, vy, command_seconds, .35):
                return action
        if any(_contact_during_step(player, bullet, vx, vy, command_seconds, .30) for bullet in state.bullets):
            return action

        shift = vx * state.combat.shot_wait, vy * state.combat.shot_wait
        options = solutions(state, shift=shift, preferred=self.attack_target_id, aggressive=True,
                            close_threat_weight=self.params.close_threat_weight,
                            closing_speed_weight=self.params.closing_speed_weight)
        best = max(options, key=lambda shot: shot.utility, default=None)
        if best is None:
            return action
        if state.captured_at < self.attack_keep_until:
            best = next((shot for shot in options if shot.target.identifier == self.attack_target_id
                         and shot.utility >= best.utility - 12), best)
        if best.target.identifier != self.attack_target_id:
            self.attack_target_id, self.attack_keep_until = best.target.identifier, state.captured_at + .18
        if best.direction is action.aim:
            return action
        return replace(action, aim=best.direction, aim_target_id=best.target.identifier)

    def residual_action(self, state, decision, vector, *, command_seconds, dps_aim):
        baseline = decision.action_for(None)
        if vector is None or decision.residual is None:
            return baseline
        values = tuple(map(float, vector))
        if len(values) != 5 or not all(-1 <= v <= 1 for v in values):
            raise ValueError("Expected five bounded residual controls")
        if not any(values):
            return baseline
        action = decision.residual(values)
        if dps_aim and values[1] > .5:
            return self._refine_aim(state, decision, action, command_seconds)
        return action

    def plan(self, state, *, age=None, command_seconds=.05, residual=False):
        if not math.isfinite(command_seconds) or not 0 < command_seconds <= .2:
            raise ValueError("Native command duration must be between 0 and 200ms")
        clearing = state.scene is Scene.EXIT
        if self.run_key != state.run_key:
            self.run_key = state.run_key
            self._reset_recovery()
        if not clearing or state.player is None:
            self._reset_exit_recovery()
        if state.scene is not Scene.BATTLE or state.player is None or not state.enemies:
            self._reset_battle_recovery()
        if state.scene not in (Scene.BATTLE, Scene.EXIT) or state.player is None:
            return TacticalDecision((Action(reason="waiting for a unique player and battle anchor"),))
        player = state.player
        x, y = player.box.center
        tile = state.tile_size or max(player.box.width, player.box.height)
        threats = state.enemies + state.bullets
        native = state.native if type(state.native) is dict else {}
        held = native.get("held_item", -1)
        loot = self._rank_loot(state, native)
        hold_pickup = next((p for p in loot if clearing or
                            p.reachable and (p.value or p.kind == 8 or held < 2)), None)
        loot_pickup = next((p for p in loot if p.reachable), None)
        hold_target = hold_pickup.track if hold_pickup is not None else None
        loot_target = loot_pickup.track if loot_pickup is not None else None
        can_use = not clearing and self._can_use_item(native)
        vulnerable = can_use and native["scalars"][10] <= 0
        combat_buff = bool(state.enemies) and (
            can_use and held in (2, 3, 5, 6, 7)
            or vulnerable and (held == 10 or held == 4 and len(state.enemies) >= 3)
        )
        swap_kinds = (2, 3, 4, 7, 9, 10) if len(state.enemies) >= 2 else (4, 9, 10)
        swap_pickup = (next((p for p in loot if p.reachable and p.kind in swap_kinds
                             and math.dist((x, y), p.track.box.center) <= 3 * tile), None)
                       if not clearing and bool(state.enemies) and can_use and held >= 2 and not combat_buff else None)
        if clearing:
            self.target_id = None
            if hold_target is None:
                previous_choice = self.shop.choice
                action = self.shop.choose(state, command_seconds=command_seconds) or exit_action(state)
                if previous_choice != self.shop.choice:
                    self._reset_exit_recovery()
                action = self._recover_exit(state, action, command_seconds)
                return TacticalDecision((action,), TacticalContext(loot=loot))
            # Progression rewards can change rooms on contact. Collect ordinary
            # drops first, without crossing one on the way to another pickup.
            progression = tuple(Box(p["x"] - tile / 2, p["y"] - tile / 2, tile, tile)
                                for p in native.get("pickups", ()) if p.get("kind") in (-1, -2, -3))
            state = replace(state, obstacles=state.obstacles + progression)
        position = x, y
        last_position = self.last_position
        stationary = last_position is not None and math.dist(position, last_position) < 1
        oscillating = (not stationary and self.previous_distinct_position is not None
                       and math.dist(position, self.previous_distinct_position) < 1)
        health = {enemy.identifier: enemy.health for enemy in state.enemies}
        damage_or_kill = self.enemy_health.keys() - health.keys() or any(
            current < old for identifier, current in health.items()
            if current is not None and (old := self.enemy_health.get(identifier)) is not None)
        if not clearing and health:
            self.no_damage_steps = 0 if damage_or_kill else self.no_damage_steps + 1
        if damage_or_kill:
            self.idle_decisions = self.escape_steps = 0
            self.blocked_firing_goals.clear()
            self.goal_stalled = 0
            self.distant_goal = None
            self.distant_index = 0
            self.distant_positions.clear()
            self.distant_idle = 0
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
        params = self.params
        shots = solutions(state, age, preferred=self.target_id, close_threat_weight=params.close_threat_weight,
                          closing_speed_weight=params.closing_speed_weight)
        contacts = {e.identifier: stationary_contact(player.box, e, self.horizon) for e in state.enemies}
        enemy_ttc = min(contacts.values(), default=math.inf)
        aim = Direction.STOP
        target = None
        selected = None
        if shots:
            def urgent_hit(shot):
                return shot.hit and contacts.get(shot.target.identifier, math.inf) <= .25

            selected = max(shots, key=lambda shot: (shot.hit, urgent_hit(shot), shot.utility))
            previous = next((s for s in shots if s.target.identifier == self.target_id), None)
            following_route = self.firing_goal is not None and self.firing_target == self.target_id
            if (previous is not None and previous.hit == selected.hit
                    and urgent_hit(previous) == urgent_hit(selected)
                    and (following_route or state.captured_at < self.keep_until and previous.utility >= selected.utility - 12)):
                selected = previous
            if self.no_damage_steps >= 60 and not selected.hit:
                selected = min(shots, key=lambda shot: math.dist(position, shot.target.box.center))
            if selected.target.identifier != self.target_id:
                self.target_id, self.keep_until = selected.target.identifier, state.captured_at + .18
            target = selected.target
            # Do not keep firing through a confirmed wall while lining up.
            aim = selected.direction if selected.hit else Direction.STOP
        bullets = []
        warning_ttc = bullet_distance = math.inf
        for bullet in state.bullets:
            bx, by = bullet.box.center
            bounds = contact_box(player.box, bullet.box)
            bullet_distance = min(bullet_distance, math.hypot(bx - x, by - y) - player.box.radius - bullet.box.radius)
            bullets.append((bx - x, by - y, bullet.vx, bullet.vy, player.box.radius + bullet.box.radius, bounds))
            warning_ttc = min(warning_ttc, contact_time(bx - x, by - y, bullet.vx, bullet.vy, bounds, BULLET_WARNING))
        bullet_ttc = warning_ttc if warning_ttc <= .30 else math.inf
        ttc = min(enemy_ttc, bullet_ttc)
        attack_mode = (target is not None and warning_ttc > BULLET_WARNING
                       and has_firing_clearance(state, x, y, self.horizon))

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

        stop_bullet_short, stop_bullet_full = (
            _bullet_sweep(bullets, 0.0, 0.0, 0.0) if bullets else (math.inf, math.inf)
        )

        def geometry(direction, motion_time, *, allow_tight=False):
            dx, dy = direction.unit
            if state.combat is not None:
                speed = state.combat.move_speed if 0 in direction.value else state.combat.diagonal_speed * math.sqrt(2)
            else:
                speed = self.move_speed
            clearance = float("inf")
            future_clearance = float("inf")
            for fraction in (0.0, 0.5, 1.0):
                t = self.horizon * fraction
                # A short navigation command stops for the remainder of the
                # risk horizon. Threats are still predicted for the full .25s.
                travel = min(t, motion_time)
                px = x + dx * speed * travel
                py = y + dy * speed * travel
                if not (min_x <= px <= max_x and min_y <= py <= max_y):
                    return None
                for left, right, top, bottom, allowed_depth in wall_limits:
                    if min(px - left, right - px, py - top, bottom - py) > allowed_depth + 1e-7:
                        return None
                for threat in state.enemies:
                    tx, ty = threat.box.center
                    distance = math.hypot(px - tx - threat.vx * t,
                                          py - ty - threat.vy * t)
                    gap = distance - player.box.radius - threat.box.radius
                    clearance = min(clearance, gap)
                    if fraction == 1.0:
                        future_clearance = min(future_clearance, gap)
            vx, vy = dx * speed, dy * speed
            short_gap, bullet_gap = _bullet_sweep(bullets, vx, vy, motion_time)
            if bullets and direction is not Direction.STOP and motion_time > command_seconds:
                step_short, step_full = _bullet_sweep(bullets, vx, vy, command_seconds)
                if stop_bullet_short > 0 and step_short <= 0:
                    short_gap = min(short_gap, step_short)
                if stop_bullet_full > 0 and step_full <= 0:
                    bullet_gap = min(bullet_gap, step_full)
            clearance = min(clearance, short_gap)
            future_clearance = min(future_clearance, bullet_gap)
            endpoint_x = x + vx * motion_time
            endpoint_y = y + vy * motion_time
            if attack_mode and not allow_tight and clearance <= player.box.radius:
                return None
            return clearance, future_clearance, endpoint_x, endpoint_y, bullet_gap

        boss = target is not None and target.native_kind < 0
        if boss:
            bx, by = target.box.center
            boss_center = bx + target.vx * self.horizon, by + target.vy * self.horizon
        crowded = len(state.enemies) >= 3
        projected = [(e.box.center[0] + e.vx * .6, e.box.center[1] + e.vy * .6,
                      player.box.radius + e.box.radius) for e in state.enemies]
        space_cache = {}
        alignment = {}

        def space_score(metrics):
            clearance, future_clearance, endpoint_x, endpoint_y, bullet_gap = metrics
            edge_x = min(endpoint_x, state.width - endpoint_x)
            edge_y = min(endpoint_y, state.height - endpoint_y)
            edge = min(edge_x, edge_y)
            # Limit the steering force only. Collision checks still cover every enemy.
            pressure = sorted((gap for tx, ty, radii in projected
                               if (gap := params.crowd_radius + radii - math.hypot(endpoint_x - tx, endpoint_y - ty)) > 0),
                              reverse=True)
            crowd_penalty = sum(pressure[:3]) + .5 * sum(pressure[3:6])
            centre = math.hypot(endpoint_x - state.width / 2, endpoint_y - state.height / 2)
            safety_score = (clearance + future_clearance * 0.3 + min(edge, 96) * 0.12
                            + min(edge_x + edge_y, 240) * 0.06 - crowd_penalty * params.crowd_weight
                            - max(0.0, 96 - bullet_gap) * params.bullet_gap_weight)
            if crowded:
                safety_score += min(edge, 144) * params.swarm_edge_weight - centre * params.swarm_center_weight
            return safety_score, edge, centre

        def balanced_loot_weight(pickup, dist):
            if pickup is None:
                return .55
            if pickup.kind == 8:
                return 1.8
            if pickup.strong or pickup.value == 5 or pickup.remaining_ms <= 2500:
                return 1.15
            near_limit = 1.5 * tile if crowded else 2.5 * tile
            if dist <= near_limit:
                return 1.0
            return .55

        def score(metrics, mode, pursuit, delta=None, pursuit_pickup=None):
            if metrics is None:
                return -math.inf
            clearance, _, endpoint_x, endpoint_y, bullet_gap = metrics
            if metrics not in space_cache:
                space_cache[metrics] = space_score(metrics)
            safety_score, edge, centre = space_cache[metrics]
            # Keep repositioning even with a clear shot. In danger, clearance dominates.
            cost = boss_position_cost(state, endpoint_x, endpoint_y, boss_center) if boss and attack_mode else 0
            if mode is TacticalAction.KITE_CENTER:
                return safety_score + min(edge, 144) * .35 - centre * .50 - cost * .8
            steer = 0.
            if delta is not None:
                safety_score *= math.exp(.7 * delta[0])
                if delta[0] > 0:
                    steer = delta[0] * (.40 * min(edge, 180) - .18 * centre)
                if delta[3]:
                    dx, dy = endpoint_x - x, endpoint_y - y
                    q = 2 * (dy >= 0) + (dx >= 0)
                    rx, ry = x - state.width / 2, y - state.height / 2
                    length = math.hypot(rx, ry) * math.hypot(dx, dy)
                    if length:
                        tangent_unit = (rx * dy - ry * dx) / length
                        steer += 45 * delta[3] * tangent_unit / (1 + .2 * quadrants[q])
            loot_scale = 1. if delta is None else (0. if delta[2] < -.7 and not urgent else math.exp(.8 * delta[2]))
            if not attack_mode:
                value = safety_score + steer
                if (mode is TacticalAction.BALANCED and retreat_loot and clearance >= min_loot_clearance
                        and bullet_gap > bullet_margin):
                    gain = pickup_distance - math.dist((endpoint_x, endpoint_y), battle_target.box.center)
                    bonus = params.balanced_near_loot * (1.5 if high_value_loot else 1.)
                    value += bonus * max(0, gain) * loot_scale
                return value
            if metrics not in alignment:
                alignment[metrics] = alignment_error(state, selected, (endpoint_x - x, endpoint_y - y), age) if selected else 0.0
            if mode is TacticalAction.AGGRESSIVE_AIM:
                aim_weight, loot_weight = 2.2, .25
            elif mode is TacticalAction.PRIORITY_LOOT:
                aim_weight, loot_weight = .5, 2.0
            else:
                aim_weight = .9
                loot_weight = balanced_loot_weight(pursuit_pickup, pickup_distance)
            safety_weight = .22 if crowded else .15
            if delta is not None:
                aim_weight *= math.exp(.7 * delta[1])
            value = safety_score * safety_weight - alignment[metrics] * aim_weight - cost * 1.25 + steer
            if loot_safe and pursuit is not None:
                value -= math.dist((endpoint_x, endpoint_y), pursuit.box.center) * loot_weight * loot_scale
            elif (mode is TacticalAction.BALANCED and incidental and clearance >= min_loot_clearance
                  and bullet_gap > bullet_margin):
                # Reward only actual progress, never penalize an otherwise safer retreat.
                gain = pickup_distance - math.dist((endpoint_x, endpoint_y), battle_target.box.center)
                bonus = params.balanced_near_loot * (1.5 if high_value_loot else 1.)
                value += bonus * max(0, gain) * loot_scale
            return value

        positions = {direction: geometry(direction, self.horizon) for direction in Direction}
        enemy_distance = min((math.dist(position, e.box.center) - player.box.radius - e.box.radius
                              for e in state.enemies), default=math.inf)
        distance = min(enemy_distance, bullet_distance)
        # STOP already sweeps the entire bullet horizon without player motion.
        stop_metrics = positions[Direction.STOP]
        loot_safe = (attack_mode and enemy_distance > 3 * player.box.radius
                     and stop_metrics is not None and stop_metrics[4] > 2.5 * player.box.radius)
        battle_pickup = hold_pickup
        swap_use = False
        if not clearing and threats:
            if combat_buff and loot_pickup is not None:
                battle_pickup = loot_pickup
            elif loot_safe and swap_pickup is not None and (hold_pickup is None or hold_pickup.kind != 8):
                battle_pickup = swap_pickup
                swap_use = math.dist(position, swap_pickup.track.box.center) <= 1.5 * tile
        battle_target = battle_pickup.track if battle_pickup is not None else None
        high_value_loot = battle_pickup is not None and (
            battle_pickup.kind == 8 or battle_pickup.strong or battle_pickup.value == 5
        )
        bullet_margin = 1.5 * player.box.radius
        pickup_distance = math.dist(position, battle_target.box.center) if battle_target else math.inf
        incidental = (attack_mode and not loot_safe and enemy_ttc > .25 and stop_metrics is not None
                      and stop_metrics[4] > bullet_margin and battle_target is not None
                      and pickup_distance <= 4 * tile)
        retreat_loot = (not attack_mode and enemy_ttc > .25 and stop_metrics is not None
                        and stop_metrics[4] > bullet_margin and battle_target is not None
                        and pickup_distance <= 2.5 * tile)
        if incidental or retreat_loot:
            min_loot_clearance = max(p[0] for p in positions.values() if p is not None) - player.box.radius / 2
        context = TacticalContext(attack_mode, bool(selected and selected.hit),
                                  tuple(-math.inf if p is None else p[0] for direction, p in positions.items()
                                        if direction is not Direction.STOP), distance, ttc, loot,
                                  selected.target.identifier if selected and selected.hit else None)
        auto_use = can_use and held == 8

        if not threats:
            routes = {}

            def collect(target, use_item):
                if target is None or not state.tile_size:
                    return Action(reason="no visible threats or reachable loot", use_item=use_item)
                if target not in routes:
                    routes[target] = exit_action(replace(state, destination=target.box.center, exit_direction=Direction.STOP))
                route = routes[target]
                return replace(route, valid_for=command_seconds, use_item=use_item,
                               reason=("collect remaining drops before exit; " if clearing else "safe loot path; ") + route.reason)

            if clearing:
                action = self._recover_exit(state, collect(hold_target, False), command_seconds, progression)
                return TacticalDecision((action,), context)
            replacement = next((p.track for p in loot if p.reachable and not p.value
                                and 2 <= p.kind <= 10 and p.kind != 8), None)
            baseline = collect(hold_target, auto_use)
            if residual:
                # Do not abandon uncontested loot. Allow spending an item to make room.
                if replacement and can_use and not auto_use:
                    use = collect(replacement, True)
                    return TacticalDecision((baseline, use), context, baseline,
                                            lambda values: use if values[4] > .5 else baseline)
                return TacticalDecision((baseline,), context, baseline)
            actions = []
            for tactic in TacticalAction:
                use_item = can_use and (held == 8 or tactic.use_now and replacement is not None)
                target = loot_target if tactic.movement_mode is TacticalAction.PRIORITY_LOOT else hold_target
                if use_item and replacement is not None:
                    target = replacement
                actions.append(collect(target, use_item))
            return TacticalDecision(tuple(actions), context, baseline)

        def rule_score(direction, motion_time=None):
            metrics = positions[direction] if motion_time is None else geometry(direction, motion_time)
            return score(metrics, TacticalAction.BALANCED, battle_target, pursuit_pickup=battle_pickup)

        move = max(Direction, key=rule_score)
        blocked = positions[move] is None
        if blocked:
            move = Direction.STOP
        # Alignment alone can prefer standing on a ray which a fence blocks.
        # Reposition using actual projectile blockers, rather than waiting for
        # a stationary final enemy to walk into a reachable firing line.
        routing = False
        escaping = False
        distant_recovery = state.tile_size > 0 and self.no_damage_steps >= 150
        takeover = distant_recovery or (self.no_damage_steps >= 60 and selected is not None and not selected.hit)
        stuck_push = stationary and self.last_move is not Direction.STOP
        if not takeover and attack_mode and (oscillating or stuck_push) and self.idle_decisions >= 10 and not self.escape_steps:
            # Leave the repeated segment or blocked wall sideways when possible.
            # Blacklist the active firing goal so we do not immediately route back into the same corner.
            if self.firing_goal is not None:
                self.blocked_firing_goals.add(self.firing_goal)
            dx, dy = (self.last_move.value if stuck_push
                      else (x - last_position[0], y - last_position[1]))
            candidates = []
            for direction in (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT):
                if stuck_push and direction is self.last_move:
                    continue
                mx, my = direction.value
                away = mx * dx + my * dy
                if not stuck_push and away < 0:
                    continue
                safety = rule_score(direction, command_seconds)
                if safety != -float("inf"):
                    candidates.append((abs(away) if stuck_push else away, -safety, direction))
            if candidates:
                _, _, self.escape_move = min(candidates, key=lambda candidate: candidate[:2])
                self.escape_steps = 3
                self.idle_decisions = 0
                self.next_firing_search = 0.0
        if takeover:
            self.escape_steps = 0
        if self.escape_steps:
            if attack_mode and rule_score(self.escape_move, command_seconds) != -float("inf"):
                move, blocked, escaping = self.escape_move, False, True
                self.escape_steps -= 1
            else:
                self.escape_steps = 0
        if (not escaping and not distant_recovery and (attack_mode or takeover)
                and selected is not None and not selected.hit and state.tile_size > 0):
            if self.firing_target != target.identifier:
                self.firing_goal = None
                self.firing_target = target.identifier
                self.blocked_firing_goals.clear()
                self.goal_closest, self.goal_stalled = math.inf, 0
                self.next_firing_search = 0.0
            if boss and self.firing_goal is not None and not can_hit_from(state, target, self.firing_goal, age):
                # A moving boss can expose this lane again. Don't blacklist it.
                self.firing_goal = None
                self.goal_closest, self.goal_stalled = math.inf, 0
                self.next_firing_search = min(self.next_firing_search, state.captured_at + BOSS_REPLAN_INTERVAL)
            if self.firing_goal is not None:
                goal_distance = math.dist((x, y), self.firing_goal)
                cell = int(x // state.tile_size), int(y // state.tile_size)
                new_cell = cell not in self.firing_route_cells
                self.firing_route_cells.add(cell)
                gx, gy = self.firing_goal
                half_step = state.combat.move_speed * command_seconds / 2
                if max(abs(x - gx), abs(y - gy)) <= half_step:
                    # No full cardinal command can bring us closer and the actual shot still misses.
                    self.blocked_firing_goals.add(self.firing_goal)
                    self.firing_goal = None
                    self.goal_closest, self.goal_stalled = math.inf, 0
                    self.next_firing_search = 0.0
                elif new_cell or goal_distance < self.goal_closest - .5:
                    self.goal_closest = min(self.goal_closest, goal_distance)
                    self.goal_stalled = 0
                else:
                    self.goal_stalled += 1
                    if self.goal_stalled >= 20:
                        self.blocked_firing_goals.add(self.firing_goal)
                        self.firing_goal = None
                        self.goal_closest, self.goal_stalled = math.inf, 0
                        self.next_firing_search = 0.0
            if self.firing_goal is None and state.captured_at >= self.next_firing_search:
                self.firing_route_cells.clear()
                self.firing_goal = firing_destination(state, target, age, excluded=self.blocked_firing_goals)
                self.goal_closest = math.dist((x, y), self.firing_goal) if self.firing_goal is not None else math.inf
                self.goal_stalled = 0
                self.next_firing_search = state.captured_at + (BOSS_REPLAN_INTERVAL if boss else .5)
            if self.firing_goal is not None:
                # Plan with the same wall clearance that the command validator
                # uses, so a rejected corner step cannot reverse local steering.
                route = exit_action(replace(state, destination=self.firing_goal, exit_direction=Direction.STOP),
                                    clearance=movement_clearance, arrival_radius=0)
                # Follow one short command before re-reading the native state;
                # requiring a straight .25s path rejects valid corner turns.
                metrics = geometry(route.move, command_seconds)
                bullet_clear = not bullets or (metrics is not None and metrics[4] > (0 if takeover else player.box.radius))
                opposite = (boss and bullets and self.last_move is not Direction.STOP
                            and route.move.value == (-self.last_move.value[0], -self.last_move.value[1]))
                if route.move is not Direction.STOP and metrics is not None and metrics[0] > 0 and bullet_clear and not opposite:
                    move, blocked, routing = route.move, False, True
                elif boss and bullets and (not bullet_clear or opposite):
                    self.firing_goal = None
                    self.goal_closest, self.goal_stalled = math.inf, 0
                    self.next_firing_search = max(self.next_firing_search, state.captured_at + BOSS_REPLAN_INTERVAL)
        else:
            self.firing_goal = None
            self.goal_closest, self.goal_stalled = math.inf, 0
        if distant_recovery:
            route = self._distant_route(state, movement_clearance, command_seconds, geometry)
            if route is not None:
                move, blocked, routing = route.move, False, True
        if takeover and not routing:
            safe_short = [(direction, metrics) for direction in Direction if direction is not Direction.STOP
                          and (metrics := geometry(direction, command_seconds)) is not None and metrics[0] > 0]
            if safe_short:
                move, blocked = max(safe_short, key=lambda entry: entry[1][:2])[0], False
        # Ten unchanged native observations (~0.5s at the default cadence)
        # trigger active rule recovery.
        recovering = False
        if self.idle_decisions >= 10 and target is not None:
            safe_moves = [d for d in Direction if d is not Direction.STOP and rule_score(d) != -float("inf")]
            if move is Direction.STOP and safe_moves:
                move = max(safe_moves, key=rule_score)
                blocked = False
            recovering = move is not Direction.STOP
        has_safe_move = any(d is not Direction.STOP and p is not None and p[0] > 0 for d, p in positions.items())
        unfreezing = False
        if not clearing and not routing and not escaping and not takeover and not has_safe_move and move is Direction.STOP:
            stop_short = geometry(Direction.STOP, command_seconds, allow_tight=True)
            short_candidates = [(d, m) for d in Direction if d is not Direction.STOP
                                and (m := geometry(d, command_seconds, allow_tight=True)) is not None]
            if short_candidates:
                positive = [(d, m) for d, m in short_candidates if m[0] > 0]
                if positive:
                    best_dir, best_metrics = max(positive, key=lambda entry: space_score(entry[1])[0])
                    if blocked or stop_short is None or stop_short[0] <= 0 or best_metrics[0] > stop_short[0] + 1.0:
                        move, blocked, unfreezing = best_dir, False, True
                else:
                    best_dir, best_metrics = max(short_candidates,
                                                 key=lambda entry: (entry[1][0], space_score(entry[1])[0]))
                    if blocked or stop_short is None or best_metrics[0] > stop_short[0] + 1.0:
                        move, blocked, unfreezing = best_dir, False, True
        self.last_move = move
        reason = ("all movement candidates rejected by collision/safety checks" if blocked else
                  "route around blockers to a clear firing position" if routing else
                  "predictive 8-way fire / enemy avoidance / bullet sweep / safe loot")
        if unfreezing:
            reason = "tight-space short-step escape; " + reason
        if recovering:
            reason = "idle recovery: active safe movement; " + reason
        if escaping:
            reason = "oscillation recovery: move out of repeated path; " + reason
        if distant_recovery:
            reason = f"distant recovery; waypoint={self.distant_goal}" + (f"; {route.reason}" if routing else "")
        elif routing:
            reason += (f"; target={target.identifier}, health={target.health}, firing_goal={self.firing_goal}; "
                       + route.reason)
        if takeover:
            reason = f"no-damage recovery ({self.no_damage_steps} steps); " + reason
        imminent = bullet_ttc <= .14 or enemy_ttc <= .20 and distance <= player.box.radius * 2.5
        survival_item = vulnerable and held in (2, 3, 4, 7, 9, 10)
        required_use = auto_use or survival_item and imminent
        auto_use = required_use or combat_buff or swap_use
        confined = (survival_item and not imminent and sum(c > 0 for c in context.clearance) <= 2
                    and (bullet_ttc <= .22 or (not has_safe_move and (not attack_mode or enemy_ttc <= .25))
                         or sum(math.dist(position, e.box.center) <= 120 for e in state.enemies) >= 3))
        short_move = routing or escaping or takeover or unfreezing
        aims = {}

        def action_for(direction, use_item):
            if confined and not use_item:
                path = geometry(direction, command_seconds, allow_tight=unfreezing) if short_move else positions[direction]
                use_item = path is None or path[0] <= player.box.radius / 2
            if direction not in aims:
                # The shot may spawn after the player starts moving.
                adjusted_aim = aim
                if target is not None and state.combat is not None and direction is not Direction.STOP:
                    shift_time = min(max(0, state.combat.shot_wait - age), command_seconds)
                    if shift_time:
                        mx, my = direction.value
                        speed = state.combat.diagonal_speed if mx and my else state.combat.move_speed
                        shifted = solutions(replace(state, enemies=(target,)), age,
                                            shift=(mx * speed * shift_time, my * speed * shift_time),
                                            close_threat_weight=params.close_threat_weight,
                                            closing_speed_weight=params.closing_speed_weight)
                        if shifted:
                            adjusted_aim = shifted[0].direction if shifted[0].hit else Direction.STOP
                aims[direction] = adjusted_aim
            shot = aims[direction]
            return Action(direction, shot, valid_for=command_seconds if short_move else .12,
                          reason=reason + ("; no predicted clear hit" if shot is Direction.STOP else ""),
                          use_item=use_item)

        if clearing:
            def safe_escape(direction):
                metrics = geometry(direction, command_seconds)
                return metrics is not None and metrics[0] > 0

            action = self._recover_exit(state, action_for(move, auto_use), command_seconds, progression, safe_escape)
            return TacticalDecision((action,), context)
        safe = {d: p for d, p in positions.items() if p is not None and p[0] > 0}
        emergency = vulnerable and held in (4, 9) and (distance < 2 * player.box.radius or bullet_ttc <= .22)
        fixed_move = short_move or blocked or recovering or not safe
        if residual and fixed_move:
            return TacticalDecision((action_for(move, auto_use or emergency),), context)
        if residual:
            # Only rank already safe moves. The zero vector uses the same arithmetic as BALANCED.
            quadrants = [0] * 4
            for enemy in state.enemies:
                ex, ey = enemy.box.center
                quadrants[2 * (ey >= y) + (ex >= x)] += 1
            urgent = battle_pickup is not None and (battle_pickup.kind == 8 or battle_pickup.remaining_ms <= 1000)

            def select(delta):
                direction = max(safe, key=lambda d: score(safe[d], TacticalAction.BALANCED, battle_target, delta,
                                                          pursuit_pickup=battle_pickup))
                item = delta[4] if delta is not None else 0.
                use = required_use or emergency or ((combat_buff or swap_use) and item >= -.5) or (can_use and item > .5)
                return action_for(direction, use)

            baseline = select(None)
            # Extremal controls witness a real input choice. Do not train on forced frames.
            extremes = (-1., 1.)
            probes = product(extremes, extremes if attack_mode else (0.,),
                             extremes if battle_target and (attack_mode or retreat_loot) else (0.,),
                             extremes)
            for probe in probes:
                alt = select((*probe, 0.))
                if alt != baseline:
                    return TacticalDecision((baseline, alt), context, baseline, select)
            if can_use:
                alt = select((0., 0., 0., 0., -1. if baseline.use_item else 1.))
                if alt != baseline:
                    return TacticalDecision((baseline, alt), context, baseline, select)
            return TacticalDecision((baseline,), context, baseline)
        if fixed_move:
            fixed = action_for(move, auto_use)
            actions = (fixed,)
            if not takeover and can_use and not fixed.use_item:
                use = replace(fixed, use_item=True)
                actions = (fixed,) * 4 + (use,) * 4
        else:
            actions = []
            for tactic in TacticalAction:
                use_item = auto_use or can_use and tactic.use_now
                mode = tactic.movement_mode
                pursuit = loot_target if mode is TacticalAction.PRIORITY_LOOT else battle_target
                pursuit_item = loot_pickup if mode is TacticalAction.PRIORITY_LOOT else battle_pickup
                selected_move = max(safe, key=lambda direction: score(safe[direction], mode, pursuit,
                                                                      pursuit_pickup=pursuit_item))
                actions.append(action_for(selected_move, use_item))
        baseline = replace(actions[0], use_item=True) if emergency else actions[0]
        return TacticalDecision(tuple(actions), context, baseline)

    @staticmethod
    def _can_use_item(native):
        kind = native.get("held_item")
        effects, scalars = native.get("effects"), native.get("scalars")
        if (type(kind) is not int or not 2 <= kind <= 10 or type(effects) is not list or len(effects) != 11
                or type(scalars) is not list or len(scalars) != 28):
            return False
        return scalars[11] <= 0 and scalars[22] <= 0 and effects[kind] <= 0 and not (kind == 5 and scalars[20] > 0)

    def _rank_loot(self, state, native):
        speed = state.combat.move_speed if state.combat is not None else self.move_speed
        tile = state.tile_size or max(state.player.box.width, state.player.box.height)
        centre = state.player.box.center
        pickups = []
        for item in native.get("pickups", ()):
            kind, value = item["kind"], item["value"]
            if value not in (1, 5) and not 2 <= kind <= 10:
                continue
            ttl = item["remaining_ms"]
            travel_ms = max(0, math.dist((item["x"], item["y"]), centre) - tile / 2) * 1000 / max(1, speed)
            track = Track(item["id"], "coin" if value else "item",
                          Box(item["x"] - tile / 2, item["y"] - tile / 2, tile, tile), 1)
            pickups.append(Pickup(track, kind, value, ttl, ttl > 0 and speed > 0 and ttl >= travel_ms))
        if "pickups" not in native:
            pickups.extend(Pickup(coin, 0, 1, 15000, True) for coin in state.coins)

        def priority(pickup):
            rank = 4 if pickup.kind == 8 else 3 if pickup.strong else 2 if pickup.value == 5 else 1 if pickup.value else 2
            distance = math.dist(centre, pickup.track.box.center)
            slack = pickup.remaining_ms - max(0, distance - tile / 2) * 1000 / max(1, speed)
            return not pickup.reachable, -rank, min(2000, slack) if pickup.reachable else 2000, distance, pickup.track.identifier

        return tuple(sorted(pickups, key=priority))
