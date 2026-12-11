"""User-run predictive shooting contracts; never sends native input."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prairieking.ballistics import Shot, overlap_time, solutions
from prairieking.navigation import exit_action, firing_destination
from prairieking.policy import RulePolicy
from prairieking.state import Box, Combat, TacticalAction, Direction, GameState, Scene, Track


class ShootingTests(unittest.TestCase):
    def state(self, target):
        patterns = tuple((d, ((0, 0, d.value[0] * 100, d.value[1] * 100),))
                         for d in Direction if d is not Direction.STOP)
        return GameState(1, 100, 500, 500, Scene.BATTLE,
                         Track(0, "player", Box(0, 0, 12, 12), 1), enemies=(target,),
                         combat=Combat(0, 0, 0, .3, 1, 180, 120, patterns))

    def test_aim_leads_a_crossing_enemy_instead_of_its_current_position(self):
        target = Track(1, "enemy", Box(100, 46, 12, 12), 1, 0, -50)
        shot = solutions(self.state(target))[0]
        self.assertTrue(shot.hit)
        self.assertIs(shot.direction, Direction.RIGHT)
        stationary = solutions(self.state(replace(target, vy=0)))[0]
        self.assertFalse(stationary.direction is Direction.RIGHT and stationary.hit)

    def test_walk_blockers_are_distinct_from_bullet_blockers(self):
        target = Track(1, "enemy", Box(100, 0, 12, 12), 1)
        state = replace(self.state(target), obstacles=(Box(40, -20, 10, 50),))
        self.assertTrue(solutions(state)[0].hit)
        blocked = replace(state, shot_obstacles=state.obstacles)
        self.assertFalse(solutions(blocked)[0].hit)

    def test_collisions_are_checked_after_the_first_game_tick(self):
        self.assertIsNone(overlap_time(0, 0, 480, 0, Box(1, -5, 2, 10)))
        self.assertIsNotNone(overlap_time(0, 0, 480, 0, Box(16, -5, 12, 10)))

    def blocked_state(self):
        patterns = tuple((d, ((12, 12, d.value[0] * 480, d.value[1] * 480),))
                         for d in Direction if d is not Direction.STOP)
        wall = Box(336, 240, 48, 240)
        return GameState(1, 100, 768, 768, Scene.BATTLE,
                         Track(0, "player", Box(108, 348, 24, 24), 1),
                         enemies=(Track(1, "enemy", Box(612, 348, 48, 48), 1),),
                         obstacles=(wall,), shot_obstacles=(wall,), tile_size=48,
                         combat=Combat(108, 348, 0, .3, 1, 180, 120, patterns))

    def test_blocked_last_enemy_gets_reachable_firing_position(self):
        state = self.blocked_state()
        target = state.enemies[0]
        self.assertFalse(solutions(state)[0].hit)
        goal = firing_destination(state, target)
        self.assertIsNotNone(goal)
        x, y = state.player.box.center
        self.assertTrue(solutions(state, shift=(goal[0] - x, goal[1] - y))[0].hit)
        action = RulePolicy().choose(state, age=0)
        self.assertIsNot(action.move, Direction.STOP)
        self.assertIn("route around blockers", action.reason)

    def test_forced_firing_route_keeps_same_native_input_for_every_tactic(self):
        decision = RulePolicy().plan(self.blocked_state(), age=0)
        self.assertIn("route around blockers", decision.actions[0].reason)
        self.assertFalse(decision.rl_effective)
        self.assertTrue(all(decision.action_for(tactic) == decision.actions[0] for tactic in TacticalAction))

    def test_sealed_wall_never_produces_a_firing_route(self):
        state = self.blocked_state()
        wall = Box(336, 0, 48, 768)
        state = replace(state, obstacles=(wall,), shot_obstacles=(wall,))
        self.assertIsNone(firing_destination(state, state.enemies[0]))

    def test_native_wall_contact_does_not_reject_escape_from_boss_cover(self):
        # User's world=0/wave=4 failure: player centre (408,177),
        # cover begins at y=192; native input is consumed but old padding
        # rejected every direction at t=0, before considering an escape.
        state = self.blocked_state()
        wall = Box(384, 192, 48, 48)
        state = replace(state, player=Track(0, "player", Box(396, 165, 24, 24), 1),
                        enemies=(Track(9, "enemy", Box(384, 624, 48, 48), 1, health=12),),
                        obstacles=(wall,), shot_obstacles=(wall,),
                        combat=replace(state.combat, sprite_x=396, sprite_y=165))
        self.assertFalse(solutions(state)[0].hit)
        action = RulePolicy().choose(state, age=0)
        self.assertIsNot(action.move, Direction.STOP)
        self.assertNotIn(action.move, (Direction.DOWN, Direction.DOWN_LEFT, Direction.DOWN_RIGHT))
        self.assertIn("route around blockers", action.reason)

    def test_new_wall_padding_still_rejects_moving_further_into_cover(self):
        state = self.blocked_state()
        wall = Box(384, 192, 48, 48)
        state = replace(state, player=Track(0, "player", Box(396, 166, 24, 24), 1),
                        enemies=(Track(9, "enemy", Box(384, 624, 48, 48), 1, health=12),),
                        obstacles=(wall,), shot_obstacles=(wall,),
                        combat=replace(state.combat, sprite_x=396, sprite_y=166))
        action = RulePolicy().choose(state, age=0)
        self.assertIsNot(action.move, Direction.STOP)
        self.assertNotIn(action.move, (Direction.DOWN, Direction.DOWN_LEFT, Direction.DOWN_RIGHT))

    def test_ten_unchanged_observations_force_a_safe_nonstop_rule_action(self):
        state = replace(self.blocked_state(), obstacles=(), shot_obstacles=())
        policy = RulePolicy()
        policy.run_key = state.run_key
        policy.last_position = state.player.box.center
        policy.idle_decisions = 9
        shot = Shot(state.enemies[0], Direction.RIGHT, True, 0, 1, 100)
        with patch("prairieking.policy.solutions", return_value=(shot,)), patch(
                "prairieking.policy.alignment_error", side_effect=lambda _s, _t, shift, _a: 0 if shift == (0, 0) else 10000):
            action = policy.choose(state, age=0)
        self.assertIsNot(action.move, Direction.STOP)
        self.assertIn("idle recovery", action.reason)

    def test_repeated_positions_trigger_safe_escape_only_without_combat_progress(self):
        base = replace(self.blocked_state(), obstacles=(), shot_obstacles=())
        target = Track(6, "enemy", Box(144, 576, 48, 48), 1, health=30)
        for making_progress in (False, True):
            with self.subTest(making_progress=making_progress):
                policy = RulePolicy()
                with patch("prairieking.policy.firing_destination", return_value=None), patch(
                        "prairieking.policy.solutions",
                        side_effect=lambda state, *_a, **_kw: (
                            Shot(state.enemies[0], Direction.DOWN, False, 50, .5, -50),)):
                    for index in range(12):
                        x = (288, 299)[index % 2]
                        state = replace(base, captured_at=100 + index * .05,
                                        player=Track(0, "player", Box(x, 375, 24, 24), 1),
                                        enemies=(replace(target, health=30 - index if making_progress else 30),))
                        action = policy.choose(state, age=0)
                        self.assertEqual("oscillation recovery" in action.reason, index == 11 and not making_progress)
                    if not making_progress:
                        self.assertIn(action.move, (Direction.UP, Direction.DOWN))
                        self.assertEqual(action.valid_for, .05)
                        box = state.player.box
                        moved = replace(state.player, box=replace(box, y=box.y + 9 * action.move.value[1]))
                        continued = policy.choose(replace(state, player=moved), age=0)
                        self.assertIs(continued.move, action.move)
                        self.assertIn("oscillation recovery", continued.reason)
                        threat = Track(7, "enemy", replace(moved.box, x=moved.box.x + 20), 1)
                        dodging = policy.choose(replace(state, player=moved, enemies=(target, threat)), age=0)
                        self.assertNotIn("oscillation recovery", dodging.reason)

    def test_corner_alignment_uses_short_command_and_retains_routing_target(self):
        state = self.blocked_state()
        target = Track(6, "enemy", Box(384, 120, 48, 48), 1, health=1)
        other = Track(7, "enemy", Box(620, 120, 48, 48), 1, health=1)
        state = replace(state, player=Track(0, "player", Box(381, 448, 24, 24), 1),
                        enemies=(target, other),
                        obstacles=(Box(336, 432, 48, 48), Box(432, 432, 48, 48)),
                        combat=replace(state.combat, sprite_x=381, sprite_y=448))
        policy = RulePolicy()
        policy.run_key = state.run_key
        policy.target_id = policy.firing_target = target.identifier
        policy.firing_goal = (408, 408)
        shots = (Shot(target, Direction.UP, False, 50, 2, -50),
                 Shot(other, Direction.UP_RIGHT, False, 0, 2, -20))
        with patch("prairieking.policy.solutions", return_value=shots):
            action = policy.choose(state, age=0, command_seconds=.05)
        # Align right by one 3-tick command; a straight .25s projection
        # would cross the right-hand wall and reject this valid first step.
        self.assertIs(action.move, Direction.RIGHT)
        self.assertEqual(action.valid_for, .05)
        self.assertEqual(policy.target_id, target.identifier)
        self.assertIn("route around blockers", action.reason)

    def test_logged_fence_corner_uses_combat_clearance_before_turning_left(self):
        # The input log reports sprite positions. This geometry fixture uses
        # a 24x24 box inset by 12 pixels; the log did not include the full map.
        base = self.blocked_state()
        wall = Box(240, 336, 48, 48)
        target = Track(6, "enemy", Box(120, 576, 48, 48), 1, health=1)
        goal = (168, 600)
        for tactic in TacticalAction:
            policy = RulePolicy()
            policy.run_key = ()
            policy.target_id = policy.firing_target = target.identifier
            policy.firing_goal = goal
            # Both logged horizontal positions must first move below the
            # fence's combat margin, then turn left after clearing its corner.
            for sprite_x, sprite_y, expected in ((287.75, 374.5, Direction.DOWN),
                                               (299, 374.5, Direction.DOWN),
                                               (287.75, 385.75, Direction.LEFT)):
                with self.subTest(tactic=tactic, position=(sprite_x, sprite_y)):
                    state = replace(base, run_key=(), enemies=(target,),
                                    player=Track(0, "player", Box(int(sprite_x) + 12, int(sprite_y) + 12, 24, 24), 1),
                                    obstacles=(wall,), shot_obstacles=(wall,),
                                    combat=replace(base.combat, sprite_x=sprite_x,
                                                   sprite_y=sprite_y, move_speed=225))
                    shot = Shot(target, Direction.DOWN, False, 50, .5, -50)
                    with patch("prairieking.policy.solutions", return_value=(shot,)):
                        action = policy.choose(state, age=0, command_seconds=.05, tactic=tactic)
                    self.assertIs(action.move, expected)
                    self.assertIn("route around blockers", action.reason)
                    self.assertEqual(action.valid_for, .05)
                    self.assertEqual(policy.firing_goal, goal)

    def test_firing_destination_skips_excluded_goal_and_finds_alternate_tile(self):
        state = self.blocked_state()
        target = state.enemies[0]
        first = firing_destination(state, target)
        self.assertIsNotNone(first)
        second = firing_destination(state, target, excluded=(first,))
        self.assertIsNotNone(second)
        self.assertNotEqual(second, first)

    def test_detour_into_new_cell_keeps_firing_goal_without_crediting_revisits(self):
        state = self.blocked_state()
        policy = RulePolicy()
        policy.run_key = state.run_key
        policy.target_id = policy.firing_target = state.enemies[0].identifier
        policy.firing_goal = (120, 456)
        policy.goal_closest, policy.goal_stalled = 48, 19
        policy.firing_route_cells.add((2, 8))
        # Moving around cover enters (2, 7), farther from the final firing point.
        policy.choose(state, age=0)
        self.assertEqual(policy.firing_goal, (120, 456))
        self.assertEqual(policy.goal_stalled, 0)
        policy.choose(state, age=0)
        self.assertEqual(policy.goal_stalled, 1)

    def test_arrived_firing_point_without_clear_shot_is_excluded_on_replan(self):
        state = self.blocked_state()
        policy = RulePolicy()
        policy.run_key = state.run_key
        policy.target_id = policy.firing_target = state.enemies[0].identifier
        goal = (120, 360)
        state = replace(state, player=replace(state.player, box=Box(108, 340, 24, 24)),
                        combat=replace(state.combat, sprite_y=340))
        policy.firing_goal = goal
        self.assertFalse(solutions(state)[0].hit)
        action = policy.choose(state, age=0)
        self.assertIs(action.move, Direction.DOWN)  # 8px remains, one 9px command gets closer.
        self.assertEqual(policy.firing_goal, goal)
        state = replace(state, player=replace(state.player, box=Box(108, 349, 24, 24)),
                        combat=replace(state.combat, sprite_y=349))
        policy.choose(state, age=0)
        self.assertIn(goal, policy.blocked_firing_goals)
        self.assertIsNotNone(policy.firing_goal)
        self.assertNotEqual(policy.firing_goal, goal)

    def test_stalled_and_overshooting_firing_route_blacklists_failed_goal(self):
        base = self.blocked_state()
        target = Track(6, "enemy", Box(528, 384, 48, 48), 1, health=5)
        wall = Box(96, 424, 48, 48)
        goal = (120.0, 408.0)
        alternate = (168.0, 312.0)
        # Stationary wall push (position=(55, 386.5) -> center (79, 410), waypoint=(79, 408))
        # and 9px vertical overshoot (386.5 <-> 377.5) must both escape and blacklist.
        for mode in ("stationary", "overshoot"):
            with self.subTest(mode=mode):
                policy = RulePolicy()
                policy.run_key = base.run_key
                policy.target_id = policy.firing_target = target.identifier
                policy.firing_goal = goal
                shot = Shot(target, Direction.RIGHT, False, 50, .5, -50)

                def search(_state, _target, _age, *, excluded=()):
                    return alternate if goal in excluded else goal

                with patch("prairieking.policy.solutions", return_value=(shot,)), patch(
                        "prairieking.policy.firing_destination", side_effect=search):
                    action = None
                    for index in range(12):
                        py = 386.5 if mode == "stationary" else (386.5, 377.5)[index % 2]
                        state = replace(base, captured_at=100 + index * .05, enemies=(target,),
                                        obstacles=(wall,), shot_obstacles=(wall,),
                                        player=Track(0, "player", Box(67, int(py + 12), 24, 24), 1),
                                        combat=replace(base.combat, sprite_x=55, sprite_y=py, move_speed=180))
                        action = policy.choose(state, age=0, command_seconds=.05)
                        if index == 0:
                            self.assertIs(action.move, Direction.UP)
                            self.assertIn("waypoint=(79, 408)", action.reason)
                    self.assertIn("oscillation recovery", action.reason)
                    self.assertIn(goal, policy.blocked_firing_goals)
                    self.assertIsNot(action.move, Direction.UP)
                    # After finishing the 3 escape steps, routing must pick the alternate goal.
                    px, py = 67, 398 if mode == "stationary" else 389
                    for step in range(3):
                        mx, my = action.move.value
                        px += mx * 9
                        py += my * 9
                        state = replace(base, captured_at=101 + step * .05, enemies=(target,),
                                        obstacles=(wall,), shot_obstacles=(wall,),
                                        player=Track(0, "player", Box(px, py, 24, 24), 1),
                                        combat=replace(base.combat, sprite_x=px - 12,
                                                       sprite_y=py - 12, move_speed=180))
                        action = policy.choose(state, age=0, command_seconds=.05)
                    self.assertEqual(policy.firing_goal, alternate)


class NavigationTests(unittest.TestCase):
    """Fixed observations only; no game stepping, simulator or native input."""

    def route_state(self, x, y, destination=(72, 408), obstacles=()):
        return GameState(1, 100, 768, 768, Scene.BATTLE,
                         Track(0, "player", Box(x - 12, y - 12, 24, 24), 1),
                         obstacles=obstacles, destination=destination,
                         exit_direction=Direction.STOP, tile_size=48)

    def test_logged_vertical_oscillation_pair_both_follow_the_route_left(self):
        for y in (307, 318):
            with self.subTest(y=y):
                self.assertIs(exit_action(self.route_state(213, y)).move, Direction.LEFT)

    def test_rule_teacher_follows_the_logged_route_instead_of_reversing_alignment(self):
        target = Track(6, "enemy", Box(216, 552, 48, 48), 1, health=1)
        patterns = tuple((d, ((0, 0, d.value[0] * 480, d.value[1] * 480),))
                         for d in Direction if d is not Direction.STOP)
        policy = RulePolicy()
        policy.run_key = ()
        policy.target_id = policy.firing_target = target.identifier
        policy.firing_goal = (72, 408)
        for y in (307, 318):
            state = replace(self.route_state(213, y), destination=None, enemies=(target,),
                            combat=Combat(201, y - 12, 0, .3, 1, 225, 150, patterns))
            shot = Shot(target, Direction.DOWN, False, 50, .5, -50)
            with patch("prairieking.policy.solutions", return_value=(shot,)):
                action = policy.choose(state, age=0, command_seconds=.05)
            self.assertIs(action.move, Direction.LEFT)
            self.assertIn("waypoint=", action.reason)
            self.assertEqual(policy.firing_goal, (72, 408))

    def test_horizontal_oscillation_pair_both_follow_the_route_up(self):
        for x in (307, 318):
            with self.subTest(x=x):
                state = self.route_state(x, 213, destination=(312, 72))
                self.assertIs(exit_action(state).move, Direction.UP)

    def test_corner_still_requires_alignment_when_the_offset_leg_hits_a_wall(self):
        wall = Box(144, 240, 48, 48)
        self.assertIs(exit_action(self.route_state(213, 299, obstacles=(wall,))).move, Direction.DOWN)
        self.assertIs(exit_action(self.route_state(213, 310, obstacles=(wall,))).move, Direction.LEFT)

    def test_route_allows_escape_from_existing_wall_padding(self):
        state = self.route_state(200, 300.5, destination=(216, 312),
                                 obstacles=(Box(144, 240, 48, 48),))
        self.assertIs(exit_action(state).move, Direction.RIGHT)

    def test_clear_grid_centres_do_not_allow_crossing_a_thin_transit_wall(self):
        state = self.route_state(216, 360, destination=(312, 360),
                                 obstacles=(Box(238, 0, 4, 768),))
        self.assertIs(exit_action(state).move, Direction.STOP)
        self.assertIn("route is blocked", exit_action(state).reason)


if __name__ == "__main__":
    unittest.main()
