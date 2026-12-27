"""User-run predictive shooting contracts; never sends native input."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prairieking.ballistics import Shot, overlap_time, solutions
from prairieking.navigation import can_hit_from, exit_action, firing_destination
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

    def test_aggressive_same_ray_bonus_is_capped_and_cannot_cross_a_wall(self):
        enemies = tuple(Track(i, "enemy", Box(40 * i, 0, 12, 12), 1) for i in range(1, 5))
        arena = replace(self.state(enemies[0]), enemies=enemies)
        usual = solutions(arena)[0]
        self.assertAlmostEqual(solutions(arena, aggressive=True)[0].utility - usual.utility, 4)
        wall = replace(arena, shot_obstacles=(Box(65, -2, 4, 16),))
        self.assertAlmostEqual(solutions(wall, aggressive=True)[0].utility, usual.utility)

    def test_spread_cannot_borrow_another_pellets_alignment_for_a_line_bonus(self):
        first = Track(1, "enemy", Box(40, 0, 12, 12), 1)
        second = Track(2, "enemy", Box(80, 20, 12, 12), 1)
        base = self.state(first)
        pattern = ((Direction.RIGHT, ((0, 0, 100, 0), (0, 10, 100, 0))),)
        arena = replace(base, enemies=(first, second), combat=replace(base.combat, shot_patterns=pattern))
        self.assertEqual(solutions(arena, aggressive=True)[0], solutions(arena)[0])

    def test_only_attack_modes_can_take_the_alternative_and_danger_disables_it(self):
        base = self.blocked_state()
        right = Track(1, "enemy", Box(246, 342, 48, 48), 1)
        down = Track(2, "enemy", Box(102, 486, 48, 48), 1)
        behind = Track(3, "enemy", Box(102, 558, 48, 48), 1)
        arena = replace(base, enemies=(right, down, behind), obstacles=(), shot_obstacles=())
        policy = RulePolicy()
        standard = policy.plan(arena, age=0)
        original_lock = policy.target_id, policy.keep_until
        # Keep one movement choice distinct, independent of incidental movement score ties.
        actions = list(standard.actions)
        actions[TacticalAction.KITE_CENTER] = replace(actions[TacticalAction.KITE_CENTER], move=Direction.UP)
        for tactic in (TacticalAction.AGGRESSIVE_AIM, TacticalAction.AGGRESSIVE_AIM_USE_NOW):
            actions[tactic] = replace(actions[tactic], move=Direction.RIGHT, use_item=tactic.use_now)
        decision = replace(standard, actions=tuple(actions))
        attack = TacticalAction.AGGRESSIVE_AIM
        for tactic in TacticalAction:
            expected = decision.action_for(tactic)
            if tactic.movement_mode is attack:
                self.assertIs(expected.aim, Direction.RIGHT)
                expected = replace(expected, aim=Direction.DOWN, aim_target_id=2)
            self.assertEqual(policy.tactical_action(arena, decision, tactic, command_seconds=.05), expected)
        self.assertEqual((policy.target_id, policy.keep_until), original_lock)

        # The slower enemy only reaches us if we move towards it, after the command ends.
        incoming = replace(right, vx=-360)
        crossing = replace(right, vx=-315)
        bullet = Track(4, "bullet", Box(200, 356, 8, 8), 1, vx=-300)
        cooling = replace(arena, combat=replace(arena.combat, shot_wait=.051))
        trapped = replace(decision, context=replace(decision.context, clearance=(1,) + (-1,) * 7))
        fixed = replace(decision, actions=(decision.action_for(attack),) * 8)
        with patch("prairieking.policy.solutions") as rescore:
            for state, plan in ((replace(arena, enemies=(incoming, down, behind)), decision),
                                (replace(arena, enemies=(crossing, down, behind)), decision),
                                (replace(arena, bullets=(bullet,)), decision),
                                (cooling, decision), (arena, trapped), (arena, fixed)):
                self.assertEqual(policy.tactical_action(state, plan, attack, command_seconds=.05),
                                 plan.action_for(attack))
            boundary = replace(arena, enemies=(replace(right, vx=-275), down, behind))
            self.assertEqual(policy.tactical_action(boundary, decision, attack, command_seconds=.1),
                             decision.action_for(attack))  # Contact on tick 21.
            rescore.assert_not_called()

    def test_closing_heavy_enemy_outscores_distant_one_hit_target(self):
        base = self.blocked_state()
        close = Track(2, "enemy", Box(156, 336, 48, 48), 1, vx=-120, health=4)
        far = Track(3, "enemy", Box(96, 111, 48, 48), 1, health=1)
        arena = replace(base, enemies=(far, close), obstacles=(), shot_obstacles=())
        near_shot, far_shot = solutions(arena, 0)
        self.assertTrue(near_shot.hit and far_shot.hit)
        self.assertGreater(near_shot.utility, far_shot.utility)
        self.assertIs(RulePolicy().choose(arena, age=0).aim, Direction.RIGHT)
        covered = replace(arena, shot_obstacles=(Box(137, 310, 8, 100),))
        self.assertIs(RulePolicy().choose(covered, age=0).aim, Direction.UP)

    def test_close_threat_bonus_is_capped_and_respects_cover(self):
        base = self.blocked_state()
        close = Track(2, "enemy", Box(156, 336, 48, 48), 1, vx=-120, health=4)
        far = Track(3, "enemy", Box(96, 111, 48, 48), 1, health=1)
        arena = replace(base, enemies=(far, close), obstacles=(), shot_obstacles=(Box(137, 310, 8, 100),))
        low = solutions(arena, close_threat_weight=.04, closing_speed_weight=0)[0]
        near, clear = solutions(arena, close_threat_weight=.40, closing_speed_weight=.12)
        self.assertAlmostEqual(near.utility - low.utility, 65 - (280 - 60) * .04)
        self.assertFalse(near.hit)
        self.assertTrue(clear.hit)
        self.assertGreater(clear.utility, near.utility)

    def test_imminent_hit_breaks_route_lock_but_a_blocked_shot_does_not(self):
        base = self.blocked_state()
        old = base.enemies[0]
        rush = Track(2, "enemy", Box(96, 276, 48, 48), 1, vy=120, health=4)
        arena = replace(base, enemies=(old, rush), obstacles=(), shot_obstacles=())
        for hit, expected in ((True, Direction.UP), (False, Direction.RIGHT)):
            policy = RulePolicy()
            policy.run_key = arena.run_key
            policy.target_id = policy.firing_target = old.identifier
            policy.firing_goal = (240, 360)
            policy.keep_until = arena.captured_at + .18
            shots = (Shot(old, Direction.RIGHT, True, 0, 1, 100),
                     Shot(rush, Direction.UP, hit, 0, .05, 99 if hit else 200))
            with patch("prairieking.policy.solutions", return_value=shots):
                self.assertIs(policy.choose(arena, age=0).aim, expected)

    def test_balanced_collects_only_nearby_drops_without_losing_clearance(self):
        base = self.blocked_state()
        near = replace(base.enemies[0], box=Box(192, 336, 48, 48))
        arena = replace(base, enemies=(near,), obstacles=(), shot_obstacles=())

        def move(x, y, tactic=TacticalAction.BALANCED):
            coin = Track(3, "coin", Box(x - 6, y - 6, 12, 12), 1)
            state = replace(arena, coins=(coin,))
            return RulePolicy().choose(state, age=0, tactic=tactic).move

        with patch("prairieking.policy.alignment_error", return_value=0):
            self.assertIs(move(120, 480), Direction.DOWN)
            self.assertIsNot(move(120, 560), Direction.DOWN)
            self.assertLessEqual(move(210, 360).value[0], 0)
            for tactic in (TacticalAction.AGGRESSIVE_AIM, TacticalAction.PRIORITY_LOOT):
                self.assertIs(move(120, 480, tactic), move(120, 240, tactic))

    def test_crowded_upper_edge_favours_open_centre_when_aim_is_equal(self):
        base = self.blocked_state()
        enemies = tuple(Track(i, "enemy", Box(x - 24, 99, 48, 48), 1)
                        for i, x in enumerate((60, 708, 748), 1))
        arena = replace(base, player=replace(base.player, box=Box(372, 111, 24, 24)),
                        combat=replace(base.combat, sprite_x=372, sprite_y=111),
                        obstacles=(), shot_obstacles=(), enemies=enemies)
        with patch("prairieking.policy.alignment_error", return_value=0):
            self.assertIs(RulePolicy().choose(arena, age=0).move, Direction.DOWN)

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

    def test_fast_bullet_crosses_between_clear_samples(self):
        # Relative speed 660 px/s. At both 0 and 125 ms the boxes are clear.
        bullet = Track(3, "bullet", Box(174, 356, 8, 8), 1, -480, 0)
        state = replace(self.blocked_state(), bullets=(bullet,), obstacles=(), shot_obstacles=())
        context = RulePolicy().plan(state, age=0).context
        right = list(Direction)[1:].index(Direction.RIGHT)
        self.assertLess(context.clearance[right], 0)

    def test_fast_bullet_between_samples_triggers_perpendicular_dodge(self):
        bullet = Track(3, "bullet", Box(152, 370, 8, 8), 1, -600, 0)
        state = replace(self.blocked_state(), enemies=(), bullets=(bullet,), obstacles=())
        player = state.player.box
        for t in (0, .125, .25):
            self.assertGreater(abs(36 + bullet.vx * t), player.radius + bullet.box.radius)
        self.assertEqual(bullet.box.center[0] + bullet.vx * .06, player.center[0])
        self.assertLess(bullet.box.y, player.y + player.height)
        decision = RulePolicy().plan(state, age=0)
        self.assertLessEqual(decision.context.threat_ttc, .06)
        self.assertIs(decision.action_for(TacticalAction.BALANCED).move, Direction.UP)

    def test_safe_loot_gate_blocks_greedy_loot_under_midrange_pressure(self):
        base = self.blocked_state()
        far = replace(base.enemies[0], box=Box(432, 336, 48, 48))
        near = replace(far, box=Box(192, 336, 48, 48))
        coin = Track(2, "coin", Box(114, 494, 12, 12), 1)
        # Passes the .40s firing check but crosses the player's centre at .49s.
        incoming = Track(3, "bullet", Box(116, 62, 8, 8), 1, 0, 600)
        arena = replace(base, enemies=(far,), obstacles=(), shot_obstacles=())

        def move(state):
            decision = RulePolicy().plan(state, age=0)
            self.assertTrue(decision.context.attack_mode)
            return decision.action_for(TacticalAction.PRIORITY_LOOT).move

        for state in (replace(arena, enemies=(near,)), replace(arena, bullets=(incoming,))):
            self.assertIs(move(replace(state, coins=(coin,))), move(state))
        self.assertIs(move(replace(arena, coins=(coin,))), Direction.DOWN)
        self.assertIsNot(move(arena), Direction.DOWN)

    def test_safe_dodge_saves_item_unless_explicitly_requested(self):
        bullet = Track(3, "bullet", Box(282, 356, 8, 8), 1, -600, 0)
        native = {"held_item": 9, "effects": [0] * 11, "scalars": [0] * 28}
        state = replace(self.blocked_state(), enemies=(), bullets=(bullet,), native=native)
        decision = RulePolicy().plan(state, age=0)
        self.assertGreater(decision.context.threat_ttc, .22)
        self.assertGreater(sum(c > 0 for c in decision.context.clearance), 2)
        for tactic in (None, TacticalAction.BALANCED):
            action = decision.action_for(tactic)
            self.assertNotEqual(action.move.value[1], 0)
            self.assertFalse(action.use_item)
        self.assertTrue(decision.action_for(TacticalAction.BALANCED_USE_NOW).use_item)

    def test_urgent_sheriff_badge_triggers_on_imminent_bullet_and_two_exit_surround(self):
        base = self.blocked_state()
        bullet = Track(3, "bullet", Box(208, 356, 8, 8), 1, -600, 0)
        enemies = tuple(replace(base.enemies[0], identifier=i, box=Box(x - 24, y - 24, 48, 48))
                        for i, (x, y) in enumerate(((120, 302), (178, 360), (202, 294)), 1))
        for kind in (9, 10):  # Smoke bomb and sheriff badge.
            native = {"held_item": kind, "effects": [0] * 11, "scalars": [0] * 28}
            incoming = replace(base, enemies=(), bullets=(bullet,), native=native)
            trapped = replace(base, enemies=enemies, obstacles=(Box(74, 359, 2, 2),), native=native)
            dodge = RulePolicy().plan(incoming, age=0)
            crowd = RulePolicy().plan(trapped, age=0)
            self.assertTrue(any(c > 0 for c in dodge.context.clearance))
            self.assertLessEqual(dodge.context.threat_ttc, .14)
            self.assertEqual(crowd.context.threat_ttc, float("inf"))
            self.assertEqual(sum(c > 0 for c in crowd.context.clearance), 2)
            for tactic in (None, TacticalAction.BALANCED):
                self.assertTrue(dodge.action_for(tactic).use_item)
                self.assertTrue(crowd.action_for(tactic).use_item)
            native["effects"][kind] = 100
            self.assertFalse(RulePolicy().plan(incoming, age=0).action_for(TacticalAction.BALANCED).use_item)
            native["effects"][kind] = 0
            native["scalars"][10] = 100
            self.assertFalse(RulePolicy().plan(trapped, age=0).action_for(TacticalAction.BALANCED).use_item)

    def test_fast_bullet_triggers_emergency_item_before_near_contact(self):
        bullet = Track(3, "bullet", Box(182, 356, 8, 8), 1, -600, 0)
        native = {"held_item": 9, "effects": [0] * 11, "scalars": [0] * 28}
        state = replace(self.blocked_state(), enemies=(), bullets=(bullet,), native=native)
        decision = RulePolicy().plan(state, age=0)
        self.assertFalse(any(c > 0 for c in decision.context.clearance))
        self.assertGreater(decision.context.threat_distance, 2.5 * state.player.box.radius)
        self.assertLessEqual(decision.context.threat_ttc, .14)
        for tactic in (None, TacticalAction.BALANCED):
            self.assertTrue(decision.action_for(tactic).use_item)
        native["scalars"][10] = 100
        self.assertFalse(RulePolicy().choose(state, age=0, tactic=TacticalAction.BALANCED).use_item)

    def test_late_bullet_crossing_discourages_backpedalling(self):
        # The bullet reaches the original centre at .45s and a leftward
        # retreat at .525s. The short safety window alone favours retreat.
        bullet = Track(3, "bullet", Box(386, 356, 8, 8), 1, -600, 0)
        state = replace(self.blocked_state(), enemies=(), bullets=(bullet,), obstacles=())
        decision = RulePolicy().plan(state, age=0)
        self.assertEqual(decision.context.threat_ttc, float("inf"))
        self.assertNotEqual(decision.action_for(TacticalAction.BALANCED).move.value[1], 0)

    def test_single_step_bullet_check_blocks_crossing_into_lane_from_safety(self):
        # Player at (120, 360) is safe standing still from a downward 12x12 bullet at x=96..108.
        # A full .25s dash left would cross past the lane, but one .05s command stops inside it.
        bullet = Track(3, "bullet", Box(96, 260, 12, 12), 1, 0, 480)
        state = replace(self.blocked_state(), enemies=(), bullets=(bullet,), obstacles=())
        decision = RulePolicy().plan(state, age=0, command_seconds=.05)
        left_index = [d for d in Direction if d is not Direction.STOP].index(Direction.LEFT)
        self.assertLessEqual(decision.context.clearance[left_index], 0)
        self.assertIsNot(decision.action_for(TacticalAction.BALANCED).move, Direction.LEFT)

    def test_single_step_bullet_check_keeps_perpendicular_escape_from_grazing_lane(self):
        # Player at (324, 345) is on an incoming vertical 12x12 bullet's grazing edge (ttc ~ .25s).
        # One .05s step right still grazes the 18px box, so perpendicular escape must stay allowed.
        base = self.blocked_state()
        player = Track(0, "player", Box(312, 333, 24, 24), 1)
        bullet = Track(3, "bullet", Box(328, 483, 12, 12), 1, 0, -480)
        state = replace(base, player=player, enemies=(), bullets=(bullet,), obstacles=(), shot_obstacles=(),
                        combat=replace(base.combat, sprite_x=312, sprite_y=333))
        decision = RulePolicy().plan(state, age=0, command_seconds=.05)
        left_index = [d for d in Direction if d is not Direction.STOP].index(Direction.LEFT)
        self.assertGreater(decision.context.clearance[left_index], 0)
        self.assertIsNot(decision.action_for(TacticalAction.BALANCED).move, Direction.STOP)

    def test_boss_routing_rejects_full_horizon_bullet_lane_and_clears_goal(self):
        # Bullet arrives at y=360 after .35s (inside .55s full horizon) right on the routed step.
        base = self.blocked_state()
        boss = replace(base.enemies[0], native_kind=-1)
        bullet = Track(3, "bullet", Box(123, 140, 12, 12), 1, 0, 480)
        state = replace(base, enemies=(boss,), bullets=(bullet,))
        policy = RulePolicy()
        policy.run_key = state.run_key
        with patch("prairieking.policy.firing_destination", return_value=(216, 360)):
            action = policy.choose(state, age=0, command_seconds=.05)
        self.assertNotIn("route around blockers", action.reason)
        self.assertIsNone(policy.firing_goal)

    def test_boss_routing_cancels_immediate_opposite_oscillation_under_bullets(self):
        base = self.blocked_state()
        boss = replace(base.enemies[0], native_kind=-1)
        harmless_bullet = Track(3, "bullet", Box(680, 680, 12, 12), 1, 0, 120)
        state = replace(base, enemies=(boss,), bullets=(harmless_bullet,))
        policy = RulePolicy()
        policy.run_key = state.run_key
        policy.last_move = Direction.LEFT
        with patch("prairieking.policy.firing_destination", return_value=(216, 360)):
            action = policy.choose(state, age=0, command_seconds=.05)
        self.assertNotIn("route around blockers", action.reason)
        self.assertIsNone(policy.firing_goal)

    def test_p2_short_step_escapes_attack_mode_blocked_freeze(self):
        # Cornered in attack_mode: every full .25s stride either hits a wall or drops below radius=12,
        # which previously forced blocked=True -> STOP. A real .05s step away from the threat stays clear.
        base = self.blocked_state()
        player = Track(0, "player", Box(72, 72, 24, 24), 1)
        walls = (Box(0, 0, 48, 768), Box(0, 0, 768, 48), Box(120, 48, 48, 48), Box(48, 120, 48, 48))
        enemy = Track(2, "enemy", Box(134, 134, 48, 48), 1, vx=-40, vy=-40, health=2)
        state = replace(base, player=player, enemies=(enemy,), bullets=(), obstacles=walls, shot_obstacles=(),
                        combat=replace(base.combat, sprite_x=72, sprite_y=72),
                        native={"held_item": 9, "effects": [0] * 11, "scalars": [0] * 28})
        decision = RulePolicy().plan(state, age=0, command_seconds=.05)
        self.assertTrue(decision.context.attack_mode)
        self.assertFalse(any(c > 0 for c in decision.context.clearance))
        action = decision.action_for(TacticalAction.BALANCED)
        self.assertIsNot(action.move, Direction.STOP)
        self.assertFalse(action.use_item)
        self.assertIn("tight-space short-step escape", action.reason)
        self.assertEqual(action.valid_for, .05)

    def test_p2_short_step_slips_away_and_triggers_survival_item_when_pinned(self):
        # Pinned near a corner with no safe .25s moves (sd==0) and a smoke bomb held:
        # must move away with a short step and fire the survival item when clearance <= 6px.
        base = self.blocked_state()
        player = Track(0, "player", Box(60, 60, 24, 24), 1)
        walls = (Box(0, 0, 48, 768), Box(0, 0, 768, 48), Box(108, 48, 48, 48))
        enemy = Track(2, "enemy", Box(52, 118, 48, 48), 1, vx=0, vy=-100, health=2)
        native = {"held_item": 9, "effects": [0] * 11, "scalars": [0] * 28}
        state = replace(base, player=player, enemies=(enemy,), bullets=(), obstacles=walls, shot_obstacles=(),
                        combat=replace(base.combat, sprite_x=60, sprite_y=60), native=native)
        decision = RulePolicy().plan(state, age=0, command_seconds=.05)
        self.assertFalse(any(c > 0 for c in decision.context.clearance))
        action = decision.action_for(TacticalAction.BALANCED)
        self.assertTrue(action.use_item)
        self.assertIsNot(action.move, Direction.STOP)
        self.assertEqual(action.move.value[1], -1)

    def test_p3_tiered_loot_steps_one_tile_for_high_value_and_nearby_coin(self):
        # Enemy directly to the right keeps alignment zero on y=360. A nearby 5-coin or 1-coin
        # just one tile below (y=408) should draw BALANCED down to collect it when loot_safe.
        base = self.blocked_state()
        enemy = replace(base.enemies[0], box=Box(432, 336, 48, 48))
        for kind, value in ((0, 1), (1, 5), (8, 0)):
            with self.subTest(kind=kind, value=value):
                native = {"held_item": -1, "effects": [0] * 11, "scalars": [0] * 28,
                          "pickups": [{"id": 11, "x": 120, "y": 408, "kind": kind,
                                       "value": value, "remaining_ms": 10000}]}
                state = replace(base, enemies=(enemy,), bullets=(), obstacles=(), shot_obstacles=(), native=native)
                decision = RulePolicy().plan(state, age=0)
                self.assertEqual(decision.action_for(TacticalAction.BALANCED).move.value[1], 1)

    def test_p3_combat_full_pocket_swaps_for_nearby_strong_item_and_keeps_zero_residual_parity(self):
        # Holding smoke bomb (9) in safe combat with >=2 enemies and a machine gun (3) 1 tile away:
        # BALANCED and residual zero vector both step toward the strong item and spend held item to swap.
        base = self.blocked_state()
        enemies = (replace(base.enemies[0], identifier=1, box=Box(480, 336, 48, 48)),
                   replace(base.enemies[0], identifier=2, box=Box(540, 336, 48, 48)))
        native = {"held_item": 9, "effects": [0] * 11, "scalars": [0] * 28,
                  "pickups": [{"id": 22, "x": 120, "y": 408, "kind": 3, "value": 0, "remaining_ms": 8000}]}
        state = replace(base, enemies=enemies, bullets=(), obstacles=(), shot_obstacles=(), native=native)
        plain = RulePolicy().plan(state, age=0)
        res = RulePolicy().plan(state, age=0, residual=True)
        action = plain.action_for(TacticalAction.BALANCED)
        self.assertEqual(action.move.value[1], 1)
        self.assertTrue(action.use_item)
        self.assertEqual(res.action_for(None), action)
        # Residual actor can still hold the reserve item with delta[4] < -0.5.
        self.assertFalse(RulePolicy().residual_action(state, res, (0, 0, 0, 0, -1), command_seconds=.05, dps_aim=False).use_item)
        # With only 1 enemy, do not spend a reserve smoke bomb/nuke just for a weapon pickup.
        single = replace(state, enemies=(enemies[0],))
        self.assertFalse(RulePolicy().plan(single, age=0).action_for(TacticalAction.BALANCED).use_item)
        # Never spend a reserve item just to pick up zombie mode (kind=5).
        zombie = replace(state, native={**native, "pickups": [{**native["pickups"][0], "kind": 5}]})
        self.assertFalse(RulePolicy().plan(zombie, age=0).action_for(TacticalAction.BALANCED).use_item)

    def test_p3_crowded_wave_limits_single_coin_detour_to_one_and_a_half_tiles(self):
        # With >=3 enemies (crowded), a 1-coin 2 tiles away (96px) keeps conservative weight (.55)
        # and does not pull BALANCED off a clean firing alignment; 1 tile away (48px) still collects.
        base = self.blocked_state()
        enemies = tuple(replace(base.enemies[0], identifier=i, box=Box(432 + i * 48, 336, 48, 48)) for i in range(3))
        far_coin = {"held_item": -1, "effects": [0] * 11, "scalars": [0] * 28,
                    "pickups": [{"id": 31, "x": 120, "y": 456, "kind": 0, "value": 1, "remaining_ms": 10000}]}
        near_coin = {**far_coin, "pickups": [{**far_coin["pickups"][0], "y": 408}]}
        far_state = replace(base, enemies=enemies, bullets=(), obstacles=(), shot_obstacles=(), native=far_coin)
        near_state = replace(far_state, native=near_coin)
        self.assertEqual(RulePolicy().plan(far_state, age=0).action_for(TacticalAction.BALANCED).move.value[1], 0)
        self.assertEqual(RulePolicy().plan(near_state, age=0).action_for(TacticalAction.BALANCED).move.value[1], 1)

    def test_short_route_checks_bullet_after_player_stops(self):
        # The rightward step ends at x=129. The bullet crosses y=360
        # between samples, after the command ends but before 250 ms.
        bullet = Track(3, "bullet", Box(146, 266, 8, 8), 1, 0, 480)
        state = replace(self.blocked_state(), bullets=(bullet,))
        policy = RulePolicy()
        policy.run_key = state.run_key
        policy.no_damage_steps = 59
        with patch("prairieking.policy.firing_destination", return_value=(216, 360)):
            action = policy.choose(state, age=0, command_seconds=.05)
        self.assertIn("no-damage recovery", action.reason)
        self.assertIsNot(action.move, Direction.RIGHT)

    def test_bullet_warning_precedes_collision_horizon_only_for_incoming_motion(self):
        # Clear through .35s even moving right, but inside the box at .40s.
        bullet = Track(3, "bullet", Box(608, 356, 8, 8), 1, -1200, 0)
        state = replace(self.blocked_state(), bullets=(bullet,), obstacles=(), shot_obstacles=())
        context = RulePolicy().plan(state, age=0).context
        self.assertFalse(context.attack_mode)
        self.assertTrue(all(gap > 0 for gap in context.clearance))
        self.assertEqual(context.threat_ttc, float("inf"))
        for harmless in (replace(bullet, vx=1200), replace(bullet, box=Box(642, 356, 8, 8))):
            other = replace(state, bullets=(harmless,))
            self.assertTrue(RulePolicy().plan(other, age=0).context.attack_mode)

    def test_clear_boss_shot_still_moves_off_wall_and_keeps_firing(self):
        base = self.blocked_state()
        for kind in (-1, -2):
            boss = replace(base.enemies[0], box=Box(0, 96, 48, 48), native_kind=kind)
            state = replace(base, enemies=(boss,), obstacles=(), shot_obstacles=(),
                            player=replace(base.player, box=Box(12, 348, 24, 24)),
                            combat=replace(base.combat, sprite_x=12))
            decision = RulePolicy().plan(state, age=0)
            self.assertTrue(decision.context.clear_hit)
            action = decision.action_for(TacticalAction.BALANCED)
            self.assertEqual(action.move.value[0], 1)
            self.assertIs(action.aim, Direction.UP)

    def test_boss_prefers_open_midrange_lane_and_falls_back_on_narrow_map(self):
        base = self.blocked_state()
        boss = replace(base.enemies[0], box=Box(240, 336, 48, 48), native_kind=-1)
        state = replace(base, enemies=(boss,), obstacles=(), shot_obstacles=())
        self.assertTrue(can_hit_from(state, boss, (120, 360), 0))
        self.assertEqual(firing_destination(state, boss), (72, 360))
        self.assertEqual(firing_destination(state, replace(boss, native_kind=0)), (120, 360))
        boss = replace(boss, box=Box(240, 0, 48, 48))
        narrow = replace(state, width=288, height=96, enemies=(boss,),
                         player=replace(state.player, box=Box(108, 12, 24, 24)),
                         combat=replace(state.combat, sprite_y=12))
        self.assertEqual(firing_destination(narrow, boss), (120, 24))

    def test_boss_replans_only_invalid_lane_after_short_cooldown(self):
        base = self.blocked_state()
        for kind in (-1, -2):
            with self.subTest(kind=kind):
                policy = RulePolicy()
                boss = replace(base.enemies[0], native_kind=kind)
                state = replace(base, enemies=(boss,))
                policy.plan(state, age=0)
                goal = policy.firing_goal
                self.assertIsNotNone(goal)
                self.assertTrue(can_hit_from(state, boss, goal, 0))
                policy.plan(replace(state, captured_at=100.05), age=0)
                self.assertEqual(policy.firing_goal, goal)
                moved = replace(boss, box=replace(boss.box, x=boss.box.x + 48))
                state = replace(state, captured_at=100.10, enemies=(moved,))
                self.assertFalse(can_hit_from(state, moved, goal, 0))
                policy.plan(state, age=0)
                self.assertIsNone(policy.firing_goal)
                self.assertNotIn(goal, policy.blocked_firing_goals)
                policy.plan(replace(state, captured_at=100.16), age=0)
                self.assertIsNotNone(policy.firing_goal)
                self.assertNotEqual(policy.firing_goal, goal)
                self.assertTrue(can_hit_from(state, moved, policy.firing_goal, 0))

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
