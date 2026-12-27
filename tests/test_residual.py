"""Offline schema-8 checks. Only native packet fixtures, tensors and temporary files."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prairieking.real_observation import WallClock, encode_observation, pressure_features
from prairieking_training.env import RuleController
from test_training import rule_packet


class ResidualRoundTests(unittest.TestCase):
    def test_cold_start_settings_survive_latest_resume(self):
        from unittest.mock import patch
        from prairieking_training import train
        with patch.object(train, "run_training", return_value=0) as run:
            train.main(["--config", "residual", "--resume", "auto", "--min-action-std", ".2"])
        args, config = run.call_args.args[:2]
        self.assertEqual((config["learning_rate"], config["learning_rate_end"]), (1.5e-4, 3e-5))
        settings = train.residual_settings(config, args, None)
        self.assertEqual(settings["kl_coef"], .005)
        args.resume = "latest"
        self.assertEqual(train.residual_settings(config, args, {"residual_run": settings}), settings)

    def test_polish_inherits_deathless_rewards_without_changing_contract(self):
        from unittest.mock import patch
        from prairieking_training import train
        with patch.object(train, "run_training", return_value=0) as run:
            self.assertEqual(train.main(["--config", "residual", "--kl-coef", ".015",
                                         "--min-action-std", ".25", "--phase", "polish"]), 0)
        args, config = run.call_args.args[:2]
        config["engine"] = {"game_version": "fixture"}
        contract = train.contract(config)
        settings = train.residual_settings(config, args, None)
        self.assertEqual((settings["kl_coef"], settings["min_action_std"]), (.015, .25))
        args.phase = "deathless"
        survival = train.residual_settings(config, args, None)["reward_overrides"]
        self.assertEqual(survival, dict(first_life_lost_penalty=-12., deathless_bonus=120., stage_deathless_bonus=20.,
                                        game_over=-80., pre_final_boss=100., victory=100.))
        for key, value in survival.items():
            self.assertEqual(settings["reward_overrides"][key], value)
        for key in ("stage_loot_bonus", "stage_speed_bonus", "stage_dps_bonus"):
            self.assertAlmostEqual(settings["reward_overrides"][key], 1.5 * config["rewards"][key])
        self.assertEqual(train.contract(config), contract)
        args.resume, args.kl_coef, args.min_action_std, args.phase = "latest", None, None, None
        self.assertEqual(train.residual_settings(config, args, {"residual_run": settings}), settings)
        args.resume = "best"
        self.assertFalse(train.residual_settings(config, args, {"residual_run": settings})["reward_overrides"])

    def test_invalid_tier_parameters_rejected_before_connecting(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from prairieking_training import train
        with patch.object(train, "run_training") as run, redirect_stderr(StringIO()):
            for argv in (["--phase", "polish"], ["--kl-coef", ".03"], ["--config", "residual", "--kl-coef", "nan"],
                         ["--config", "residual", "--min-action-std", "inf"],
                         ["--config", "residual", "--min-action-std", "0"]):
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    train.main(argv)
            run.assert_not_called()


class ResidualPolicyTests(unittest.TestCase):
    def test_residual_controls_change_movement_near_left_wall(self):
        from prairieking.real_observation import DIRECTIONS
        from prairieking.state import Direction
        raw = rule_packet()
        raw["player"][:2] = [78, 368]
        raw["guidance"]["combat"].update(sprite_x=66, sprite_y=356)
        raw["enemies"][0].update(x=370, y=370)
        ctl = RuleController(residual=True)
        decision = ctl.plan(ctl.state(raw))

        def move(safety, steer):
            return DIRECTIONS[ctl.choose(decision, [safety, 0, 0, steer, 0])[0]]

        self.assertEqual(move(0, 0), Direction.LEFT)
        self.assertEqual(move(1, 0), Direction.RIGHT)
        self.assertEqual(move(0, -1).value[1], 1)
        self.assertEqual(move(0, 1).value[1], -1)

    def test_item_override_preserves_zero_and_emergency(self):
        for kind, expected in ((3, [0, 1, 1]), (9, [0, 0, 1]), (8, [1, 1, 1])):
            ctl = RuleController(residual=True)
            packet = rule_packet()
            packet["held_item"] = kind
            decision = ctl.plan(ctl.state(packet))
            self.assertEqual([ctl.choose(decision, [0, 0, 0, 0, v])[2] for v in (-1, 0, 1)], expected)
        for kind in (4, 9, 10):
            ctl = RuleController(residual=True)
            packet = rule_packet()
            packet["held_item"] = kind
            packet["enemies"][0].update(x=388, y=387)
            decision = ctl.plan(ctl.state(packet))
            self.assertEqual(ctl.choose(decision, [0, 0, 0, 0, -1])[2], 1)

    def test_initial_actor_matches_rules_including_takeovers_and_items(self):
        from prairieking_training.train import load_config
        actor = ActorTests.fresh_actor(load_config("residual")[0])
        plain = RuleController()
        adaptive = RuleController(residual=True, dps_aim=True)
        decisions = 0
        for i in range(96):
            raw = rule_packet()
            raw["scalars"][12] += i * 50
            raw["held_item"] = (-1, 2, 4, 9, 10, 8)[i % 6]
            raw["player"][0] = 60 + (i * 17) % 610
            raw["enemies"] = [dict(raw["enemies"][0], id=j, x=(i * 23 + j * 70) % 690,
                                   y=(i * 15 + 100 * j) % 690) for j in range(i % 10)]
            a = plain.plan(plain.state(raw))
            state = adaptive.state(raw)
            b = adaptive.plan(state)
            obs = encode_observation(state, b.context, pressure=pressure_features(state, 0))
            action, _ = actor.predict(obs, deterministic=True)
            np.testing.assert_array_equal(action, np.zeros(5))
            self.assertEqual(plain.choose(a, None), adaptive.choose(b, action), i)
            if b.residual is None:
                self.assertEqual(plain.choose(a, None), adaptive.choose(b, np.ones(5)))
            else:
                decisions += 1
        self.assertGreater(decisions, 0)

    def test_full_screen_and_wall_duration(self):
        clock = WallClock()
        ctl = RuleController()
        raw = rule_packet()
        raw["player"][:2] = [20, 40]
        raw["enemies"] = [dict(raw["enemies"][0], id=i) for i in range(10)]
        state = ctl.state(raw)
        self.assertEqual(clock.update(state), 0)
        raw["scalars"][12] += 1000
        state = ctl.state(raw)
        pressure = pressure_features(state, clock.update(state))
        obs = encode_observation(state, ctl.plan(state).context, pressure=pressure)
        self.assertEqual(obs.shape, (176,))
        self.assertEqual(obs[167], 1)
        self.assertEqual(obs[-2], .5)
        self.assertGreater(obs[-3], 0)
        raw["scalars"][3] += 1
        self.assertEqual(clock.update(ctl.state(raw)), 0)


def guidance(ms, **opts):
    return dict(dict(time_ms=ms, effective=True, stage=(0, 0), wall_entering=False, stage_hard=False,
                     losses=[]), **opts)


class GuidanceTests(unittest.TestCase):
    def test_only_real_native_time_same_stage_life_worker_and_episode(self):
        from prairieking_training.guided import redistribute
        rows = [[guidance(i * 500), guidance(i * 500, stage_hard=True)] for i in range(9)]
        rows[5][0]["wall_entering"] = True
        rows[7][0]["losses"] = [(3600, "corner_trap", -16., (0, 0))]
        rows[8][0]["losses"] = [(4300, "freeze_or_item", -16., (0, 0))]
        rows[6][1]["losses"] = [(3300, "center_overwhelmed", -16., (0, 0))]
        rows[7][1]["losses"] = [(7100, "route_blunder", -16., (0, 0))]
        rows[5][1]["stage"] = (0, 1)
        rewards = np.zeros((9, 2))
        rewards[7, 0], rewards[8, 0], rewards[6:8, 1] = -15., -16., -16.
        starts = np.zeros_like(rewards)
        starts[3, 0] = True
        weights = redistribute(rewards, starts, rows)
        np.testing.assert_allclose(rewards.sum(0), [-31., -32.], atol=1e-12)
        self.assertTrue((rewards[:3, 0] == 0).all())
        self.assertLess(rewards[5, 0], rewards[6, 0])
        self.assertEqual(rewards[8, 0], -16.)
        np.testing.assert_array_equal(rewards[:, 1], [0.]*6 + [-16., -16., 0.])
        np.testing.assert_array_equal(weights[:, 0], [.5]*3 + [3.]*6)
        self.assertEqual(weights[7, 1], 1.)
        self.assertEqual(weights[5, 1], 2.)

    def test_first_damage_focus_only_marks_eligible_first_life_decisions(self):
        from prairieking_training.guided import redistribute
        rows = [[guidance(t, deathless_focus=True)] for t in (0, 4000, 4050, 4150)]
        rows[2][0].update(first_loss=True, losses=[(4100, "corner_trap", -28., (0, 0))])
        rows[3][0].update(losses=[(4200, "freeze_or_item", -16., (0, 0))])
        rewards = np.array([[0.], [0.], [-28.], [-16.]])
        weights = redistribute(rewards, np.zeros_like(rewards), rows)
        np.testing.assert_allclose(weights[:, 0], [.3, 4., 4., 3.])
        self.assertAlmostEqual(rewards[:3].sum(), -28.)
        self.assertEqual(rewards[3, 0], -16.)

    def test_three_second_boundary_and_route_blunder(self):
        from prairieking_training.guided import redistribute
        rows = [[guidance(0)], [guidance(100)], [guidance(3000, losses=[(3100, "corner_trap", -16, (0, 0))])]]
        rewards = np.array([[0.], [0.], [-16.]])
        weights = redistribute(rewards, np.zeros_like(rewards), rows)
        self.assertEqual(weights[0, 0], .5)
        self.assertLess(rewards[1, 0], 0.)
        self.assertAlmostEqual(rewards.sum(), -16.)
        rows[-1][0]["losses"] = [(3100, "route_blunder", -16, (0, 0))]
        rewards[:] = [[0.], [0.], [-16.]]
        redistribute(rewards, np.zeros_like(rewards), rows)
        self.assertLess(rewards[1, 0], 0.)
        self.assertAlmostEqual(rewards.sum(), -16.)

    def test_clipped_normalized_debit_and_shuffled_minibatches(self):
        from unittest.mock import Mock
        import torch
        from gymnasium import spaces
        from prairieking_training.guided import GuidedBuffer
        buf = GuidedBuffer(2, spaces.Box(-1, 1, (176,)), spaces.Box(-1, 1, (5,)), device="cpu", n_envs=2)
        norm = Mock()
        norm.normalize_reward.side_effect = lambda r: np.clip(r / 2, -10, 10)
        for i in range(2):
            rewards = np.array([0., 0.]) if not i else np.array([-24., 0.])
            norm.get_original_reward.return_value = rewards
            raw = np.full((2, 176), i, np.float32)
            raw[1] += 2
            loss = [(1500, "freeze_or_item", -16., (0, 0))] if i else []
            buf.record([{"guidance": guidance(i*1000, losses=loss)},
                        {"guidance": guidance(i*1000, stage_hard=True)}], raw, norm)
            buf.add(raw, np.zeros((2, 5)), norm.normalize_reward(rewards),
                    np.zeros(2), torch.zeros(2), torch.zeros(2))
        buf.compute_returns_and_advantage(torch.zeros(2), np.zeros(2))
        self.assertAlmostEqual(float(buf.rewards.sum()), -10., places=5)
        self.assertLess(buf.rewards[0, 0], 0.)
        self.assertGreater(buf.rewards[0, 0], -6.)
        for batch, weights, raw in buf.get(2):
            self.assertTrue(torch.equal(batch.observations, raw))
            self.assertTrue(torch.equal(weights, torch.where(raw[:, 0] >= 2, 2., 3.)))

    def test_policy_and_critic_weights(self):
        import torch
        from prairieking_training.guided import weighted_losses
        policy, value = weighted_losses(torch.ones(2), torch.tensor([-1., 1.]), torch.tensor([2., 1.]),
                                        torch.tensor([2., 1.]), .2)
        self.assertAlmostEqual(policy.item(), 1 / 3)
        self.assertAlmostEqual(value.item(), 3.)


class ActorTests(unittest.TestCase):
    @staticmethod
    def fresh_actor(cfg):
        from gymnasium import spaces
        from prairieking_training.guided import GuidedPPO
        model = GuidedPPO("MlpPolicy", None, _init_setup_model=False, device="cpu", seed=cfg["seed"],
                          n_steps=cfg["n_steps"], batch_size=cfg["batch_size"],
                          policy_kwargs={"net_arch": cfg["net_arch"]})
        model.observation_space = spaces.Box(-1, 1, (176,))
        model.action_space = spaces.Box(-1, 1, (5,))
        model.n_envs = cfg["n_envs"]
        model._setup_model()
        return model

    def test_initial_actor_preserves_combat_buffs_and_holds_reserves(self):
        from prairieking_training.train import load_config
        model = self.fresh_actor(load_config("residual")[0])
        for kind, count, use in ((2, 1, 1), (3, 1, 1), (5, 1, 1), (6, 1, 1), (7, 1, 1),
                                 (10, 1, 1), (4, 3, 1), (4, 1, 0), (9, 1, 0)):
            with self.subTest(kind=kind, count=count):
                raw = rule_packet()
                raw["held_item"] = kind
                positions = [(120, 120), (600, 120), (120, 600)]
                raw["enemies"] = [dict(raw["enemies"][0], id=i, x=x, y=y)
                                  for i, (x, y) in enumerate(positions[:count], 1)]
                ctl = RuleController(residual=True, dps_aim=True)
                state = ctl.state(raw)
                decision = ctl.plan(state)
                self.assertIsNotNone(decision.residual)
                obs = encode_observation(state, decision.context, pressure=pressure_features(state, 0))
                vector, _ = model.predict(obs, deterministic=True)
                self.assertLess(abs(vector[4]), .5)
                self.assertEqual(ctl.choose(decision, vector)[2], use)
                if use:
                    self.assertEqual(ctl.choose(decision, [0, 0, 0, 0, -.501])[2], 0)

    def test_phase_anchors_preserve_original_checkpoint_and_normalizer(self):
        from tempfile import TemporaryDirectory
        from prairieking import SURVIVAL_SELECTION
        from prairieking_training import evaluate, pipeline, train
        from test_training import norm_fixture
        cfg, _ = train.load_config("residual")
        cfg.update(engine={"game_version": "fixture"}, n_steps=16, batch_size=8,
                   net_arch={"pi": [16], "vf": [16]})
        model = self.fresh_actor(cfg)
        model._n_updates = 4
        stats = norm_fixture(cfg["gamma"])
        stats.update(obs_mean=np.full(176, .2), obs_var=np.full(176, .25))
        with TemporaryDirectory() as folder:
            out = Path(folder) / pipeline.RESIDUAL_OUTPUT
            winner = out / "best_model.zip"
            anchors = {}
            for step, phase, rate, name in ((32, "deathless", .2, "clear_anchor"),
                                            (64, "polish", .9, "deathless_anchor")):
                model.num_timesteps = step
                anchors[name] = str(step)
                scores = dict(pre_final_boss_rate=1., stall_rate=0., deathless_pre_final_boss_rate=rate)
                report = dict(selection=SURVIVAL_SELECTION, phase=phase, phase_start=step, anchors=anchors,
                              metrics=dict(scores, seeds=evaluate.SCREEN_SEEDS),
                              confirmation=dict(scores, seeds=list(evaluate.CONFIRMATION_SEEDS)),
                              candidate_sha256=str(step))
                train.save_model(model, out, "best_model", cfg, report=report, normalization=stats)
                mode, state = pipeline.pipeline_start(out, "guarded")
                self.assertEqual((mode, state.phase, state.phase_start), ("best", phase, step))
                for label, original in anchors.items():
                    path = out / (label + ".zip")
                    self.assertEqual(train.read_bundle(path, cfg)["num_timesteps"], int(original))
                    self.assertFalse(path.stat().st_mode & 0o222)
                    self.assertFalse(path.with_suffix(".json").stat().st_mode & 0o222)
                self.assertEqual((out / (name + ".zip")).read_bytes(), winner.read_bytes())
            with self.assertRaisesRegex(ValueError, "seeds"):
                evaluate.verified_phase(report["metrics"], report["metrics"])

    def test_frozen_reference_checkpoint_and_numpy_agreement(self):
        from tempfile import TemporaryDirectory
        import torch
        from prairieking.model_policy import ModelPolicy
        from prairieking_training.export import export_actor
        from prairieking_training.guided import GuidedPPO
        from prairieking_training.train import load_config, load_verified_model, save_model, read_bundle
        from test_training import norm_fixture
        cfg, output = load_config("residual")
        self.assertEqual(output.name, "autolearn_residual_v1")
        cfg["engine"] = {"game_version": "offline-fixture", "game_sha256": "b" * 64}
        cfg.update(n_steps=16, batch_size=8, net_arch={"pi": [16], "vf": [16]})
        model = self.fresh_actor(cfg)
        model.num_timesteps, model._n_updates, model.kl_coef = 32, 4, .03
        self.assertTrue(all(not p.requires_grad for p in model.reference.parameters()))
        np.testing.assert_array_equal(model.policy.log_std.detach().numpy(), np.full(5, -1.))
        np.testing.assert_allclose(model.policy.action_net.bias.detach().numpy(), np.zeros(5))
        stats = norm_fixture(cfg["gamma"])
        stats.update(obs_mean=np.full(176, .2), obs_var=np.full(176, .25))
        model.anchor(model, stats)
        obs = torch.full((3, 176), .2)
        dist = model.reference(obs)
        kl = torch.distributions.kl_divergence
        self.assertAlmostEqual(kl(model.policy.get_distribution(obs * 0).distribution, dist).sum().item(), 0.)
        with torch.no_grad():
            model.policy.action_net.bias[0] = 2
            model.policy.log_std[0] = np.log(.35)
            model.policy.log_std[1:] = np.log(.15)
        model.min_action_std = .25
        model.enforce_exploration_floor()
        np.testing.assert_allclose(model.policy.log_std.detach().exp().numpy(), [.35, .25, .25, .25, .25])
        self.assertAlmostEqual(model.reference.log_std[0].item(), -1.)
        model.residual_run = {"kl_coef": .03, "min_action_std": .25, "phase": "clear"}
        self.assertGreater(kl(model.policy.get_distribution(obs * 0).distribution, model.reference(obs)).sum().item(), 1.)
        with TemporaryDirectory() as folder:
            out = Path(folder)
            bias = model.policy.action_net.bias
            model.policy.optimizer.state[bias] = dict(step=torch.tensor(3.), exp_avg=torch.ones_like(bias),
                                                     exp_avg_sq=torch.ones_like(bias))
            save_model(model, out, "latest", cfg, normalization=stats)
            document = read_bundle(out / "latest.zip", cfg)
            restored = load_verified_model(out / "latest.zip", document)
            self.assertIsInstance(restored, GuidedPPO)
            self.assertTrue(torch.equal(restored.reference(obs).mean, dist.mean))
            self.assertEqual(restored.kl_coef, .03)
            self.assertEqual(restored.min_action_std, .25)
            self.assertEqual(document["residual_run"], model.residual_run)
            self.assertEqual(restored.policy.optimizer.state[restored.policy.action_net.bias]["step"].item(), 3.)
            export_actor(restored, out, document, stats)
            actor = ModelPolicy(out / "policy.json")
            self.assertLess(actor.document["max_action_error"], 1e-6)
            self.assertEqual(actor.document["export_action_agreement_samples"], 32)
            self.assertEqual(actor.predict(np.zeros(176))[0], 1.)
            with self.assertRaises(ValueError):
                read_bundle(out / "latest.zip", {**cfg, "schema": 7})


class NativeCreditTests(unittest.TestCase):
    def test_two_second_approach_and_wall_pressure_are_bounded(self):
        from dataclasses import replace
        from types import SimpleNamespace
        from prairieking_training.env import OriginalGameEnv
        ctl = RuleController(residual=True)
        raw = rule_packet()
        raw["player"][:2] = [68, 372]
        raw["enemies"][0].update(x=296, y=360)
        state = ctl.state(raw)
        env = SimpleNamespace(residual=True, decision=ctl.plan(state))

        def potential(vx, wall_ms):
            env.state = replace(state, enemies=(replace(state.enemies[0], vx=vx),))
            env.pressure = pressure_features(env.state, wall_ms)
            return OriginalGameEnv._danger_potential(env)

        self.assertLess(potential(-160, 0), potential(160, 0))
        self.assertLess(potential(-160, 2000), potential(-160, 0))
        self.assertGreaterEqual(potential(-160, 2000), -.05)

    def test_real_protocol_fixture_forced_step_debits_full_life_once(self):
        self.check_debit(0.)

    def test_first_life_penalty_survives_delayed_settlement_once(self):
        self.check_debit(-12.)

    def check_debit(self, extra):
        from unittest.mock import patch
        from prairieking.state import Action, Direction, TacticalDecision
        from prairieking_training.env import OriginalGameEnv
        from prairieking_training.train import load_config
        from test_training import OriginalTransitionTests

        reply = OriginalTransitionTests().reply
        packets = [reply(1, "battle", [0, 0, 0]), reply(2, "battle", [0, 0, 0]),
                   reply(3, "game_over", [0, 0, 0], life_lost=1, game_over=1)]
        for i, packet in enumerate(packets):
            packet["state"]["scalars"][12] += 50 * i
            packet["state"]["scalars"][2:4] = [1, 9]
        config, _ = load_config("residual")
        if extra:
            config["rewards"]["first_life_lost_penalty"] = extra
            packets[1]["state"]["guidance"]["phase"] = "respawn"
        with patch("prairieking_training.env.OriginalConnection") as connection:
            sock = connection.return_value
            sock.hello = dict(instance="a" * 32)
            sock.request.side_effect = packets
            env = OriginalGameEnv(config["environment"], config["rewards"], schema=8)
            self.assertEqual(env.action_space.shape, (5,))
            effective = TacticalDecision((Action(), Action(Direction.UP)), residual=lambda v: Action())
            with patch.object(env.progression, "plan", side_effect=[effective, TacticalDecision((Action(),))]):
                obs, _ = env.reset(seed=42)
                self.assertEqual(obs.shape, (176,))
                with self.assertRaises(ValueError):
                    env.step(1)
                _, _, done, _, info = env.step(np.zeros(5))
        self.assertTrue(done)
        self.assertEqual(info["navigation_steps"], 1)
        self.assertEqual(info["episode"]["life_lost"], 1)
        self.assertEqual(info["reward_terms"]["life_lost"], -16.)
        self.assertEqual(info["episode"]["reward_terms"]["life_lost"], -16.)
        self.assertEqual(info["guidance"]["first_loss"], bool(extra))
        self.assertEqual(info["guidance"]["deathless_focus"], bool(extra))
        for ledger in (info, info["episode"]):
            self.assertEqual(ledger["reward_terms"].get("first_life_lost_penalty", 0.), extra)
        self.assertTrue(info["guidance"]["stage_hard"])
        self.assertEqual(info["guidance"]["losses"], [
            (100, info["episode"]["deaths"]["first"]["category"], -16. + extra, (1, 9))])
        self.assertLessEqual(abs(info["reward_terms"]["danger_shaping"]), .05)

    def test_later_wave_and_unconsumed_input_do_not_receive_credit(self):
        from prairieking_training.guided import redistribute
        rows = [[guidance(0, effective=False)], [guidance(100, losses=[(300, "corner_trap", -16, (0, 1))])]]
        rewards = np.array([[0.], [-16.]])
        weights = redistribute(rewards, np.zeros_like(rewards), rows)
        np.testing.assert_array_equal(weights, np.ones_like(weights))
        np.testing.assert_array_equal(rewards, [[0.], [-16.]])


class SelectionTests(unittest.TestCase):
    def test_preserve_all_three_survival_metrics(self):
        from prairieking_training.evaluate import residual_promotion
        ref = dict(stall_rate=0, deathless_pre_final_boss_rate=.1, pre_final_boss_rate=.9,
                   mean_lives_lost=4, mean_stages_reached=12, mean_return=10, item_pickup_rate=.5,
                   goal_seconds_by_seed={1: 900})
        better = dict(ref, deathless_pre_final_boss_rate=.2, pre_final_boss_rate=1.)
        self.assertEqual(residual_promotion(ref, better), "pre_final_boss_rate")
        for key, value in (("stall_rate", .05), ("pre_final_boss_rate", .8),
                           ("mean_lives_lost", 4.1), ("deathless_pre_final_boss_rate", 0)):
            self.assertIsNone(residual_promotion(ref, {**better, key: value}))
        ref.update(pre_final_boss_rate=1., deathless_pre_final_boss_rate=.9)
        faster = dict(ref, goal_seconds_by_seed={1: 890})
        self.assertIsNone(residual_promotion(ref, faster, "deathless"))
        self.assertEqual(residual_promotion(ref, faster, "polish"), "paired_goal_seconds")
        for phase in ("deathless", "polish"):
            self.assertIsNone(residual_promotion(dict(ref, pre_final_boss_rate=.9),
                              dict(faster, pre_final_boss_rate=.95, deathless_pre_final_boss_rate=1.), phase))
        self.assertIsNone(residual_promotion(ref, dict(ref, goal_seconds_by_seed={1: 910}, item_pickup_rate=.9), "polish"))

    def test_baseline_blocks_stalls_and_does_not_train(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from prairieking_training import pipeline
        args = pipeline.options(["--config", "residual"])
        self.assertEqual(args.step_targets, [500000])
        cfg, _ = pipeline.train.load_config("residual")
        self.assertEqual(cfg["min_available_mb"], 256)
        self.assertEqual((cfg["rewards"]["items_picked"], cfg["rewards"]["coin_value"]), (.15, .08))
        baseline = dict(seeds=pipeline.HOLDOUT_SEEDS, stall_rate=.05, pre_final_boss_rate=.9,
                        deathless_pre_final_boss_rate=.1, mean_lives_lost=1, deaths={"by_category": {"corner_trap": 20}})
        with TemporaryDirectory() as folder, patch.object(pipeline.train, "PROJECT", Path(folder)), \
                patch.object(pipeline.train, "resolve_selected_model", return_value=Path("best_model.zip")), \
                patch.object(pipeline, "run_evaluation", return_value={"baseline": baseline}) as replay:
            with self.assertRaisesRegex(ValueError, "stalled"):
                pipeline.baseline_before_residual(Path(folder))
            self.assertIn("--rules-against", replay.call_args.args[0])
            self.assertTrue((Path(folder) / "eval_rules_baseline.json").is_file())
            baseline["stall_rate"] = 0.
            replay.return_value["pairs"] = [{"seed": seed} for seed in pipeline.HOLDOUT_SEEDS]
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                pipeline.baseline_before_residual(Path(folder))
            baseline["deaths"]["by_category"].update(route_blunder=0, freeze_or_item=0, center_overwhelmed=0)
            for reg in ({"pre_final_boss_rate_delta": -.10}, {"deathless_pre_final_boss_rate_delta": -.20},
                        {"mean_lives_lost_delta": 1.5}):
                replay.return_value["comparison_to_previous"] = reg
                with self.assertRaisesRegex(ValueError, "Rule baseline regressed"):
                    pipeline.baseline_before_residual(Path(folder), args)
            replay.return_value["comparison_to_previous"] = {"pre_final_boss_rate_delta": -.05,
                                                             "deathless_pre_final_boss_rate_delta": 0.0,
                                                             "mean_lives_lost_delta": .2}
            pipeline.baseline_before_residual(Path(folder), args, min_available_mb=384)
            self.assertEqual(replay.call_args.args[0][-2:], ["--min-available-mb", "384"])
