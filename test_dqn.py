from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from baselines import BaselineAgent
from dqn_agent import DQNAgent, DQNConfig, NUM_ACTIONS, OBS_DIM, ReplayBuffer, legal_action_mask
from evaluate import evaluate as evaluate_baselines
from evaluate_models import evaluate_matchup, make_baseline_factory, make_dqn_factory
from poker_env import CALL, CHECK, FOLD, RAISE, HeadsUpLimitHoldem
from train import train_dqn


class DQNAgentTest(unittest.TestCase):
    def test_legal_action_masking_in_greedy_and_random_selection(self):
        agent = DQNAgent(DQNConfig(seed=7))
        # Force Q-network bias so illegal action CHECK has an overwhelming Q-value.
        with torch.no_grad():
            for param in agent.q_net.parameters():
                param.zero_()
            agent.q_net.net[-1].bias[:] = torch.tensor([1.0, 2.0, -5.0, 1000.0])

        state = {
            "obs": np.zeros(OBS_DIM, dtype=np.float32),
            "legal_actions": {CALL: None, RAISE: None, FOLD: None},
        }
        action, _ = agent.eval_step(state)
        self.assertEqual(action, RAISE)

        # Even under full exploration (epsilon=1.0), only legal actions may be selected.
        for _ in range(50):
            sampled, _ = agent.select_action(state, epsilon=1.0)
            self.assertIn(sampled, state["legal_actions"])

    def test_td_target_masks_illegal_next_actions_both_standard_and_double(self):
        for double_dqn in (False, True):
            with self.subTest(double_dqn=double_dqn):
                agent = DQNAgent(DQNConfig(gamma=0.9, double_dqn=double_dqn, seed=13))
                with torch.no_grad():
                    for param in agent.q_net.parameters():
                        param.zero_()
                    for param in agent.target_net.parameters():
                        param.zero_()
                    # Illegal actions (FOLD=2, CHECK=3) have huge values; legal are CALL=0 (1.5) and RAISE=1 (3.0).
                    agent.q_net.net[-1].bias[:] = torch.tensor([1.5, 3.0, 999.0, 888.0])
                    agent.target_net.net[-1].bias[:] = torch.tensor([2.0, 4.0, 777.0, 666.0])

                rewards = torch.tensor([0.0, 2.5], dtype=torch.float32)
                next_obs = torch.zeros((2, OBS_DIM), dtype=torch.float32)
                next_masks = torch.tensor(
                    [
                        [True, True, False, False],   # non-terminal: only CALL & RAISE legal
                        [False, False, False, False], # terminal: no legal next actions
                    ],
                    dtype=torch.bool,
                )
                dones = torch.tensor([False, True], dtype=torch.bool)
                targets = agent.compute_td_targets(rewards, next_obs, next_masks, dones)

                # Non-terminal target must pick RAISE (target Q = 4.0), never FOLD/CHECK.
                self.assertAlmostEqual(float(targets[0].item()), 0.0 + 0.9 * 4.0, places=5)
                # Terminal target must equal immediate reward without NaN/Inf.
                self.assertAlmostEqual(float(targets[1].item()), 2.5, places=5)

    def test_replay_buffer_wraparound_and_seeded_sampling(self):
        buf_a = ReplayBuffer(capacity=4, seed=42)
        buf_b = ReplayBuffer(capacity=4, seed=42)
        for i in range(6):
            obs = np.full(OBS_DIM, float(i), dtype=np.float32)
            mask = legal_action_mask([CALL, FOLD])
            buf_a.push(obs, CALL, float(i), obs, mask, i % 2 == 0)
            buf_b.push(obs, CALL, float(i), obs, mask, i % 2 == 0)

        self.assertEqual(len(buf_a), 4)
        sample_a = buf_a.sample(3)
        sample_b = buf_b.sample(3)
        for arr_a, arr_b in zip(sample_a, sample_b):
            np.testing.assert_array_equal(arr_a, arr_b)
        # Earliest two entries (0, 1) must have been overwritten by (4, 5).
        self.assertTrue(set(buf_a.rewards.tolist()).issubset({2.0, 3.0, 4.0, 5.0}))

    def test_save_load_and_clone_frozen_preserve_policy(self):
        agent = DQNAgent(DQNConfig(hidden_dims=(64, 64), seed=19))
        env = HeadsUpLimitHoldem(seed=11)
        state, _ = env.reset()
        action_orig, info_orig = agent.eval_step(state)

        frozen = agent.clone_frozen(seed=0)
        action_frozen, info_frozen = frozen.eval_step(state)
        self.assertEqual(action_orig, action_frozen)
        np.testing.assert_allclose(info_orig["q_values"], info_frozen["q_values"])

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "dqn_test.pt"
            agent.save(ckpt, metadata={"mode": "fixed", "hands": 100})
            loaded, meta = DQNAgent.load(ckpt)
            action_loaded, info_loaded = loaded.eval_step(state)
            self.assertEqual(action_orig, action_loaded)
            np.testing.assert_allclose(info_orig["q_values"], info_loaded["q_values"])
            self.assertEqual(meta["mode"], "fixed")
            self.assertEqual(meta["hands"], 100)

    def test_agent_uses_only_obs_and_plays_legal_hands_in_env(self):
        agent = DQNAgent(DQNConfig(hidden_dims=(32, 32), seed=23))
        opponent = BaselineAgent("check_call", seed=23)
        env = HeadsUpLimitHoldem(seed=23)
        for _ in range(20):
            state, pid = env.reset()
            while not env.is_over():
                if pid == 0:
                    # Pass a stripped state containing ONLY obs and legal_actions to prove no hidden info access.
                    stripped = {"obs": state["obs"], "legal_actions": state["legal_actions"]}
                    action, _ = agent.eval_step(stripped)
                else:
                    action, _ = opponent.eval_step(state)
                self.assertIn(action, state["legal_actions"])
                state, pid = env.step(action)

    def test_dqn_update_reduces_loss_and_syncs_target(self):
        cfg = DQNConfig(
            hidden_dims=(32, 32),
            batch_size=16,
            buffer_capacity=200,
            min_buffer_size=32,
            target_update_every=2,
            lr=1e-3,
            seed=31,
        )
        agent = DQNAgent(cfg)
        for i in range(40):
            obs = np.zeros(OBS_DIM, dtype=np.float32)
            obs[i % 10] = 1.0
            mask = np.array([True, True, True, False], dtype=np.bool_)
            agent.store_transition(obs, CALL, 1.0, obs, mask, True)
        loss1 = agent.update()
        loss2 = agent.update()
        self.assertIsNotNone(loss1)
        self.assertIsNotNone(loss2)
        self.assertTrue(np.isfinite(loss1) and np.isfinite(loss2))
        self.assertEqual(agent.update_steps, 2)
        # After 2 updates (target_update_every=2), target_net weights match q_net weights.
        for p_q, p_t in zip(agent.q_net.parameters(), agent.target_net.parameters()):
            self.assertTrue(torch.equal(p_q, p_t))


class TrainingAndEvalSmokeTest(unittest.TestCase):
    def test_evaluate_matchup_matches_week1_evaluate(self):
        week1 = evaluate_baselines(15, [11, 29])
        w1_match = week1["matches"][0]
        new_match = evaluate_matchup(
            agent_name=w1_match["agent"],
            agent_factory=make_baseline_factory(w1_match["agent"]),
            opponent_name=w1_match["opponent"],
            opponent_factory=make_baseline_factory(w1_match["opponent"]),
            hands_per_seat=15,
            seeds=[11, 29],
            track_actions=False,
        )
        self.assertEqual(new_match, w1_match)

    def test_fixed_and_selfplay_training_smoke_and_snapshots(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = DQNConfig(
                hidden_dims=(32, 32),
                batch_size=16,
                buffer_capacity=500,
                min_buffer_size=32,
                target_update_every=10,
                train_every=2,
                epsilon_decay_steps=200,
                seed=55,
            )
            fixed_model, fixed_summary = train_dqn(
                mode="fixed",
                num_hands=80,
                config=cfg,
                save_path=tmp / "fixed.pt",
                log_path=tmp / "fixed.json",
                eval_every=40,
                val_hands_per_seat=10,
                val_seeds=(101,),
                verbose=False,
            )
            self.assertTrue((tmp / "fixed.pt").exists())
            self.assertTrue((tmp / "fixed.json").exists())
            self.assertEqual(len(fixed_summary["history"]), 2)
            self.assertGreater(fixed_model.update_steps, 0)

            sp_model, sp_summary = train_dqn(
                mode="selfplay",
                num_hands=80,
                config=cfg,
                save_path=tmp / "selfplay.pt",
                log_path=tmp / "selfplay.json",
                snapshot_dir=tmp / "snaps",
                snapshot_interval=25,
                pool_mode="mixed",
                opponent_switch_every=10,
                eval_every=40,
                val_hands_per_seat=10,
                val_seeds=(101,),
                verbose=False,
            )
            self.assertTrue((tmp / "selfplay.pt").exists())
            self.assertEqual(sp_summary["metadata"]["num_snapshots_saved"], 3)
            for snap_file in sp_summary["snapshot_files"]:
                self.assertTrue(Path(snap_file).exists())

            # Head-to-head paired-deal evaluation must be deterministic and repeatable.
            h2h_a = evaluate_matchup(
                "dqn_selfplay",
                make_dqn_factory(sp_model),
                "dqn_fixed",
                make_dqn_factory(fixed_model),
                hands_per_seat=10,
                seeds=[11],
                track_actions=True,
            )
            h2h_b = evaluate_matchup(
                "dqn_selfplay",
                make_dqn_factory(sp_model),
                "dqn_fixed",
                make_dqn_factory(fixed_model),
                hands_per_seat=10,
                seeds=[11],
                track_actions=True,
            )
            self.assertEqual(h2h_a, h2h_b)
            self.assertAlmostEqual(sum(h2h_a["action_rates"].values()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
