import unittest

import numpy as np

from baselines import BASELINES, BaselineAgent
from evaluate import evaluate
from poker_env import CALL, CHECK, FOLD, RAISE, HeadsUpLimitHoldem


class HeadsUpRulesTest(unittest.TestCase):
    def setUp(self):
        self.env = HeadsUpLimitHoldem(seed=11)

    def test_deal_blinds_and_private_observation(self):
        state, small_blind = self.env.reset()
        big_blind = 1 - small_blind
        full_state = self.env.get_perfect_information()
        self.assertEqual(self.env.num_players, 2)
        self.assertEqual(full_state["chips"][small_blind], 1)
        self.assertEqual(full_state["chips"][big_blind], 2)
        self.assertEqual(len(state["raw_obs"]["hand"]), 2)
        self.assertEqual(state["raw_obs"]["public_cards"], [])
        self.assertEqual(state["obs"].shape, (72,))
        for card in full_state["hand_cards"][big_blind]:
            self.assertEqual(state["obs"][self.env.card2index[card]], 0)

    def test_legal_actions_and_no_silent_replacement(self):
        state, small_blind = self.env.reset()
        self.assertEqual(set(state["legal_actions"]), {CALL, RAISE, FOLD})
        with self.assertRaises(ValueError):
            self.env.step(CHECK)
        with self.assertRaises(ValueError):
            self.env.step("check", raw_action=True)
        self.assertEqual(self.env.get_player_id(), small_blind)
        state, _ = self.env.step(CALL)
        self.assertEqual(set(state["legal_actions"]), {RAISE, FOLD, CHECK})

    def test_public_cards_and_turn_order_through_showdown(self):
        _, small_blind = self.env.reset()
        self.env.step(CALL)
        state, player = self.env.step(CHECK)
        for card_count in (3, 4, 5):
            self.assertEqual(player, 1 - small_blind)
            self.assertEqual(len(state["raw_obs"]["public_cards"]), card_count)
            self.assertEqual(state["obs"][:52].sum(), card_count + 2)
            self.assertFalse(self.env.is_over())
            self.env.step(CHECK)
            state, player = self.env.step(CHECK)
        self.assertTrue(self.env.is_over())
        full_state = self.env.get_perfect_information()
        self.assertEqual(len(set(sum(full_state["hand_cards"], []) + full_state["public_card"])), 9)
        payoffs = self.env.get_payoffs()
        self.assertEqual(float(sum(payoffs)), 0)
        self.assertIn(abs(float(payoffs[0])), (0, 1))

    def test_fixed_raise_sizes_and_limit(self):
        self.env.reset()
        for _ in range(4):
            before = max(self.env.get_perfect_information()["chips"])
            state, _ = self.env.step(RAISE)
            self.assertEqual(max(self.env.get_perfect_information()["chips"]) - before, 2)
        self.assertNotIn(RAISE, state["legal_actions"])
        self.env.step(CALL)
        before = max(self.env.get_perfect_information()["chips"])
        self.env.step(RAISE)
        self.assertEqual(max(self.env.get_perfect_information()["chips"]) - before, 2)
        self.env.step(CALL)
        for _ in range(2):
            before = max(self.env.get_perfect_information()["chips"])
            self.env.step(RAISE)
            self.assertEqual(max(self.env.get_perfect_information()["chips"]) - before, 4)
            self.env.step(CALL)

    def test_fold_ends_hand_and_payoff_is_already_in_big_blinds(self):
        _, small_blind = self.env.reset()
        self.env.step(FOLD)
        self.assertTrue(self.env.is_over())
        payoffs = self.env.get_payoffs()
        self.assertEqual(payoffs[small_blind], -0.5)
        self.assertEqual(payoffs[1 - small_blind], 0.5)

    def test_new_hand_clears_previous_raise_history(self):
        self.env.reset()
        state, _ = self.env.step(RAISE)
        self.assertEqual(state["raw_obs"]["raise_nums"], [1, 0, 0, 0])
        state, _ = self.env.reset()
        self.assertEqual(state["raw_obs"]["raise_nums"], [0, 0, 0, 0])
        np.testing.assert_array_equal(state["obs"][52:].reshape(4, 5).argmax(axis=1), [0] * 4)


class BaselinesTest(unittest.TestCase):
    def test_agents_select_legal_actions(self):
        env = HeadsUpLimitHoldem(seed=29)
        for name in BASELINES:
            with self.subTest(agent=name):
                agent = BaselineAgent(name, seed=29)
                state, _ = env.reset()
                while not env.is_over():
                    action, _ = agent.eval_step(state)
                    self.assertIn(action, state["legal_actions"])
                    state, _ = env.step(action)

    def test_rule_priorities(self):
        state = {"legal_actions": {FOLD: None, RAISE: None, CHECK: None}}
        self.assertEqual(BaselineAgent("check_call", 0).step(state), CHECK)
        self.assertEqual(BaselineAgent("raise_first", 0).step(state), RAISE)
        state = {"legal_actions": {FOLD: None, CALL: None}}
        self.assertEqual(BaselineAgent("check_call", 0).step(state), CALL)
        self.assertEqual(BaselineAgent("raise_first", 0).step(state), CALL)

    def test_match_counts_units_and_repeatability(self):
        result = evaluate(10, [11, 29])
        self.assertEqual(result, evaluate(10, [11, 29]))
        self.assertEqual(len(result["matches"]), 3)
        for match in result["matches"]:
            self.assertEqual(match["hands"], 40)
            for run in match["runs"]:
                self.assertEqual(run["hands"], 20)
                self.assertEqual(run["wins"] + run["losses"] + run["ties"], run["hands"])
                self.assertAlmostEqual(run["bb_per_100"], 100 * run["net_bb"] / run["hands"])
                self.assertEqual(run["win_rate"], run["wins"] / run["hands"])


if __name__ == "__main__":
    unittest.main()
