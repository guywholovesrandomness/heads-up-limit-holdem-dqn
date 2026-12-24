from http import HTTPStatus
import json
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from evaluate_heldout import evaluate_detailed_matchup, make_heldout_factory
from heldout_opponents import (
    HELDOUT_OPPONENTS,
    HeldOutOpponentAgent,
    estimate_hand_strength,
    postflop_strength,
    preflop_strength,
)
from play_ui import PokerSession, create_server
from poker_env import CALL, CHECK, FOLD, RAISE, HeadsUpLimitHoldem


class HeldOutOpponentsTest(unittest.TestCase):
    def test_hand_strength_ordering_preflop_and_postflop(self):
        self.assertGreater(preflop_strength(["SA", "HA"]), preflop_strength(["SK", "HK"]))
        self.assertGreater(preflop_strength(["SA", "SK"]), preflop_strength(["SA", "HK"]))
        self.assertGreater(preflop_strength(["SA", "SK"]), preflop_strength(["S7", "H2"]))

        board = ["S2", "H7", "DT", "C9", "H3"]
        high_card = postflop_strength(["SJ", "CQ"], board)
        one_pair = postflop_strength(["CT", "S4"], board)
        two_pair = postflop_strength(["CT", "S9"], board)
        trips = postflop_strength(["ST", "HT"], board)
        straight = postflop_strength(["SJ", "C8"], board)
        flush = postflop_strength(["H4", "HK"], ["H2", "H7", "HT", "C9", "D3"])
        full_house = postflop_strength(["S7", "C7"], ["H7", "DT", "CT", "S2", "C4"])
        self.assertLess(high_card, one_pair)
        self.assertLess(one_pair, two_pair)
        self.assertLess(two_pair, trips)
        self.assertLess(trips, straight)
        self.assertLess(straight, flush)
        self.assertLess(flush, full_house)

    def test_all_heldout_agents_play_legal_actions_only_with_observable_state(self):
        for name in HELDOUT_OPPONENTS:
            with self.subTest(opponent=name):
                env = HeadsUpLimitHoldem(seed=307)
                agent = HeldOutOpponentAgent(name, seed=307)
                other = HeldOutOpponentAgent("mixed_strength", seed=409)
                for _ in range(25):
                    state, pid = env.reset()
                    while not env.is_over():
                        if pid == 0:
                            # Strip everything except raw_obs and legal_actions to prove no hidden info access.
                            stripped = {
                                "raw_obs": state["raw_obs"],
                                "legal_actions": state["legal_actions"],
                            }
                            action, _ = agent.eval_step(stripped)
                            self.assertIn(action, state["legal_actions"])
                            if CHECK in state["legal_actions"]:
                                self.assertNotEqual(action, FOLD)
                        else:
                            action, _ = other.eval_step(state)
                        state, pid = env.step(action)

    def test_heldout_agents_have_distinct_profiles_and_are_deterministic(self):
        m1 = evaluate_detailed_matchup(
            "tight_aggressive",
            make_heldout_factory("tight_aggressive"),
            "loose_passive",
            make_heldout_factory("loose_passive"),
            hands_per_seat=25,
            seeds=[307],
        )
        m2 = evaluate_detailed_matchup(
            "tight_aggressive",
            make_heldout_factory("tight_aggressive"),
            "loose_passive",
            make_heldout_factory("loose_passive"),
            hands_per_seat=25,
            seeds=[307],
        )
        self.assertEqual(m1, m2)
        self.assertEqual(m1["free_folds"], 0)
        self.assertGreater(m1["action_rates"]["raise"], 0.05)

        tp = evaluate_detailed_matchup(
            "tight_passive",
            make_heldout_factory("tight_passive"),
            "loose_aggressive",
            make_heldout_factory("loose_aggressive"),
            hands_per_seat=30,
            seeds=[307],
        )
        la = evaluate_detailed_matchup(
            "loose_aggressive",
            make_heldout_factory("loose_aggressive"),
            "tight_passive",
            make_heldout_factory("tight_passive"),
            hands_per_seat=30,
            seeds=[307],
        )
        self.assertGreater(m1["action_rates"]["raise"], tp["action_rates"]["raise"])
        self.assertGreater(la["action_rates"]["raise"], tp["action_rates"]["raise"])
        self.assertEqual(tp["free_folds"], 0)
        self.assertEqual(la["free_folds"], 0)

    def test_estimate_hand_strength_range(self):
        s_pre = estimate_hand_strength({"hand": ["SA", "HK"], "public_cards": []})
        s_post = estimate_hand_strength({"hand": ["SA", "HK"], "public_cards": ["DA", "C7", "S2"]})
        self.assertTrue(0.0 <= s_pre <= 1.0)
        self.assertTrue(0.0 <= s_post <= 1.0)


class PokerUISessionAndServerTest(unittest.TestCase):
    def test_session_hides_opponent_cards_and_enforces_legal_actions(self):
        session = PokerSession(opponent_id="check_call", seed=2026)
        st = session.get_state()
        self.assertEqual(len(st["human_hand"]), 2)
        self.assertFalse(st["is_over"])
        self.assertIsNone(st["opponent_hand"])
        self.assertEqual(st["ai_decisions"], [])

        # Illegal action must raise ValueError.
        if "check" not in st["legal_actions"]:
            with self.assertRaises(ValueError):
                session.act("check")

        # Play to showdown by always checking/calling.
        while not st["is_over"]:
            action = "check" if "check" in st["legal_actions"] else "call"
            st = session.act(action)

        self.assertTrue(st["is_over"])
        self.assertIsNotNone(st["hand_result"])
        self.assertIsNotNone(st["opponent_hand"])
        self.assertEqual(len(st["opponent_hand"]), 2)
        self.assertEqual(st["session_stats"]["hands_completed"], 1)

        # Next hand alternates SB/BB role and hides opponent cards again.
        prev_role = st["human_role"]
        st2 = session.new_hand()
        self.assertNotEqual(st2["human_role"], prev_role)
        self.assertIsNone(st2["opponent_hand"])

    def test_session_keeps_opponent_cards_hidden_on_fold(self):
        session = PokerSession(opponent_id="check_call", seed=2026)
        st = session.get_state()
        self.assertIn("fold", st["legal_actions"])
        st = session.act("fold")
        self.assertTrue(st["is_over"])
        self.assertIsNone(st["opponent_hand"])
        self.assertEqual(st["hand_result"]["payoff_bb"], -0.5)

    def test_session_with_dqn_selfplay_exposes_q_values_only_after_hand(self):
        if not Path("models/dqn_selfplay.pt").exists():
            self.skipTest("models/dqn_selfplay.pt not present")
        session = PokerSession(opponent_id="dqn_selfplay", seed=99)
        st = session.get_state()
        if not st["is_over"]:
            self.assertEqual(st["ai_decisions"], [])
        while not st["is_over"]:
            action = "check" if "check" in st["legal_actions"] else "call"
            st = session.act(action)
        self.assertTrue(st["is_over"])
        if st["ai_decisions"]:
            self.assertIn("q_values", st["ai_decisions"][0])

    def test_http_api_roundtrip(self):
        server, _ = create_server(host="127.0.0.1", port=0, opponent_id="check_call", seed=77)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/") as resp:
                self.assertEqual(resp.status, HTTPStatus.OK)
                html = resp.read().decode("utf-8")
                self.assertIn("Heads-up Limit Texas Hold'em", html)

            with urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
                state = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(state["hand_number"], 1)

            # Invalid action returns HTTP 400
            req_bad = Request(
                f"http://127.0.0.1:{port}/api/action",
                data=json.dumps({"action": "all_in"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(req_bad)
            self.assertEqual(ctx.exception.code, HTTPStatus.BAD_REQUEST)

            # Valid fold finishes hand
            req_fold = Request(
                f"http://127.0.0.1:{port}/api/action",
                data=json.dumps({"action": "fold"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_fold) as resp:
                state_after = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(state_after["is_over"])
                self.assertEqual(state_after["session_stats"]["hands_completed"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
