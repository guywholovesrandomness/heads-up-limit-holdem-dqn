import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from random import Random
import threading
import webbrowser

from baselines import BASELINES, BaselineAgent
from dqn_agent import DQNAgent
from heldout_opponents import HELDOUT_DESCRIPTIONS, HELDOUT_OPPONENTS, HeldOutOpponentAgent
from poker_env import CALL, CHECK, FOLD, RAISE, HeadsUpLimitHoldem

ACTION_TO_NAME = {
    CALL: "call",
    RAISE: "raise",
    FOLD: "fold",
    CHECK: "check",
}
NAME_TO_ACTION = {v: k for k, v in ACTION_TO_NAME.items()}

STREET_NAMES = {
    0: "Preflop",
    3: "Flop",
    4: "Turn",
    5: "River",
}

OPPONENT_CATALOG = [
    ("dqn_selfplay", "DQN Self-Play (models/dqn_selfplay.pt)"),
    ("dqn_fixed", "DQN Fixed-Opponent (models/dqn_fixed.pt)"),
    ("tight_aggressive", "Held-out: Tight-Aggressive (TAG)"),
    ("loose_aggressive", "Held-out: Loose-Aggressive (LAG)"),
    ("mixed_strength", "Held-out: Mixed-Strength"),
    ("tight_passive", "Held-out: Tight-Passive"),
    ("loose_passive", "Held-out: Loose-Passive"),
    ("raise_first", "Baseline: raise_first"),
    ("check_call", "Baseline: check_call"),
    ("random", "Baseline: random"),
]


class OpponentRegistry:
    """Lazy loader/cache for DQN checkpoints and rule-based opponents."""

    def __init__(
        self,
        fixed_model_path=Path("models/dqn_fixed.pt"),
        selfplay_model_path=Path("models/dqn_selfplay.pt"),
    ):
        self.fixed_model_path = Path(fixed_model_path)
        self.selfplay_model_path = Path(selfplay_model_path)
        self._dqn_cache = {}

    def available_opponents(self):
        items = []
        for opp_id, label in OPPONENT_CATALOG:
            if opp_id == "dqn_selfplay" and not self.selfplay_model_path.exists():
                continue
            if opp_id == "dqn_fixed" and not self.fixed_model_path.exists():
                continue
            items.append({"id": opp_id, "label": label})
        return items

    def create(self, opp_id, seed):
        if opp_id == "dqn_selfplay":
            if opp_id not in self._dqn_cache:
                agent, _ = DQNAgent.load(self.selfplay_model_path, inference_only=True)
                self._dqn_cache[opp_id] = agent
            return self._dqn_cache[opp_id]
        if opp_id == "dqn_fixed":
            if opp_id not in self._dqn_cache:
                agent, _ = DQNAgent.load(self.fixed_model_path, inference_only=True)
                self._dqn_cache[opp_id] = agent
            return self._dqn_cache[opp_id]
        if opp_id in BASELINES:
            return BaselineAgent(opp_id, seed=seed)
        if opp_id in HELDOUT_OPPONENTS:
            return HeldOutOpponentAgent(opp_id, seed=seed)
        raise ValueError(f"Unknown opponent id: {opp_id!r}")


class PokerSession:
    """Interactive Heads-up Limit Texas Hold'em session between a human player and an AI/bot."""

    def __init__(self, opponent_id="dqn_selfplay", seed=2026, registry=None):
        self.registry = registry if registry is not None else OpponentRegistry()
        self.lock = threading.RLock()
        self.reset_session(opponent_id=opponent_id, seed=seed)

    def reset_session(self, opponent_id=None, seed=None):
        with self.lock:
            if opponent_id is not None:
                self.opponent_id = opponent_id
            if seed is not None:
                self.base_seed = int(seed)
            self.rng = Random(self.base_seed)
            self.hand_number = 0
            self.hands_completed = 0
            self.wins = 0
            self.ties = 0
            self.losses = 0
            self.net_bb = 0.0
            self.env = None
            self.opponent = None
            self.state = None
            self.current_pid = None
            self.human_seat = 0
            self.small_blind_seat = 0
            self.ended_by_fold = False
            self.hand_result = None
            self.action_log = []
            self.ai_decisions = []
            self.human_cards = []
            return self.new_hand()

    def _current_street_name(self, public_cards):
        return STREET_NAMES.get(len(public_cards), "River")

    def new_hand(self, opponent_id=None):
        with self.lock:
            if opponent_id is not None and opponent_id != self.opponent_id:
                self.opponent_id = opponent_id

            self.hand_number += 1
            deal_seed = self.rng.getrandbits(32)
            opp_seed = self.rng.getrandbits(32)

            self.env = HeadsUpLimitHoldem(seed=deal_seed)
            self.opponent = self.registry.create(self.opponent_id, seed=opp_seed)
            self.state, self.current_pid = self.env.reset()
            self.small_blind_seat = self.current_pid

            # Alternate human between Small Blind and Big Blind on consecutive hands.
            if self.hand_number % 2 == 1:
                self.human_seat = self.small_blind_seat
            else:
                self.human_seat = 1 - self.small_blind_seat

            # Store only the human player's private hand from the human's own state.
            human_state = self.env.get_state(self.human_seat)
            self.human_cards = list(human_state["raw_obs"]["hand"])

            self.ended_by_fold = False
            self.hand_result = None
            self.ai_decisions = []
            human_role = "Small Blind (1 chip)" if self.human_seat == self.small_blind_seat else "Big Blind (2 chip)"
            self.action_log = [
                f"Ván #{self.hand_number}: Bạn ngồi vị trí {human_role}."
            ]

            self._advance_opponent_turns()
            return self.get_state()

    def _advance_opponent_turns(self):
        while not self.env.is_over() and self.current_pid != self.human_seat:
            public_before = list(self.state["raw_obs"]["public_cards"])
            street = self._current_street_name(public_before)
            legal_names = [ACTION_TO_NAME[int(a)] for a in self.state["legal_actions"]]
            action, info = self.opponent.eval_step(self.state)
            action = int(action)
            action_name = ACTION_TO_NAME[action]
            if action == FOLD:
                self.ended_by_fold = True
            self.action_log.append(f"[{street}] AI ({self.opponent_id}): {action_name.upper()}")
            decision_record = {
                "street": street,
                "action": action_name,
                "legal_actions": legal_names,
            }
            if info and "q_values" in info:
                q_vals = info["q_values"]
                decision_record["q_values"] = {
                    ACTION_TO_NAME[i]: round(float(q_vals[i]), 3) for i in range(len(q_vals))
                }
            self.ai_decisions.append(decision_record)
            self.state, self.current_pid = self.env.step(action)

        if self.env.is_over() and self.hand_result is None:
            self._finalize_hand()

    def _finalize_hand(self):
        payoffs = self.env.get_payoffs()
        human_payoff = float(payoffs[self.human_seat])
        self.hands_completed += 1
        self.net_bb += human_payoff
        if human_payoff > 0:
            self.wins += 1
            outcome = "win"
        elif human_payoff < 0:
            self.losses += 1
            outcome = "loss"
        else:
            self.ties += 1
            outcome = "tie"

        reason = "Đối thủ hoặc bạn đã bỏ bài (Fold)" if self.ended_by_fold else "So bài tại Showdown"
        self.hand_result = {
            "outcome": outcome,
            "payoff_bb": human_payoff,
            "payoff_chips": human_payoff * 2.0,
            "reason": reason,
        }
        sign = "+" if human_payoff > 0 else ""
        self.action_log.append(
            f"Kết thúc ({reason}): Bạn nhận {sign}{human_payoff:.1f} BB ({sign}{human_payoff * 2.0:.0f} chip)."
        )

    def act(self, action_name):
        with self.lock:
            if self.env is None or self.env.is_over():
                raise ValueError("Hand is already over; start a new hand first.")
            if self.current_pid != self.human_seat:
                raise ValueError("It is not the human player's turn.")
            key = str(action_name).strip().lower()
            if key not in NAME_TO_ACTION:
                raise ValueError(f"Unknown action {action_name!r}.")
            action_id = NAME_TO_ACTION[key]
            if action_id not in self.state["legal_actions"]:
                legal = [ACTION_TO_NAME[int(a)] for a in self.state["legal_actions"]]
                raise ValueError(f"Illegal action {key!r}. Legal actions: {legal}")

            street = self._current_street_name(self.state["raw_obs"]["public_cards"])
            if action_id == FOLD:
                self.ended_by_fold = True
            self.action_log.append(f"[{street}] Bạn: {key.upper()}")
            self.state, self.current_pid = self.env.step(action_id)
            self._advance_opponent_turns()
            return self.get_state()

    def get_state(self):
        with self.lock:
            is_over = self.env.is_over()
            human_obs = self.env.get_state(self.human_seat)["raw_obs"]
            public_cards = list(human_obs["public_cards"])
            all_chips = [int(c) for c in human_obs["all_chips"]]
            human_chips = all_chips[self.human_seat]
            opponent_chips = all_chips[1 - self.human_seat]
            pot_chips = sum(all_chips)
            raise_nums = [int(r) for r in human_obs["raise_nums"]]
            round_idx = {0: 0, 3: 1, 4: 2, 5: 3}.get(len(public_cards), 3)

            # Strictly prevent hidden-card leakage: only reveal opponent cards at showdown.
            opponent_cards = None
            if is_over and not self.ended_by_fold:
                opp_obs = self.env.get_state(1 - self.human_seat)["raw_obs"]
                opponent_cards = list(opp_obs["hand"])

            legal_actions = []
            if not is_over and self.current_pid == self.human_seat:
                legal_actions = [ACTION_TO_NAME[int(a)] for a in self.state["legal_actions"]]

            bb_per_100 = (100.0 * self.net_bb / self.hands_completed) if self.hands_completed else 0.0

            return {
                "hand_number": self.hand_number,
                "opponent_id": self.opponent_id,
                "available_opponents": self.registry.available_opponents(),
                "seed": self.base_seed,
                "street": "Kết thúc" if is_over else self._current_street_name(public_cards),
                "is_over": is_over,
                "human_turn": (not is_over) and (self.current_pid == self.human_seat),
                "human_role": "SB" if self.human_seat == self.small_blind_seat else "BB",
                "opponent_role": "BB" if self.human_seat == self.small_blind_seat else "SB",
                "human_hand": list(self.human_cards),
                "opponent_hand": opponent_cards,
                "public_cards": public_cards,
                "human_chips": human_chips,
                "opponent_chips": opponent_chips,
                "pot_chips": pot_chips,
                "pot_bb": pot_chips / 2.0,
                "raise_nums": raise_nums,
                "current_round_raises": raise_nums[round_idx],
                "legal_actions": legal_actions,
                "hand_result": self.hand_result,
                "action_log": list(self.action_log),
                "ai_decisions": list(self.ai_decisions) if is_over else [],
                "session_stats": {
                    "hands_completed": self.hands_completed,
                    "wins": self.wins,
                    "ties": self.ties,
                    "losses": self.losses,
                    "net_bb": round(self.net_bb, 2),
                    "bb_per_100": round(bb_per_100, 2),
                },
            }


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Heads-up Limit Texas Hold'em — RL Poker AI</title>
  <style>
    :root {
      --bg: #0f1722;
      --panel: #172334;
      --panel-border: #2a3c54;
      --felt: #145a3d;
      --felt-dark: #0e402b;
      --felt-border: #2f7d57;
      --gold: #e6b84c;
      --text: #eef3f8;
      --muted: #9bb0c7;
      --red: #d94646;
      --blue: #2d7dd2;
      --green: #2ca56a;
      --amber: #d9822b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at top, #18273b 0%, var(--bg) 65%);
      color: var(--text);
      min-height: 100vh;
      padding: 18px;
    }
    .container {
      max-width: 1120px;
      margin: 0 auto;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
      padding: 14px 18px;
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 12px;
    }
    .title-block h1 {
      margin: 0;
      font-size: 1.25rem;
      letter-spacing: 0.2px;
    }
    .title-block p {
      margin: 3px 0 0;
      font-size: 0.85rem;
      color: var(--muted);
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }
    select, input[type="number"] {
      background: #0e1825;
      color: var(--text);
      border: 1px solid var(--panel-border);
      border-radius: 8px;
      padding: 7px 10px;
      font-size: 0.9rem;
    }
    button {
      border: none;
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      color: #fff;
      transition: transform 0.08s ease, opacity 0.15s ease;
    }
    button:hover:not(:disabled) { transform: translateY(-1px); opacity: 0.95; }
    button:disabled { opacity: 0.35; cursor: not-allowed; }
    .btn-secondary { background: #334b68; }
    .btn-gold { background: #b8861e; }
    .layout {
      display: grid;
      grid-template-columns: 1.85fr 1fr;
      gap: 16px;
    }
    @media (max-width: 900px) {
      .layout { grid-template-columns: 1fr; }
    }
    .table-felt {
      background: radial-gradient(ellipse at center, var(--felt) 0%, var(--felt-dark) 85%);
      border: 6px solid #26382f;
      box-shadow: inset 0 0 40px rgba(0, 0, 0, 0.45), 0 12px 30px rgba(0, 0, 0, 0.4);
      border-radius: 26px;
      padding: 22px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      min-height: 520px;
      gap: 18px;
    }
    .seat-box {
      background: rgba(12, 22, 34, 0.55);
      border: 1px solid rgba(255, 255, 255, 0.14);
      border-radius: 14px;
      padding: 12px 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    .seat-info h2 {
      margin: 0 0 6px;
      font-size: 1rem;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .badge {
      font-size: 0.72rem;
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 700;
      background: var(--gold);
      color: #1a1f26;
    }
    .badge-street {
      background: rgba(230, 184, 76, 0.2);
      color: var(--gold);
      border: 1px solid rgba(230, 184, 76, 0.5);
    }
    .chips-meta {
      font-size: 0.88rem;
      color: #d6e4f0;
    }
    .cards-row {
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
    }
    .card {
      width: 56px;
      height: 78px;
      border-radius: 8px;
      background: #ffffff;
      color: #16202a;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      padding: 5px 7px;
      font-weight: 800;
      box-shadow: 0 4px 10px rgba(0, 0, 0, 0.35);
      border: 1px solid #d0d7de;
      user-select: none;
    }
    .card.red { color: #c92a2a; }
    .card.back {
      background: repeating-linear-gradient(
        45deg,
        #1e3a5f,
        #1e3a5f 6px,
        #2b4f7e 6px,
        #2b4f7e 12px
      );
      border: 2px solid #cbd5e1;
      color: transparent;
    }
    .card.empty {
      background: rgba(255, 255, 255, 0.08);
      border: 1px dashed rgba(255, 255, 255, 0.25);
      box-shadow: none;
    }
    .card-rank { font-size: 1.05rem; line-height: 1; }
    .card-suit { font-size: 1.35rem; text-align: center; line-height: 1; }
    .board-area {
      text-align: center;
      padding: 14px 12px;
      background: rgba(0, 0, 0, 0.18);
      border-radius: 16px;
      border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .board-meta {
      display: flex;
      justify-content: center;
      gap: 16px;
      flex-wrap: wrap;
      margin-bottom: 12px;
      font-size: 0.92rem;
    }
    .pot-pill {
      background: rgba(230, 184, 76, 0.18);
      border: 1px solid rgba(230, 184, 76, 0.45);
      color: #ffe294;
      padding: 3px 12px;
      border-radius: 999px;
      font-weight: 700;
    }
    .board-cards {
      justify-content: center;
    }
    .result-banner {
      margin-top: 12px;
      padding: 10px 14px;
      border-radius: 10px;
      font-weight: 700;
      font-size: 0.95rem;
      display: none;
    }
    .result-banner.win { display: block; background: rgba(44, 165, 106, 0.25); border: 1px solid #3dd68c; color: #b7f5d5; }
    .result-banner.loss { display: block; background: rgba(217, 70, 70, 0.25); border: 1px solid #f06565; color: #ffd0d0; }
    .result-banner.tie { display: block; background: rgba(230, 184, 76, 0.25); border: 1px solid var(--gold); color: #ffe8a3; }
    .action-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 10px;
    }
    .btn-fold { background: var(--red); min-width: 108px; padding: 11px 16px; }
    .btn-check { background: var(--blue); min-width: 108px; padding: 11px 16px; }
    .btn-call { background: var(--green); min-width: 108px; padding: 11px 16px; }
    .btn-raise { background: var(--amber); min-width: 108px; padding: 11px 16px; }
    .btn-next { background: #8f6b18; min-width: 140px; padding: 11px 18px; }
    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .card-panel {
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 12px;
      padding: 14px 16px;
    }
    .card-panel h3 {
      margin: 0 0 10px;
      font-size: 0.95rem;
      color: var(--gold);
      border-bottom: 1px solid var(--panel-border);
      padding-bottom: 6px;
    }
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 8px;
    }
    .stat-tile {
      background: #0f1a29;
      border-radius: 8px;
      padding: 8px 10px;
      border: 1px solid #223349;
    }
    .stat-label { font-size: 0.75rem; color: var(--muted); }
    .stat-value { font-size: 1.05rem; font-weight: 700; margin-top: 2px; }
    .log-list {
      max-height: 190px;
      overflow-y: auto;
      font-size: 0.84rem;
      line-height: 1.48;
      color: #d6e4f0;
      padding-left: 16px;
      margin: 0;
    }
    .q-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.78rem;
    }
    .q-table th, .q-table td {
      padding: 4px 6px;
      border-bottom: 1px solid #25364c;
      text-align: center;
    }
    .q-table th { color: var(--muted); font-weight: 600; }
    .hint {
      font-size: 0.78rem;
      color: var(--muted);
      margin-top: 6px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="title-block">
        <h1>Heads-up Limit Texas Hold'em — RL Poker Simulator</h1>
        <p>Project 1 • SVTH: Tạ Đình Quốc • GVHD: Ths. Vũ Đức Vượng • 1 BB = 2 chip ảo • Tối đa 4 raise/vòng</p>
      </div>
      <div class="controls">
        <select id="opponentSelect" title="Chọn đối thủ AI"></select>
        <input id="seedInput" type="number" min="0" max="4294967295" style="width: 96px" title="Seed chia bài" />
        <button class="btn-secondary" id="resetBtn">Đặt lại phiên</button>
      </div>
    </header>

    <div class="layout">
      <div class="table-felt">
        <div class="seat-box">
          <div class="seat-info">
            <h2>Đối thủ AI: <span id="oppName">...</span> <span class="badge" id="oppRole">-</span></h2>
            <div class="chips-meta">Chip đã đặt trong ván: <strong id="oppChips">0</strong> chip</div>
          </div>
          <div class="cards-row" id="oppCards"></div>
        </div>

        <div class="board-area">
          <div class="board-meta">
            <span class="badge badge-street" id="streetBadge">Preflop</span>
            <span class="pot-pill" id="potPill">Pot: 3 chip (1.5 BB)</span>
            <span class="chips-meta">Số lần raise vòng này: <strong id="roundRaises">0</strong>/4</span>
          </div>
          <div class="cards-row board-cards" id="boardCards"></div>
          <div class="result-banner" id="resultBanner"></div>
        </div>

        <div class="seat-box">
          <div class="seat-info">
            <h2>Bạn (Người chơi) <span class="badge" id="humanRole">-</span></h2>
            <div class="chips-meta">Chip đã đặt trong ván: <strong id="humanChips">0</strong> chip</div>
          </div>
          <div class="cards-row" id="humanCards"></div>
        </div>

        <div class="action-bar">
          <button class="btn-fold" id="btnFold" onclick="sendAction('fold')">Fold (F)</button>
          <button class="btn-check" id="btnCheck" onclick="sendAction('check')">Check (X)</button>
          <button class="btn-call" id="btnCall" onclick="sendAction('call')">Call (C)</button>
          <button class="btn-raise" id="btnRaise" onclick="sendAction('raise')">Raise (R)</button>
          <button class="btn-next" id="btnNext" onclick="newHand()">Ván mới (N)</button>
        </div>
      </div>

      <div class="sidebar">
        <div class="card-panel">
          <h3>Thống kê phiên chơi</h3>
          <div class="stats-grid">
            <div class="stat-tile">
              <div class="stat-label">Số ván hoàn thành</div>
              <div class="stat-value" id="statHands">0</div>
            </div>
            <div class="stat-tile">
              <div class="stat-label">Thắng / Hòa / Thua</div>
              <div class="stat-value" id="statWTL">0 / 0 / 0</div>
            </div>
            <div class="stat-tile">
              <div class="stat-label">Lợi nhuận ròng</div>
              <div class="stat-value" id="statNetBB">0.0 BB</div>
            </div>
            <div class="stat-tile">
              <div class="stat-label">Tốc độ thắng</div>
              <div class="stat-value" id="statBB100">0.0 BB/100</div>
            </div>
          </div>
        </div>

        <div class="card-panel">
          <h3>Nhật ký hành động (Ván #<span id="handNum">1</span>)</h3>
          <ol class="log-list" id="actionLog"></ol>
        </div>

        <div class="card-panel">
          <h3>Phân tích quyết định AI (hiển thị sau ván)</h3>
          <div id="aiAnalysisBox" class="hint">Q-values của AI sẽ chỉ hiển thị sau khi ván kết thúc để đảm bảo tính công bằng thông tin.</div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const SUIT_SYMBOL = { S: "♠", H: "♥", D: "♦", C: "♣" };
    const RED_SUITS = new Set(["H", "D"]);
    let currentState = null;

    function renderCard(code) {
      if (!code) {
        return '<div class="card empty"></div>';
      }
      if (code === "BACK") {
        return '<div class="card back"></div>';
      }
      const suit = code[0];
      const rank = code[1] === "T" ? "10" : code[1];
      const cls = RED_SUITS.has(suit) ? "card red" : "card";
      return `<div class="${cls}"><div class="card-rank">${rank}</div><div class="card-suit">${SUIT_SYMBOL[suit] || suit}</div></div>`;
    }

    function renderState(s) {
      currentState = s;
      const sel = document.getElementById("opponentSelect");
      if (sel.options.length === 0 && s.available_opponents) {
        s.available_opponents.forEach(item => {
          const opt = document.createElement("option");
          opt.value = item.id;
          opt.textContent = item.label;
          sel.appendChild(opt);
        });
      }
      sel.value = s.opponent_id;
      document.getElementById("seedInput").value = s.seed;
      document.getElementById("handNum").textContent = s.hand_number;
      document.getElementById("oppName").textContent = s.opponent_id;
      document.getElementById("oppRole").textContent = s.opponent_role;
      document.getElementById("humanRole").textContent = s.human_role;
      document.getElementById("oppChips").textContent = s.opponent_chips;
      document.getElementById("humanChips").textContent = s.human_chips;
      document.getElementById("streetBadge").textContent = s.street;
      document.getElementById("potPill").textContent = `Pot: ${s.pot_chips} chip (${s.pot_bb.toFixed(1)} BB)`;
      document.getElementById("roundRaises").textContent = s.current_round_raises;

      document.getElementById("humanCards").innerHTML = s.human_hand.map(renderCard).join("");
      const oppCards = s.opponent_hand ? s.opponent_hand : ["BACK", "BACK"];
      document.getElementById("oppCards").innerHTML = oppCards.map(renderCard).join("");

      const boardSlots = [];
      for (let i = 0; i < 5; i++) {
        boardSlots.push(renderCard(s.public_cards[i] || null));
      }
      document.getElementById("boardCards").innerHTML = boardSlots.join("");

      const banner = document.getElementById("resultBanner");
      if (s.is_over && s.hand_result) {
        const sign = s.hand_result.payoff_bb > 0 ? "+" : "";
        banner.className = `result-banner ${s.hand_result.outcome}`;
        const outcomeLabel = s.hand_result.outcome === "win" ? "BẠN THẮNG" : (s.hand_result.outcome === "loss" ? "BẠN THUA" : "HÒA");
        banner.textContent = `${outcomeLabel}: ${sign}${s.hand_result.payoff_bb.toFixed(1)} BB (${s.hand_result.reason})`;
      } else {
        banner.className = "result-banner";
        banner.textContent = "";
      }

      const legal = new Set(s.legal_actions || []);
      document.getElementById("btnFold").disabled = !legal.has("fold");
      document.getElementById("btnCheck").disabled = !legal.has("check");
      document.getElementById("btnCall").disabled = !legal.has("call");
      document.getElementById("btnRaise").disabled = !legal.has("raise");
      document.getElementById("btnNext").disabled = !s.is_over;

      const st = s.session_stats;
      document.getElementById("statHands").textContent = st.hands_completed;
      document.getElementById("statWTL").textContent = `${st.wins} / ${st.ties} / ${st.losses}`;
      document.getElementById("statNetBB").textContent = `${st.net_bb >= 0 ? "+" : ""}${st.net_bb.toFixed(1)} BB`;
      document.getElementById("statBB100").textContent = `${st.bb_per_100 >= 0 ? "+" : ""}${st.bb_per_100.toFixed(1)} BB/100`;

      const logEl = document.getElementById("actionLog");
      logEl.innerHTML = s.action_log.map(line => `<li>${line}</li>`).join("");
      logEl.scrollTop = logEl.scrollHeight;

      const aiBox = document.getElementById("aiAnalysisBox");
      if (!s.is_over) {
        aiBox.innerHTML = '<div class="hint">Q-values của AI sẽ chỉ hiển thị sau khi ván kết thúc để đảm bảo tính công bằng thông tin.</div>';
      } else if (!s.ai_decisions || s.ai_decisions.length === 0) {
        aiBox.innerHTML = '<div class="hint">AI chưa thực hiện lượt quyết định nào trong ván này.</div>';
      } else {
        const hasQ = s.ai_decisions.some(d => d.q_values);
        if (hasQ) {
          const rows = s.ai_decisions.map(d => {
            const q = d.q_values || {};
            return `<tr><td>${d.street}</td><td><strong>${d.action.toUpperCase()}</strong></td><td>${q.call ?? "-"}</td><td>${q.raise ?? "-"}</td><td>${q.check ?? "-"}</td><td>${q.fold ?? "-"}</td></tr>`;
          }).join("");
          aiBox.innerHTML = `<table class="q-table"><thead><tr><th>Vòng</th><th>Chọn</th><th>Q(C)</th><th>Q(R)</th><th>Q(Ch)</th><th>Q(F)</th></tr></thead><tbody>${rows}</tbody></table>`;
        } else {
          aiBox.innerHTML = '<div class="hint">Đối thủ hiện tại là tác tử theo luật (không có Q-values).</div>';
        }
      }
    }

    async function apiPost(url, payload) {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload || {}),
      });
      const data = await resp.json();
      if (!resp.ok) {
        alert(data.error || "Lỗi yêu cầu");
        return;
      }
      renderState(data);
    }

    async function loadState() {
      const resp = await fetch("/api/state");
      renderState(await resp.json());
    }

    function sendAction(action) {
      apiPost("/api/action", { action });
    }

    function newHand() {
      const opp = document.getElementById("opponentSelect").value;
      apiPost("/api/new-hand", { opponent_id: opp });
    }

    document.getElementById("resetBtn").addEventListener("click", () => {
      const opp = document.getElementById("opponentSelect").value;
      const seed = parseInt(document.getElementById("seedInput").value, 10) || 2026;
      apiPost("/api/reset", { opponent_id: opp, seed });
    });

    document.getElementById("opponentSelect").addEventListener("change", () => {
      const opp = document.getElementById("opponentSelect").value;
      const seed = parseInt(document.getElementById("seedInput").value, 10) || 2026;
      apiPost("/api/reset", { opponent_id: opp, seed });
    });

    document.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      const key = e.key.toLowerCase();
      if (key === "f" && !document.getElementById("btnFold").disabled) sendAction("fold");
      if (key === "x" && !document.getElementById("btnCheck").disabled) sendAction("check");
      if (key === "c" && !document.getElementById("btnCall").disabled) sendAction("call");
      if (key === "r" && !document.getElementById("btnRaise").disabled) sendAction("raise");
      if (key === "n" && !document.getElementById("btnNext").disabled) newHand();
    });

    loadState();
  </script>
</body>
</html>
"""


def make_handler(session):
    class PokerRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload, status=HTTPStatus.OK):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_text):
            body = html_text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw)

        def log_message(self, format, *args):
            # Silence noisy default access logs during interactive play and tests.
            return

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                self._send_html(HTML_PAGE)
            elif self.path == "/api/state":
                self._send_json(session.get_state())
            else:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self):
            try:
                body = self._read_json()
                if self.path == "/api/action":
                    state = session.act(body.get("action", ""))
                    self._send_json(state)
                elif self.path == "/api/new-hand":
                    state = session.new_hand(opponent_id=body.get("opponent_id"))
                    self._send_json(state)
                elif self.path == "/api/reset":
                    state = session.reset_session(
                        opponent_id=body.get("opponent_id"),
                        seed=body.get("seed"),
                    )
                    self._send_json(state)
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return PokerRequestHandler


def create_server(host="127.0.0.1", port=8000, opponent_id="dqn_selfplay", seed=2026):
    session = PokerSession(opponent_id=opponent_id, seed=seed)
    server = ThreadingHTTPServer((host, port), make_handler(session))
    return server, session


def main():
    parser = argparse.ArgumentParser(description="Launch interactive Heads-up Limit Texas Hold'em web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--opponent", default="dqn_selfplay")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    server, _ = create_server(
        host=args.host,
        port=args.port,
        opponent_id=args.opponent,
        seed=args.seed,
    )
    url = f"http://{args.host}:{args.port}"
    print(f"Poker Web Simulator running at {url} (opponent={args.opponent}, seed={args.seed})", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Poker Web Simulator.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
