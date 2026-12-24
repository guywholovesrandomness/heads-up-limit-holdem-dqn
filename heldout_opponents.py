from collections import Counter
from random import Random

from poker_env import CALL, CHECK, FOLD, RAISE

RANK_ORDER = "23456789TJQKA"
RANK_VALUE = {r: idx + 2 for idx, r in enumerate(RANK_ORDER)}

HELDOUT_OPPONENTS = (
    "tight_passive",
    "tight_aggressive",
    "loose_passive",
    "loose_aggressive",
    "mixed_strength",
)

HELDOUT_DESCRIPTIONS = {
    "tight_passive": "Tight-Passive (chặt - thụ động, chọn bài mạnh, chủ yếu check/call)",
    "tight_aggressive": "Tight-Aggressive / TAG (chặt - chủ động, chọn bài kỹ và raise mạnh)",
    "loose_passive": "Loose-Passive (rộng - thụ động, theo cược rộng, hiếm khi raise)",
    "loose_aggressive": "Loose-Aggressive / LAG (rộng - hung hăng, tăng cược dày và có semi-bluff)",
    "mixed_strength": "Mixed-Strength (chiến lược hỗn hợp ngẫu nhiên theo sức mạnh bài và áp lực cược)",
}


def _clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def _card_rank(card):
    return RANK_VALUE[card[1]]


def _card_suit(card):
    return card[0]


def preflop_strength(hand):
    """Estimate normalized preflop hand strength in [0, 1] using a Chen-style heuristic."""
    r1, r2 = sorted((_card_rank(hand[0]), _card_rank(hand[1])), reverse=True)
    suited = _card_suit(hand[0]) == _card_suit(hand[1])

    high_base = {
        14: 10.0,
        13: 8.0,
        12: 7.0,
        11: 6.0,
    }.get(r1, r1 / 2.0)

    if r1 == r2:
        score = max(5.0, high_base * 2.0)
        if r1 == 5:
            score += 1.0
    else:
        score = high_base
        if suited:
            score += 2.0
        gap = r1 - r2 - 1
        if gap == 0:
            pass
        elif gap == 1:
            score -= 1.0
        elif gap == 2:
            score -= 2.0
        elif gap == 3:
            score -= 4.0
        else:
            score -= 5.0
        if gap <= 1 and r1 < 12:
            score += 1.0

    return _clamp((score + 2.0) / 20.0, 0.0, 1.0)


def _best_straight_high(ranks):
    unique = set(ranks)
    if 14 in unique:
        unique.add(1)
    for high in range(14, 4, -1):
        if all((high - offset) in unique for offset in range(5)):
            return high
    return None


def _has_open_ended_straight_draw(all_ranks, hole_ranks):
    unique = set(all_ranks)
    if 14 in unique:
        unique.add(1)
    hole_set = set(hole_ranks)
    if 14 in hole_set:
        hole_set.add(1)
    for low in range(2, 11):
        window = {low, low + 1, low + 2, low + 3}
        if window.issubset(unique) and (window & hole_set):
            return True
    return False


def postflop_strength(hand, public_cards):
    """Estimate normalized postflop hand strength in [0, 1] from observable cards only."""
    all_cards = list(hand) + list(public_cards)
    hole_ranks = sorted((_card_rank(c) for c in hand), reverse=True)
    board_ranks = sorted((_card_rank(c) for c in public_cards), reverse=True)
    all_ranks = [_card_rank(c) for c in all_cards]

    rank_counts = Counter(all_ranks)
    board_counts = Counter(board_ranks)
    suit_groups = {}
    for card in all_cards:
        suit_groups.setdefault(_card_suit(card), []).append(_card_rank(card))

    # Straight flush check
    flush_suit = None
    for suit, s_ranks in suit_groups.items():
        if len(s_ranks) >= 5:
            flush_suit = suit
            if _best_straight_high(s_ranks) is not None:
                return 0.99

    groups_by_count = sorted(
        ((cnt, rk) for rk, cnt in rank_counts.items()),
        reverse=True,
    )
    top_cnt, top_rk = groups_by_count[0]
    second_cnt, second_rk = groups_by_count[1] if len(groups_by_count) > 1 else (0, 0)

    # Made-hand evaluation
    if top_cnt == 4:
        base = 0.97
    elif top_cnt == 3 and second_cnt >= 2:
        base = 0.93
    elif flush_suit is not None:
        hole_flush_ranks = [_card_rank(c) for c in hand if _card_suit(c) == flush_suit]
        if hole_flush_ranks:
            base = 0.84 + 0.06 * (max(hole_flush_ranks) - 2) / 12.0
        else:
            # Flush is entirely on the board.
            base = 0.58
    elif _best_straight_high(all_ranks) is not None:
        board_straight = _best_straight_high(board_ranks) if len(board_ranks) >= 5 else None
        full_straight = _best_straight_high(all_ranks)
        if board_straight is not None and full_straight == board_straight:
            base = 0.55
        else:
            base = 0.80 + 0.04 * (full_straight - 5) / 9.0
    elif top_cnt == 3:
        hero_uses_trips = any(r == top_rk for r in hole_ranks)
        if hero_uses_trips:
            base = 0.74 + 0.05 * (top_rk - 2) / 12.0
        else:
            base = 0.45 + 0.06 * (hole_ranks[0] - 2) / 12.0
    elif top_cnt == 2 and second_cnt == 2:
        board_pairs = {rk for rk, cnt in board_counts.items() if cnt >= 2}
        hero_pair_hits = sum(1 for r in set(hole_ranks) if rank_counts[r] >= 2 and r not in board_pairs)
        hero_pocket = hole_ranks[0] == hole_ranks[1]
        if hero_pair_hits >= 2 or (hero_pocket and hole_ranks[0] > (max(board_pairs) if board_pairs else 0)):
            base = 0.67 + 0.06 * (top_rk - 2) / 12.0
        elif hero_pair_hits == 1:
            base = 0.60 + 0.05 * (top_rk - 2) / 12.0
        else:
            # Both pairs are on the board.
            base = 0.36 + 0.08 * (hole_ranks[0] - 2) / 12.0
    elif top_cnt == 2:
        board_has_pair = board_counts.get(top_rk, 0) >= 2
        if board_has_pair:
            base = 0.28 + 0.10 * (hole_ranks[0] - 2) / 12.0
        else:
            board_high = board_ranks[0]
            board_mid = board_ranks[1] if len(board_ranks) > 1 else board_ranks[0]
            if top_rk > board_high:
                # Overpair
                base = 0.62 + 0.04 * (top_rk - 2) / 12.0
            elif top_rk == board_high:
                # Top pair + kicker adjustment
                kicker = hole_ranks[1] if hole_ranks[0] == top_rk else hole_ranks[0]
                base = 0.56 + 0.06 * (kicker - 2) / 12.0
            elif top_rk >= board_mid:
                base = 0.48 + 0.05 * (top_rk - 2) / 12.0
            else:
                base = 0.41 + 0.05 * (top_rk - 2) / 12.0
    else:
        overcards = sum(1 for r in hole_ranks if r > board_ranks[0])
        base = 0.14 + 0.10 * (hole_ranks[0] - 2) / 12.0 + 0.03 * overcards

    # Draw bonuses on flop (3 public cards) and turn (4 public cards)
    if len(public_cards) < 5 and base < 0.78:
        draw_bonus = 0.0
        for suit, s_ranks in suit_groups.items():
            if len(s_ranks) == 4 and any(_card_suit(c) == suit for c in hand):
                draw_bonus = max(draw_bonus, 0.14 if len(public_cards) == 3 else 0.08)
        if _has_open_ended_straight_draw(all_ranks, hole_ranks):
            draw_bonus += 0.09 if len(public_cards) == 3 else 0.05
        base = min(0.80, base + draw_bonus)

    return _clamp(base, 0.0, 1.0)


def estimate_hand_strength(raw_obs):
    hand = raw_obs["hand"]
    public_cards = raw_obs["public_cards"]
    if not public_cards:
        return preflop_strength(hand)
    return postflop_strength(hand, public_cards)


def _current_round_raises(raw_obs):
    public_count = len(raw_obs["public_cards"])
    round_idx = {0: 0, 3: 1, 4: 2, 5: 3}[public_count]
    return int(raw_obs["raise_nums"][round_idx])


def _choose_preferred(legal_actions, *priorities):
    for action in priorities:
        if action in legal_actions:
            return action
    return next(iter(legal_actions))


class HeldOutOpponentAgent:
    """Rule-based and mixed-strategy held-out opponents using strictly observable state."""

    use_raw = False

    def __init__(self, name, seed=0):
        if name not in HELDOUT_OPPONENTS:
            raise ValueError(f"Unknown held-out opponent {name!r}. Valid: {HELDOUT_OPPONENTS}")
        self.name = name
        self.rng = Random(seed)

    def step(self, state):
        legal = state["legal_actions"]
        raw_obs = state["raw_obs"]
        strength = estimate_hand_strength(raw_obs)
        is_preflop = len(raw_obs["public_cards"]) == 0
        raises = _current_round_raises(raw_obs)
        can_check = CHECK in legal

        if self.name == "tight_passive":
            if is_preflop:
                if strength >= 0.65 and raises < 2 and RAISE in legal:
                    return RAISE
                call_thresh = 0.40 if raises == 0 else 0.50 + 0.05 * (raises - 1)
                if strength >= call_thresh:
                    return _choose_preferred(legal, CHECK, CALL)
            else:
                if strength >= 0.72 and raises < 2 and RAISE in legal:
                    return RAISE
                call_thresh = 0.46 + 0.06 * raises
                if strength >= call_thresh:
                    return _choose_preferred(legal, CHECK, CALL)
            return CHECK if can_check else _choose_preferred(legal, FOLD, CALL)

        if self.name == "tight_aggressive":
            if is_preflop:
                if (strength >= 0.52 and raises < 2) or (strength >= 0.70 and raises < 4):
                    if RAISE in legal:
                        return RAISE
                call_thresh = 0.36 if raises == 0 else 0.46 + 0.05 * (raises - 1)
                if strength >= call_thresh:
                    return _choose_preferred(legal, CHECK, CALL)
            else:
                if (strength >= 0.58 and raises < 2) or (strength >= 0.75 and raises < 4):
                    if RAISE in legal:
                        return RAISE
                call_thresh = 0.42 + 0.05 * raises
                if strength >= call_thresh:
                    return _choose_preferred(legal, CHECK, CALL)
            return CHECK if can_check else _choose_preferred(legal, FOLD, CALL)

        if self.name == "loose_passive":
            if is_preflop:
                if strength >= 0.74 and raises < 2 and RAISE in legal:
                    return RAISE
                call_thresh = 0.14 if raises < 2 else 0.28 + 0.06 * (raises - 2)
                if strength >= call_thresh:
                    return _choose_preferred(legal, CHECK, CALL)
            else:
                if strength >= 0.78 and raises < 2 and RAISE in legal:
                    return RAISE
                call_thresh = 0.22 + 0.07 * raises
                if strength >= call_thresh:
                    return _choose_preferred(legal, CHECK, CALL)
            return CHECK if can_check else _choose_preferred(legal, FOLD, CALL)

        if self.name == "loose_aggressive":
            if is_preflop:
                bluff = raises == 0 and self.rng.random() < 0.25
                if ((strength >= 0.36 or bluff) and raises < 2) or (strength >= 0.62 and raises < 4):
                    if RAISE in legal:
                        return RAISE
                call_thresh = 0.20 + 0.06 * raises
                if strength >= call_thresh:
                    return _choose_preferred(legal, CHECK, CALL)
            else:
                bluff = raises == 0 and strength >= 0.22 and self.rng.random() < 0.22
                if ((strength >= 0.48 or bluff) and raises < 2) or (strength >= 0.66 and raises < 4):
                    if RAISE in legal:
                        return RAISE
                call_thresh = 0.28 + 0.06 * raises
                if strength >= call_thresh:
                    return _choose_preferred(legal, CHECK, CALL)
            return CHECK if can_check else _choose_preferred(legal, FOLD, CALL)

        # mixed_strength: stochastic mixed policy scaled by hand strength and raise pressure
        eff = strength - 0.06 * raises
        u = self.rng.random()
        if can_check:
            p_raise = _clamp((eff - 0.35) * 1.4, 0.05, 0.85)
            if RAISE in legal and u < p_raise:
                return RAISE
            return CHECK

        # Facing a bet (CALL / RAISE / FOLD)
        if eff >= 0.60:
            if RAISE in legal and u < 0.65:
                return RAISE
            return _choose_preferred(legal, CALL, CHECK)
        if eff >= 0.38:
            if RAISE in legal and u < 0.20:
                return RAISE
            if u < 0.90:
                return _choose_preferred(legal, CALL, CHECK)
            return _choose_preferred(legal, FOLD, CALL)
        if eff >= 0.24:
            if u < 0.45:
                return _choose_preferred(legal, CALL, CHECK)
            return _choose_preferred(legal, FOLD, CALL)
        if RAISE in legal and raises < 2 and u < 0.06:
            return RAISE
        if u < 0.16:
            return _choose_preferred(legal, CALL, CHECK)
        return _choose_preferred(legal, FOLD, CALL)

    def eval_step(self, state):
        return self.step(state), {}
