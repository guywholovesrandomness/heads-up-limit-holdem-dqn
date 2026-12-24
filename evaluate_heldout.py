import argparse
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev

from baselines import BASELINES, BaselineAgent
from dqn_agent import DQNAgent, NUM_ACTIONS
from evaluate_models import ACTION_NAMES, make_baseline_factory, make_dqn_factory
from heldout_opponents import HELDOUT_DESCRIPTIONS, HELDOUT_OPPONENTS, HeldOutOpponentAgent
from poker_env import CHECK, FOLD, HeadsUpLimitHoldem


def make_heldout_factory(name):
    def factory(seed):
        return HeldOutOpponentAgent(name, seed=seed)
    return factory


def evaluate_detailed_seed(agent_factory, opponent_factory, hands_per_seat, seed):
    env = HeadsUpLimitHoldem(seed)
    deal_seeds = Random(seed)
    policy_seeds = Random(seed + 2**32)
    payoffs = []
    action_counts = [0] * NUM_ACTIONS
    free_check_opportunities = 0
    free_folds = 0

    for _ in range(hands_per_seat):
        deal_seed = deal_seeds.getrandbits(32)
        agent_seed = policy_seeds.getrandbits(32)
        opponent_seed = policy_seeds.getrandbits(32)
        for seat in (0, 1):
            env.seed(deal_seed)
            agent = agent_factory(agent_seed)
            opponent = opponent_factory(opponent_seed)
            players = [agent, opponent] if seat == 0 else [opponent, agent]

            state, pid = env.reset()
            while not env.is_over():
                legal = state["legal_actions"]
                action, _ = players[pid].eval_step(state)
                if pid == seat:
                    action_counts[int(action)] += 1
                    if CHECK in legal:
                        free_check_opportunities += 1
                        if int(action) == FOLD:
                            free_folds += 1
                state, pid = env.step(action)

            rewards = env.get_payoffs()
            payoffs.append(float(rewards[seat]))

    hands = len(payoffs)
    wins = sum(payoff > 0 for payoff in payoffs)
    ties = payoffs.count(0)
    total_actions = sum(action_counts)
    return {
        "seed": seed,
        "hands": hands,
        "wins": wins,
        "ties": ties,
        "losses": hands - wins - ties,
        "net_bb": sum(payoffs),
        "bb_per_100": 100.0 * mean(payoffs),
        "win_rate": wins / hands,
        "action_counts": {ACTION_NAMES[i]: action_counts[i] for i in range(NUM_ACTIONS)},
        "action_rates": {
            ACTION_NAMES[i]: (action_counts[i] / total_actions if total_actions else 0.0)
            for i in range(NUM_ACTIONS)
        },
        "free_check_opportunities": free_check_opportunities,
        "free_folds": free_folds,
        "free_fold_rate": (free_folds / free_check_opportunities if free_check_opportunities else 0.0),
    }


def evaluate_detailed_matchup(agent_name, agent_factory, opponent_name, opponent_factory, hands_per_seat, seeds):
    runs = [
        evaluate_detailed_seed(agent_factory, opponent_factory, hands_per_seat, seed)
        for seed in seeds
    ]
    scores = [run["bb_per_100"] for run in runs]
    total_counts = {
        name: sum(run["action_counts"][name] for run in runs)
        for name in ACTION_NAMES.values()
    }
    total_actions = sum(total_counts.values())
    total_free_checks = sum(run["free_check_opportunities"] for run in runs)
    total_free_folds = sum(run["free_folds"] for run in runs)
    return {
        "agent": agent_name,
        "opponent": opponent_name,
        "hands": sum(run["hands"] for run in runs),
        "bb_per_100_mean": mean(scores),
        "bb_per_100_sample_sd": stdev(scores) if len(scores) > 1 else None,
        "win_rate_mean": mean(run["win_rate"] for run in runs),
        "action_counts": total_counts,
        "action_rates": {
            name: (count / total_actions if total_actions else 0.0)
            for name, count in total_counts.items()
        },
        "free_check_opportunities": total_free_checks,
        "free_folds": total_free_folds,
        "free_fold_rate": (total_free_folds / total_free_checks if total_free_checks else 0.0),
        "runs": runs,
    }


def summarize_against_heldout(matches):
    means = [m["bb_per_100_mean"] for m in matches]
    win_rates = [m["win_rate_mean"] for m in matches]
    positive_count = sum(1 for v in means if v > 0)
    worst = min(matches, key=lambda m: m["bb_per_100_mean"])
    best = max(matches, key=lambda m: m["bb_per_100_mean"])
    return {
        "avg_bb_per_100": mean(means),
        "min_bb_per_100": worst["bb_per_100_mean"],
        "worst_opponent": worst["opponent"],
        "max_bb_per_100": best["bb_per_100_mean"],
        "best_opponent": best["opponent"],
        "avg_win_rate": mean(win_rates),
        "positive_matchups": positive_count,
        "total_matchups": len(matches),
    }


def evaluate_heldout_suite(
    fixed_model_path,
    selfplay_model_path,
    hands_per_seat=1000,
    seeds=(307, 409, 521),
    opponents=HELDOUT_OPPONENTS,
):
    fixed_agent, fixed_meta = DQNAgent.load(fixed_model_path, inference_only=True)
    selfplay_agent, selfplay_meta = DQNAgent.load(selfplay_model_path, inference_only=True)

    dqn_fixed_matches = [
        evaluate_detailed_matchup(
            "dqn_fixed",
            make_dqn_factory(fixed_agent),
            opp,
            make_heldout_factory(opp),
            hands_per_seat,
            seeds,
        )
        for opp in opponents
    ]
    dqn_selfplay_matches = [
        evaluate_detailed_matchup(
            "dqn_selfplay",
            make_dqn_factory(selfplay_agent),
            opp,
            make_heldout_factory(opp),
            hands_per_seat,
            seeds,
        )
        for opp in opponents
    ]
    baseline_reference = {}
    for b_name in BASELINES:
        b_matches = [
            evaluate_detailed_matchup(
                b_name,
                make_baseline_factory(b_name),
                opp,
                make_heldout_factory(opp),
                hands_per_seat,
                seeds,
            )
            for opp in opponents
        ]
        baseline_reference[b_name] = {
            "summary": summarize_against_heldout(b_matches),
            "matches": b_matches,
        }

    head_to_head = evaluate_detailed_matchup(
        "dqn_selfplay",
        make_dqn_factory(selfplay_agent),
        "dqn_fixed",
        make_dqn_factory(fixed_agent),
        hands_per_seat,
        seeds,
    )

    return {
        "rlcard_version": version("rlcard"),
        "numpy_version": version("numpy"),
        "torch_version": version("torch"),
        "hands_per_seat_per_seed": hands_per_seat,
        "seeds": list(seeds),
        "chip_conversion": "1 BB = 2 chips; RLCard payoffs are directly in BB; BB/100 = 100 * mean(payoffs)",
        "heldout_opponents": {opp: HELDOUT_DESCRIPTIONS[opp] for opp in opponents},
        "models": {
            "dqn_fixed": {"path": str(fixed_model_path), "metadata": fixed_meta},
            "dqn_selfplay": {"path": str(selfplay_model_path), "metadata": selfplay_meta},
        },
        "dqn_fixed_vs_heldout": {
            "summary": summarize_against_heldout(dqn_fixed_matches),
            "matches": dqn_fixed_matches,
        },
        "dqn_selfplay_vs_heldout": {
            "summary": summarize_against_heldout(dqn_selfplay_matches),
            "matches": dqn_selfplay_matches,
        },
        "baselines_vs_heldout": baseline_reference,
        "head_to_head_heldout_seeds": head_to_head,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained DQN models against unseen held-out opponents.")
    parser.add_argument("--fixed-model", type=Path, default=Path("models/dqn_fixed.pt"))
    parser.add_argument("--selfplay-model", type=Path, default=Path("models/dqn_selfplay.pt"))
    parser.add_argument("--hands-per-seat", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[307, 409, 521])
    parser.add_argument("--output", type=Path, default=Path("ket_qua_tuan_4.json"))
    args = parser.parse_args()

    payload = evaluate_heldout_suite(
        fixed_model_path=args.fixed_model,
        selfplay_model_path=args.selfplay_model,
        hands_per_seat=args.hands_per_seat,
        seeds=args.seeds,
    )
    text = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")

    # Print concise summary to stdout
    print(f"Saved held-out evaluation to {args.output}")
    for key in ("dqn_fixed_vs_heldout", "dqn_selfplay_vs_heldout"):
        s = payload[key]["summary"]
        print(
            f"[{key}] avg={s['avg_bb_per_100']:+.2f} BB/100, "
            f"min={s['min_bb_per_100']:+.2f} ({s['worst_opponent']}), "
            f"max={s['max_bb_per_100']:+.2f} ({s['best_opponent']}), "
            f"positive={s['positive_matchups']}/{s['total_matchups']}"
        )
        for m in payload[key]["matches"]:
            print(
                f"  vs {m['opponent']:<18s}: {m['bb_per_100_mean']:+7.2f} ± {m['bb_per_100_sample_sd']:5.2f} BB/100 "
                f"(win={m['win_rate_mean']*100:5.2f}%, free_fold={m['free_fold_rate']*100:4.2f}%)"
            )
    h2h = payload["head_to_head_heldout_seeds"]
    print(
        f"[head_to_head on {args.seeds}] dqn_selfplay vs dqn_fixed: "
        f"{h2h['bb_per_100_mean']:+.2f} ± {h2h['bb_per_100_sample_sd']:.2f} BB/100"
    )


if __name__ == "__main__":
    main()
