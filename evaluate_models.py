import argparse
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev

from baselines import BASELINES, BaselineAgent
from dqn_agent import DQNAgent, NUM_ACTIONS
from poker_env import CALL, CHECK, FOLD, RAISE, HeadsUpLimitHoldem

ACTION_NAMES = {
    CALL: "call",
    RAISE: "raise",
    FOLD: "fold",
    CHECK: "check",
}


def make_baseline_factory(name):
    def factory(seed):
        return BaselineAgent(name, seed)
    return factory


def make_dqn_factory(agent):
    def factory(seed):
        # Greedy eval_step is deterministic; seed is ignored unless eval_epsilon > 0.
        return agent
    return factory


def evaluate_matchup_seed(agent_factory, opponent_factory, hands_per_seat, seed, track_actions=False):
    env = HeadsUpLimitHoldem(seed)
    deal_seeds = Random(seed)
    policy_seeds = Random(seed + 2**32)
    payoffs = []
    action_counts = [0] * NUM_ACTIONS if track_actions else None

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
                action, _ = players[pid].eval_step(state)
                if track_actions and pid == seat:
                    action_counts[int(action)] += 1
                state, pid = env.step(action)

            rewards = env.get_payoffs()
            payoffs.append(float(rewards[seat]))

    hands = len(payoffs)
    wins = sum(payoff > 0 for payoff in payoffs)
    ties = payoffs.count(0)
    result = {
        "seed": seed,
        "hands": hands,
        "wins": wins,
        "ties": ties,
        "losses": hands - wins - ties,
        "net_bb": sum(payoffs),
        "bb_per_100": 100.0 * mean(payoffs),
        "win_rate": wins / hands,
    }
    if track_actions:
        total_actions = sum(action_counts)
        result["action_counts"] = {ACTION_NAMES[i]: action_counts[i] for i in range(NUM_ACTIONS)}
        result["action_rates"] = {
            ACTION_NAMES[i]: (action_counts[i] / total_actions if total_actions else 0.0)
            for i in range(NUM_ACTIONS)
        }
    return result


def evaluate_matchup(
    agent_name,
    agent_factory,
    opponent_name,
    opponent_factory,
    hands_per_seat,
    seeds,
    track_actions=False,
):
    runs = [
        evaluate_matchup_seed(
            agent_factory,
            opponent_factory,
            hands_per_seat,
            seed,
            track_actions=track_actions,
        )
        for seed in seeds
    ]
    scores = [run["bb_per_100"] for run in runs]
    summary = {
        "agent": agent_name,
        "opponent": opponent_name,
        "hands": sum(run["hands"] for run in runs),
        "bb_per_100_mean": mean(scores),
        "bb_per_100_sample_sd": stdev(scores) if len(scores) > 1 else None,
        "win_rate_mean": mean(run["win_rate"] for run in runs),
        "runs": runs,
    }
    if track_actions:
        total_counts = {
            name: sum(run["action_counts"][name] for run in runs)
            for name in ACTION_NAMES.values()
        }
        total_actions = sum(total_counts.values())
        summary["action_counts"] = total_counts
        summary["action_rates"] = {
            name: (count / total_actions if total_actions else 0.0)
            for name, count in total_counts.items()
        }
    return summary


def evaluate_agent_against_baselines(agent_name, agent, hands_per_seat, seeds, baselines=BASELINES, track_actions=True):
    agent_factory = make_dqn_factory(agent)
    matches = []
    for opp_name in baselines:
        matches.append(
            evaluate_matchup(
                agent_name=agent_name,
                agent_factory=agent_factory,
                opponent_name=opp_name,
                opponent_factory=make_baseline_factory(opp_name),
                hands_per_seat=hands_per_seat,
                seeds=seeds,
                track_actions=track_actions,
            )
        )
    return matches


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained DQN models using paired deals.")
    parser.add_argument("--fixed-model", type=Path, required=True, help="Path to fixed-opponent DQN checkpoint")
    parser.add_argument("--selfplay-model", type=Path, required=True, help="Path to self-play DQN checkpoint")
    parser.add_argument("--hands-per-seat", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    fixed_agent, fixed_meta = DQNAgent.load(args.fixed_model, inference_only=True)
    selfplay_agent, selfplay_meta = DQNAgent.load(args.selfplay_model, inference_only=True)

    fixed_vs_baselines = evaluate_agent_against_baselines(
        "dqn_fixed", fixed_agent, args.hands_per_seat, args.seeds, track_actions=True
    )
    selfplay_vs_baselines = evaluate_agent_against_baselines(
        "dqn_selfplay", selfplay_agent, args.hands_per_seat, args.seeds, track_actions=True
    )
    head_to_head = evaluate_matchup(
        agent_name="dqn_selfplay",
        agent_factory=make_dqn_factory(selfplay_agent),
        opponent_name="dqn_fixed",
        opponent_factory=make_dqn_factory(fixed_agent),
        hands_per_seat=args.hands_per_seat,
        seeds=args.seeds,
        track_actions=True,
    )

    payload = {
        "rlcard_version": version("rlcard"),
        "numpy_version": version("numpy"),
        "torch_version": version("torch"),
        "hands_per_seat_per_seed": args.hands_per_seat,
        "seeds": args.seeds,
        "chip_conversion": "1 BB = 2 chips; RLCard payoffs are directly in BB; BB/100 = 100 * mean(payoffs)",
        "models": {
            "dqn_fixed": {"path": str(args.fixed_model), "metadata": fixed_meta},
            "dqn_selfplay": {"path": str(args.selfplay_model), "metadata": selfplay_meta},
        },
        "dqn_fixed_vs_baselines": fixed_vs_baselines,
        "dqn_selfplay_vs_baselines": selfplay_vs_baselines,
        "head_to_head": head_to_head,
    }

    text = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
