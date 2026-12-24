import argparse
from importlib.metadata import version
from itertools import combinations
import json
from random import Random
from statistics import mean, stdev

from baselines import BASELINES, BaselineAgent
from poker_env import HeadsUpLimitHoldem


def evaluate_seed(agent_name, opponent_name, hands_per_seat, seed):
    env = HeadsUpLimitHoldem(seed)
    deal_seeds = Random(seed)
    policy_seeds = Random(seed + 2**32)
    payoffs = []
    for _ in range(hands_per_seat):
        deal_seed = deal_seeds.getrandbits(32)
        agent_seed = policy_seeds.getrandbits(32)
        opponent_seed = policy_seeds.getrandbits(32)
        for seat in (0, 1):
            env.seed(deal_seed)
            agents = [BaselineAgent(agent_name, agent_seed), BaselineAgent(opponent_name, opponent_seed)]
            if seat == 1:
                agents.reverse()
            env.set_agents(agents)
            _, rewards = env.run(is_training=False)
            payoffs.append(float(rewards[seat]))

    hands = len(payoffs)
    wins = sum(payoff > 0 for payoff in payoffs)
    ties = payoffs.count(0)
    return {
        "seed": seed,
        "hands": hands,
        "wins": wins,
        "ties": ties,
        "losses": hands - wins - ties,
        "net_bb": sum(payoffs),
        "bb_per_100": 100 * mean(payoffs),
        "win_rate": wins / hands,
    }


def evaluate(hands_per_seat, seeds):
    matches = []
    for agent, opponent in combinations(BASELINES, 2):
        runs = [evaluate_seed(agent, opponent, hands_per_seat, seed) for seed in seeds]
        scores = [run["bb_per_100"] for run in runs]
        matches.append({
            "agent": agent,
            "opponent": opponent,
            "hands": sum(run["hands"] for run in runs),
            "bb_per_100_mean": mean(scores),
            "bb_per_100_sample_sd": stdev(scores) if len(scores) > 1 else None,
            "win_rate_mean": mean(run["win_rate"] for run in runs),
            "runs": runs,
        })
    return {
        "rlcard_version": version("rlcard"),
        "numpy_version": version("numpy"),
        "hands_per_seat_per_seed": hands_per_seat,
        "seeds": seeds,
        "matches": matches,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate heads-up limit hold'em baselines.")
    parser.add_argument("--hands-per-seat", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    args = parser.parse_args()
    if args.hands_per_seat < 1:
        parser.error("--hands-per-seat must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must contain distinct unsigned 32-bit integers")
    print(json.dumps(evaluate(args.hands_per_seat, args.seeds), indent=2))


if __name__ == "__main__":
    main()
