import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
from statistics import mean
import time

import numpy as np
import torch

from baselines import BASELINES, BaselineAgent
from dqn_agent import DQNAgent, DQNConfig, NUM_ACTIONS, OBS_DIM, legal_action_mask
from evaluate_models import evaluate_agent_against_baselines
from poker_env import HeadsUpLimitHoldem

ZERO_OBS = np.zeros(OBS_DIM, dtype=np.float32)
EMPTY_MASK = np.zeros(NUM_ACTIONS, dtype=np.bool_)


def play_training_hand(env, learner, opponent, learner_seat, symmetric_warmup=False):
    """Play one hand and collect transitions strictly from learner_seat's decisions."""
    state, pid = env.reset()
    pending = None
    losses = []

    while not env.is_over():
        if pid == learner_seat:
            obs = state["obs"].astype(np.float32, copy=True)
            mask = legal_action_mask(state["legal_actions"], NUM_ACTIONS)
            if pending is not None:
                prev_obs, prev_action = pending
                learner.store_transition(prev_obs, prev_action, 0.0, obs, mask, False)
                if learner.total_steps % learner.config.train_every == 0:
                    loss = learner.update()
                    if loss is not None:
                        losses.append(loss)
            action = learner.step(state)
            pending = (obs, action)
        else:
            if symmetric_warmup:
                action, _ = learner.select_action(state, epsilon=learner.epsilon)
            else:
                action, _ = opponent.eval_step(state)
        state, pid = env.step(action)

    payoffs = env.get_payoffs()
    reward = float(payoffs[learner_seat])
    if pending is not None:
        prev_obs, prev_action = pending
        learner.store_transition(prev_obs, prev_action, reward, ZERO_OBS, EMPTY_MASK, True)
        if learner.total_steps % learner.config.train_every == 0:
            loss = learner.update()
            if loss is not None:
                losses.append(loss)

    return reward, losses


def select_selfplay_opponent(snapshot_pool, pool_mode, p_latest, rng):
    if not snapshot_pool:
        return None
    if pool_mode == "latest" or len(snapshot_pool) == 1:
        return snapshot_pool[-1]
    if pool_mode == "uniform":
        return rng.choice(snapshot_pool)
    if pool_mode == "mixed":
        if rng.random() < p_latest:
            return snapshot_pool[-1]
        return rng.choice(snapshot_pool[:-1])
    raise ValueError(f"Unknown pool_mode: {pool_mode!r}")


def run_validation(agent, val_hands_per_seat, val_seeds, baselines=BASELINES):
    matches = evaluate_agent_against_baselines(
        agent_name="dqn",
        agent=agent,
        hands_per_seat=val_hands_per_seat,
        seeds=val_seeds,
        baselines=baselines,
        track_actions=False,
    )
    scores = {m["opponent"]: m["bb_per_100_mean"] for m in matches}
    win_rates = {m["opponent"]: m["win_rate_mean"] for m in matches}
    avg_bb_per_100 = mean(scores.values())
    return {
        "avg_bb_per_100": avg_bb_per_100,
        "by_opponent_bb_per_100": scores,
        "by_opponent_win_rate": win_rates,
    }


def train_dqn(
    mode,
    num_hands,
    config,
    save_path=None,
    log_path=None,
    snapshot_dir=None,
    fixed_opponents=BASELINES,
    snapshot_interval=5_000,
    pool_mode="mixed",
    p_latest=0.5,
    opponent_switch_every=250,
    opponent_epsilon=0.05,
    max_pool_size=20,
    eval_every=10_000,
    val_hands_per_seat=500,
    val_seeds=(101, 203),
    verbose=True,
):
    if mode not in ("fixed", "selfplay"):
        raise ValueError(f"mode must be 'fixed' or 'selfplay', got {mode!r}")

    start_time = time.perf_counter()
    env = HeadsUpLimitHoldem(seed=config.seed)
    opp_rng = Random(config.seed + 997)
    learner = DQNAgent(config=config, device="cpu", inference_only=False)

    fixed_agents = {
        name: BaselineAgent(name, seed=config.seed + 100 + idx)
        for idx, name in enumerate(fixed_opponents)
    }
    snapshot_pool = []
    snapshot_files = []
    current_selfplay_opp = None
    history = []

    recent_rewards = []
    recent_losses = []
    best_val_score = float("-inf")
    best_weights = None
    best_hand = 0

    for hand_idx in range(1, num_hands + 1):
        learner_seat = hand_idx % 2
        symmetric_warmup = False

        if mode == "fixed":
            opp_name = opp_rng.choice(fixed_opponents)
            opponent = fixed_agents[opp_name]
        else:
            if not snapshot_pool:
                symmetric_warmup = True
                opponent = None
            else:
                if current_selfplay_opp is None or (hand_idx - 1) % opponent_switch_every == 0:
                    current_selfplay_opp = select_selfplay_opponent(
                        snapshot_pool, pool_mode=pool_mode, p_latest=p_latest, rng=opp_rng
                    )
                opponent = current_selfplay_opp

        reward, losses = play_training_hand(
            env=env,
            learner=learner,
            opponent=opponent,
            learner_seat=learner_seat,
            symmetric_warmup=symmetric_warmup,
        )
        recent_rewards.append(reward)
        recent_losses.extend(losses)

        if mode == "selfplay" and hand_idx % snapshot_interval == 0:
            snap_id = len(snapshot_files) + 1
            snapshot = learner.clone_frozen(
                seed=config.seed + 10_000 + snap_id,
                eval_epsilon=opponent_epsilon,
            )
            snapshot_pool.append(snapshot)
            if max_pool_size is not None and len(snapshot_pool) > max_pool_size:
                snapshot_pool.pop(0)
            if snapshot_dir is not None:
                snap_path = Path(snapshot_dir) / f"snapshot_{hand_idx:06d}.pt"
                snapshot.save(
                    snap_path,
                    metadata={
                        "mode": "selfplay_snapshot",
                        "hand": hand_idx,
                        "snapshot_index": snap_id,
                    },
                )
                snapshot_files.append(str(snap_path))
            else:
                snapshot_files.append(f"memory_snapshot_{hand_idx:06d}")
            # Immediately select next stage's opponent using updated pool.
            current_selfplay_opp = select_selfplay_opponent(
                snapshot_pool, pool_mode=pool_mode, p_latest=p_latest, rng=opp_rng
            )

        if eval_every > 0 and (hand_idx % eval_every == 0 or hand_idx == num_hands):
            val = run_validation(
                agent=learner,
                val_hands_per_seat=val_hands_per_seat,
                val_seeds=val_seeds,
            )
            entry = {
                "hand": hand_idx,
                "total_steps": learner.total_steps,
                "update_steps": learner.update_steps,
                "epsilon": learner.epsilon,
                "train_bb_per_100": 100.0 * mean(recent_rewards) if recent_rewards else 0.0,
                "mean_loss": mean(recent_losses) if recent_losses else None,
                "pool_size": len(snapshot_pool),
                "elapsed_sec": round(time.perf_counter() - start_time, 2),
                "val": val,
            }
            history.append(entry)
            if val["avg_bb_per_100"] > best_val_score:
                best_val_score = val["avg_bb_per_100"]
                best_weights = {k: v.detach().cpu().clone() for k, v in learner.q_net.state_dict().items()}
                best_hand = hand_idx
            if verbose:
                by_opp = val["by_opponent_bb_per_100"]
                print(
                    f"[{mode}] hand={hand_idx:>6d}/{num_hands} eps={learner.epsilon:.3f} "
                    f"loss={entry['mean_loss'] or 0.0:.4f} "
                    f"val_avg={val['avg_bb_per_100']:+6.2f} "
                    f"(rand={by_opp['random']:+6.1f}, cc={by_opp['check_call']:+6.1f}, rf={by_opp['raise_first']:+6.1f}) "
                    f"t={entry['elapsed_sec']:.1f}s",
                    flush=True,
                )
            recent_rewards.clear()
            recent_losses.clear()

    elapsed_total = round(time.perf_counter() - start_time, 2)
    metadata = {
        "mode": mode,
        "num_hands": num_hands,
        "fixed_opponents": list(fixed_opponents) if mode == "fixed" else [],
        "snapshot_interval": snapshot_interval if mode == "selfplay" else None,
        "pool_mode": pool_mode if mode == "selfplay" else None,
        "p_latest": p_latest if mode == "selfplay" else None,
        "opponent_switch_every": opponent_switch_every if mode == "selfplay" else None,
        "opponent_epsilon": opponent_epsilon if mode == "selfplay" else None,
        "max_pool_size": max_pool_size if mode == "selfplay" else None,
        "num_snapshots_saved": len(snapshot_files),
        "val_seeds": list(val_seeds),
        "val_hands_per_seat": val_hands_per_seat,
        "best_val_avg_bb_per_100": best_val_score if best_weights is not None else None,
        "best_val_hand": best_hand if best_weights is not None else None,
        "elapsed_sec": elapsed_total,
        "rlcard_version": version("rlcard"),
        "torch_version": version("torch"),
        "numpy_version": version("numpy"),
    }

    if save_path is not None:
        learner.save(save_path, metadata=metadata)
        if best_weights is not None:
            best_path = Path(save_path).with_name(Path(save_path).stem + "_best_val.pt")
            best_agent = learner.clone_frozen(seed=config.seed)
            best_agent.q_net.load_state_dict(best_weights)
            best_agent.target_net.load_state_dict(best_weights)
            best_meta = dict(metadata, checkpoint_type="best_val", selected_hand=best_hand)
            best_agent.save(best_path, metadata=best_meta)

    summary = {
        "config": asdict(config),
        "metadata": metadata,
        "snapshot_files": snapshot_files,
        "history": history,
    }
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return learner, summary


def main():
    parser = argparse.ArgumentParser(description="Train DQN for Heads-up Limit Texas Hold'em.")
    parser.add_argument("--mode", choices=("fixed", "selfplay"), required=True)
    parser.add_argument("--hands", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-capacity", type=int, default=100_000)
    parser.add_argument("--min-buffer-size", type=int, default=2_000)
    parser.add_argument("--target-update-every", type=int, default=2_000)
    parser.add_argument("--train-every", type=int, default=4)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=int, default=150_000)
    parser.add_argument("--standard-dqn", action="store_true", help="Use standard DQN instead of Double DQN")
    parser.add_argument("--snapshot-interval", type=int, default=5_000)
    parser.add_argument("--pool-mode", choices=("latest", "uniform", "mixed"), default="mixed")
    parser.add_argument("--p-latest", type=float, default=0.5)
    parser.add_argument("--opponent-switch-every", type=int, default=250)
    parser.add_argument("--opponent-epsilon", type=float, default=0.05)
    parser.add_argument("--max-pool-size", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--val-hands-per-seat", type=int, default=500)
    parser.add_argument("--val-seeds", type=int, nargs="+", default=[101, 203])
    parser.add_argument("--save-path", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    config = DQNConfig(
        hidden_dims=tuple(args.hidden_dims),
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        buffer_capacity=args.buffer_capacity,
        min_buffer_size=args.min_buffer_size,
        target_update_every=args.target_update_every,
        train_every=args.train_every,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay_steps=args.epsilon_decay_steps,
        double_dqn=not args.standard_dqn,
        seed=args.seed,
    )
    train_dqn(
        mode=args.mode,
        num_hands=args.hands,
        config=config,
        save_path=args.save_path,
        log_path=args.log_path,
        snapshot_dir=args.snapshot_dir,
        snapshot_interval=args.snapshot_interval,
        pool_mode=args.pool_mode,
        p_latest=args.p_latest,
        opponent_switch_every=args.opponent_switch_every,
        opponent_epsilon=args.opponent_epsilon,
        max_pool_size=args.max_pool_size,
        eval_every=args.eval_every,
        val_hands_per_seat=args.val_hands_per_seat,
        val_seeds=tuple(args.val_seeds),
        verbose=True,
    )


if __name__ == "__main__":
    main()
