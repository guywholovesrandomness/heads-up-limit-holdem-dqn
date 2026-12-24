import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from dqn_agent import DQNConfig
from train import train_dqn


CANDIDATES = [
    {
        "name": "sp_mixed_5k_ddqn_lr1e4",
        "pool_mode": "mixed",
        "p_latest": 0.5,
        "snapshot_interval": 5_000,
        "lr": 1e-4,
        "double_dqn": True,
        "opponent_epsilon": 0.05,
    },
    {
        "name": "sp_latest_5k_ddqn_lr1e4",
        "pool_mode": "latest",
        "p_latest": 1.0,
        "snapshot_interval": 5_000,
        "lr": 1e-4,
        "double_dqn": True,
        "opponent_epsilon": 0.05,
    },
    {
        "name": "sp_uniform_5k_ddqn_lr1e4",
        "pool_mode": "uniform",
        "p_latest": 0.0,
        "snapshot_interval": 5_000,
        "lr": 1e-4,
        "double_dqn": True,
        "opponent_epsilon": 0.05,
    },
    {
        "name": "sp_mixed_2k_ddqn_lr1e4",
        "pool_mode": "mixed",
        "p_latest": 0.5,
        "snapshot_interval": 2_000,
        "lr": 1e-4,
        "double_dqn": True,
        "opponent_epsilon": 0.05,
    },
    {
        "name": "sp_mixed_10k_ddqn_lr1e4",
        "pool_mode": "mixed",
        "p_latest": 0.5,
        "snapshot_interval": 10_000,
        "lr": 1e-4,
        "double_dqn": True,
        "opponent_epsilon": 0.05,
    },
    {
        "name": "sp_mixed_5k_ddqn_lr2e4",
        "pool_mode": "mixed",
        "p_latest": 0.5,
        "snapshot_interval": 5_000,
        "lr": 2e-4,
        "double_dqn": True,
        "opponent_epsilon": 0.05,
    },
    {
        "name": "sp_mixed_5k_std_lr1e4",
        "pool_mode": "mixed",
        "p_latest": 0.5,
        "snapshot_interval": 5_000,
        "lr": 1e-4,
        "double_dqn": False,
        "opponent_epsilon": 0.05,
    },
]


def run_single_candidate(candidate, hands, seed, val_hands_per_seat, val_seeds):
    torch.set_num_threads(1)
    cfg = DQNConfig(
        hidden_dims=(256, 256),
        lr=candidate["lr"],
        gamma=0.99,
        batch_size=128,
        buffer_capacity=100_000,
        min_buffer_size=2_000,
        target_update_every=2_000,
        train_every=4,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=int(hands * 1.5),
        double_dqn=candidate["double_dqn"],
        seed=seed,
    )
    _, summary = train_dqn(
        mode="selfplay",
        num_hands=hands,
        config=cfg,
        save_path=None,
        log_path=None,
        snapshot_dir=None,
        snapshot_interval=candidate["snapshot_interval"],
        pool_mode=candidate["pool_mode"],
        p_latest=candidate["p_latest"],
        opponent_switch_every=250,
        opponent_epsilon=candidate["opponent_epsilon"],
        max_pool_size=20,
        eval_every=hands // 5,
        val_hands_per_seat=val_hands_per_seat,
        val_seeds=tuple(val_seeds),
        verbose=False,
    )
    final_val = summary["history"][-1]["val"]
    by_opp = final_val["by_opponent_bb_per_100"]
    return {
        "name": candidate["name"],
        "params": candidate,
        "config": asdict(cfg),
        "elapsed_sec": summary["metadata"]["elapsed_sec"],
        "num_snapshots": summary["metadata"]["num_snapshots_saved"],
        "final_val_avg_bb_per_100": final_val["avg_bb_per_100"],
        "final_val_min_bb_per_100": min(by_opp.values()),
        "final_val_by_opponent_bb_per_100": by_opp,
        "final_val_by_opponent_win_rate": final_val["by_opponent_win_rate"],
        "best_val_avg_bb_per_100": summary["metadata"]["best_val_avg_bb_per_100"],
        "best_val_hand": summary["metadata"]["best_val_hand"],
        "history": summary["history"],
    }


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for self-play DQN.")
    parser.add_argument("--hands", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=2001)
    parser.add_argument("--val-hands-per-seat", type=int, default=500)
    parser.add_argument("--val-seeds", type=int, nargs="+", default=[101, 203])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("logs/ket_qua_thu_nghiem_tham_so.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(
                run_single_candidate,
                cand,
                args.hands,
                args.seed,
                args.val_hands_per_seat,
                args.val_seeds,
            ): cand["name"]
            for cand in CANDIDATES
        }
        for future in as_completed(future_map):
            res = future.result()
            results.append(res)
            by_opp = res["final_val_by_opponent_bb_per_100"]
            print(
                f"[done] {res['name']:<26s} avg={res['final_val_avg_bb_per_100']:+6.2f} "
                f"min={res['final_val_min_bb_per_100']:+6.2f} "
                f"(rand={by_opp['random']:+6.1f}, cc={by_opp['check_call']:+6.1f}, rf={by_opp['raise_first']:+6.1f}) "
                f"t={res['elapsed_sec']:.1f}s",
                flush=True,
            )

    order = {cand["name"]: idx for idx, cand in enumerate(CANDIDATES)}
    results.sort(key=lambda r: order[r["name"]])
    best = max(results, key=lambda r: (r["final_val_avg_bb_per_100"], r["final_val_min_bb_per_100"]))

    payload = {
        "tuning_hands": args.hands,
        "training_seed": args.seed,
        "val_hands_per_seat": args.val_hands_per_seat,
        "val_seeds": args.val_seeds,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "selected_best": best["name"],
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Selected best: {best['name']} (avg={best['final_val_avg_bb_per_100']:+.2f} BB/100)")


if __name__ == "__main__":
    main()
