# Heads-up Limit Texas Hold'em Reinforcement Learning Agent (Project 1)

**Author:** Tạ Đình Quốc  
**Supervisor:** Ths. Vũ Đức Vượng  
**Institution:** School of Information and Communication Technology (SoICT), Hanoi University of Science and Technology (HUST)

This project implements and evaluates Deep Q-Network (DQN) agents for **Heads-up Limit Texas Hold'em** (virtual chips only, `1 BB = 2 chips`) using Python, RLCard 1.2.0, and PyTorch. It compares fixed-opponent training (`dqn_fixed`) against frozen-snapshot self-play (`dqn_selfplay`) under an equal training budget of 100,000 hands, evaluates generalization against five unseen held-out opponents on an independent seed set, and provides an interactive web simulator to play directly against the trained agents.

## Project Structure

- `poker_env.py`: Custom `HeadsUpLimitHoldem` wrapper over RLCard 1.2.0 enforcing heads-up postflop turn order (big blind acts first on flop/turn/river), clean initial raise-count history, and strict illegal-action rejection.
- `baselines.py`: Three Week-1 baseline agents (`random`, `check_call`, `raise_first`).
- `dqn_agent.py`: PyTorch MLP Q-network (`72 -> 256 -> 256 -> 4`), seeded cyclic `ReplayBuffer`, and `DQNAgent` supporting both standard DQN and Double DQN with strict legal-action masking during action selection and TD-target computation.
- `train.py`: Unified training script for `fixed` and `selfplay` modes with frozen snapshot saving and JSON logging.
- `tune_selfplay.py`: Parallel hyperparameter search across 7 self-play configurations (`50,000` hands each, validated on seeds `[101, 203]`).
- `heldout_opponents.py`: Five unseen held-out opponents (`tight_passive`, `tight_aggressive`, `loose_passive`, `loose_aggressive`, `mixed_strength`) using strictly observable state (`raw_obs`) and zero free-folds.
- `evaluate.py`, `evaluate_models.py`, `evaluate_heldout.py`: Paired-deal seat-swapping evaluation suites reporting `BB/100`, sample SD across seeds, win rate, action distributions, and free-fold diagnostics.
- `play_ui.py`: Zero-dependency local web interface (`http.server` + HTML/CSS/JS) to play Heads-up Limit Texas Hold'em directly against `dqn_selfplay`, `dqn_fixed`, or any baseline/held-out opponent, with post-hand Q-value inspection.
- `plot_results.py`, `plot_final_results.py`: Publication-quality figure generation scripts (`figures/`).
- `generate_report_week2.py`, `generate_final_report.py`: Reproducible DOCX/PDF report generators (`Bao_cao_tong_ket_Project1_Ta_Dinh_Quoc.docx` / `.pdf`).
- `test_week1.py`, `test_dqn.py`, `test_week4.py`: 25 automated `unittest` tests covering rules, masking, no hidden-information leakage, training/evaluation repeatability, held-out opponents, and UI HTTP API.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Running Tests & Evaluations

```bash
# Run all 25 unit tests
python -m unittest -v

# Reproduce Week 1 baseline benchmark (seeds 11, 29, 47; 18,000 hands)
python evaluate.py --hands-per-seat 1000 --seeds 11 29 47

# Reproduce Week 2-3 model comparison on baseline test seeds (42,000 hands)
python evaluate_models.py --fixed-model models/dqn_fixed.pt --selfplay-model models/dqn_selfplay.pt --hands-per-seat 1000 --seeds 11 29 47 --output ket_qua_tuan_2.json

# Reproduce Week 4 held-out generalization benchmark (seeds 307, 409, 521; 156,000 hands)
python evaluate_heldout.py --fixed-model models/dqn_fixed.pt --selfplay-model models/dqn_selfplay.pt --hands-per-seat 1000 --seeds 307 409 521 --output ket_qua_tuan_4.json
```

## Training From Scratch

```bash
# Train fixed-opponent DQN (100,000 hands, seed 1001)
python train.py --mode fixed --hands 100000 --seed 1001 --save-path models/dqn_fixed.pt --log-path logs/train_fixed.json

# Tune self-play hyperparameters (7 configs x 50,000 hands, seed 2001)
python tune_selfplay.py --hands 50000 --seed 2001 --val-seeds 101 203

# Train selected self-play DQN configuration (100,000 hands, seed 1001)
python train.py --mode selfplay --hands 100000 --seed 1001 --standard-dqn --pool-mode mixed --snapshot-interval 5000 --save-path models/dqn_selfplay.pt --log-path logs/train_selfplay.json --snapshot-dir models/selfplay_snapshots
```

## Playing Against the AI (Web Simulator)

```bash
python play_ui.py --host 127.0.0.1 --port 8000 --opponent dqn_selfplay
```

Open `http://127.0.0.1:8000` in your browser to play Heads-up Limit Texas Hold'em against `dqn_selfplay`, `dqn_fixed`, or any baseline/held-out bot. Keyboard shortcuts: `F` (Fold), `X` (Check), `C` (Call), `R` (Raise), `N` (New Hand).

## Key Results Summary

All evaluations use paired deals with seat swapping (`1,000` deals × `2` seats × `3` seeds = `6,000` hands per matchup; `1 BB = 2 chips`).

| Evaluation Suite | Seeds | `dqn_fixed` (BB/100) | `dqn_selfplay` (BB/100) |
| --- | --- | ---: | ---: |
| vs `random` | `[11, 29, 47]` | `+231.08 ± 7.73` | `+166.86 ± 6.35` |
| vs `check_call` | `[11, 29, 47]` | `+9.88 ± 8.12` | `-12.14 ± 4.28` |
| vs `raise_first` | `[11, 29, 47]` | `+2.28 ± 3.31` | `+56.51 ± 27.00` |
| vs `tight_passive` (held-out) | `[307, 409, 521]` | `+45.00 ± 2.79` | `+25.95 ± 1.20` |
| vs `tight_aggressive` (held-out) | `[307, 409, 521]` | `+17.62 ± 4.24` | `+9.20 ± 5.16` |
| vs `mixed_strength` (held-out) | `[307, 409, 521]` | `+35.66 ± 2.05` | `+21.27 ± 3.88` |
| vs `loose_passive` (held-out) | `[307, 409, 521]` | `-28.93 ± 1.44` | `-26.32 ± 4.66` |
| vs `loose_aggressive` (held-out) | `[307, 409, 521]` | `-75.02 ± 8.92` | `-71.00 ± 1.81` |
| **Held-out 5-opponent Mean** | `[307, 409, 521]` | **`-1.13`** | **`-8.18`** |
| **Head-to-Head (`selfplay` vs `fixed`)** | `[11, 29, 47]` / `[307, 409, 521]` | — | **`+0.36 ± 9.30` / `+0.13 ± 7.29`** |
