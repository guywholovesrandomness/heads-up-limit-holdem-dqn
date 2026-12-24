import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#172B42"
BLUE = "#215483"
CORAL = "#B85A3A"
SLATE = "#516171"
TEAL = "#2A7B76"
AMBER = "#C68B2C"
GRID = "#D7E0E7"


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
        "font.size": 10,
        "axes.edgecolor": SLATE,
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_heldout_comparison(data, out_path):
    opponents = [
        "tight_passive",
        "tight_aggressive",
        "mixed_strength",
        "loose_passive",
        "loose_aggressive",
    ]
    short_labels = [
        "Tight-\nPassive",
        "Tight-\nAggressive",
        "Mixed-\nStrength",
        "Loose-\nPassive",
        "Loose-\nAggressive",
    ]

    fx_map = {m["opponent"]: m for m in data["dqn_fixed_vs_heldout"]["matches"]}
    sp_map = {m["opponent"]: m for m in data["dqn_selfplay_vs_heldout"]["matches"]}
    cc_map = {m["opponent"]: m for m in data["baselines_vs_heldout"]["check_call"]["matches"]}

    f_means = [fx_map[o]["bb_per_100_mean"] for o in opponents]
    f_sds = [fx_map[o]["bb_per_100_sample_sd"] for o in opponents]
    s_means = [sp_map[o]["bb_per_100_mean"] for o in opponents]
    s_sds = [sp_map[o]["bb_per_100_sample_sd"] for o in opponents]
    c_means = [cc_map[o]["bb_per_100_mean"] for o in opponents]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.85, 1.0]})

    # Left: Per-opponent grouped bar chart with error bars
    ax = axes[0]
    x = np.arange(len(opponents))
    w = 0.27
    b1 = ax.bar(x - w, f_means, w, yerr=f_sds, capsize=3.0, color=BLUE, label="dqn_fixed", error_kw={"ecolor": NAVY, "lw": 0.9})
    b2 = ax.bar(x, s_means, w, yerr=s_sds, capsize=3.0, color=CORAL, label="dqn_selfplay", error_kw={"ecolor": NAVY, "lw": 0.9})
    ax.bar(x + w, c_means, w, color="#A8B5C2", label="check_call (đối chứng)", alpha=0.85)
    ax.axhline(0, color=NAVY, linewidth=0.95)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylabel("BB/100 (trung bình ± SD qua 3 seed)")
    ax.set_title("Hiệu quả trên 5 đối thủ chưa gặp (6.000 ván/cặp)", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.2, loc="lower left")

    for bars, sds in ((b1, f_sds), (b2, s_sds)):
        for bar, sd in zip(bars, sds):
            val = bar.get_height()
            if val >= 0:
                y_pos = val + sd + 2.8
                va = "bottom"
            else:
                y_pos = val - sd - 2.8
                va = "top"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{val:+.1f}".replace(".", ","),
                ha="center",
                va=va,
                fontsize=7.3,
                color=NAVY,
            )
    ax.set_ylim(-96, 62)

    # Right: Summary comparison (mean across 5 heldout, worst-case min, head-to-head)
    ax2 = axes[1]
    fx_sum = data["dqn_fixed_vs_heldout"]["summary"]
    sp_sum = data["dqn_selfplay_vs_heldout"]["summary"]
    h2h = data["head_to_head_heldout_seeds"]

    cats = ["Trung bình\n5 đối thủ", "Trường hợp\nxấu nhất", "Đối đầu trực tiếp\n(SP − Fixed)"]
    x2 = np.arange(2)
    w2 = 0.34
    rb1 = ax2.bar(x2 - w2 / 2, [fx_sum["avg_bb_per_100"], fx_sum["min_bb_per_100"]], w2, color=BLUE, label="dqn_fixed")
    rb2 = ax2.bar(x2 + w2 / 2, [sp_sum["avg_bb_per_100"], sp_sum["min_bb_per_100"]], w2, color=CORAL, label="dqn_selfplay")
    rb3 = ax2.bar([2.0], [h2h["bb_per_100_mean"]], w2, yerr=[h2h["bb_per_100_sample_sd"]], capsize=3.0, color=SLATE, label="Self-play vs Fixed", error_kw={"ecolor": NAVY, "lw": 0.9})

    for bars in (rb1, rb2):
        for bar in bars:
            val = bar.get_height()
            y_pos = val + 2.5 if val >= 0 else val - 2.5
            va = "bottom" if val >= 0 else "top"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{val:+.1f}".replace(".", ","),
                ha="center",
                va=va,
                fontsize=7.8,
                color=NAVY,
            )
    val_h = rb3[0].get_height()
    ax2.text(
        2.0,
        val_h + h2h["bb_per_100_sample_sd"] + 2.5,
        f"{val_h:+.2f}".replace(".", ","),
        ha="center",
        va="bottom",
        fontsize=7.8,
        color=NAVY,
    )

    ax2.axhline(0, color=NAVY, linewidth=0.95)
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(cats, fontsize=8.2)
    ax2.set_ylabel("BB/100")
    ax2.set_title("Tổng hợp tổng quát hóa (seeds 307, 409, 521)", fontsize=10.0, fontweight="bold", pad=8)
    ax2.set_ylim(-92, 34)
    ax2.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8, loc="upper left")

    fig.tight_layout(pad=1.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_action_diagnostics(data, out_path):
    opponents = [
        "tight_passive",
        "tight_aggressive",
        "mixed_strength",
        "loose_passive",
        "loose_aggressive",
    ]
    labels = ["TP", "TAG", "Mixed", "LP", "LAG"]

    fx_map = {m["opponent"]: m for m in data["dqn_fixed_vs_heldout"]["matches"]}
    sp_map = {m["opponent"]: m for m in data["dqn_selfplay_vs_heldout"]["matches"]}

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=300)

    # Left: Average action distribution across all 5 held-out opponents
    ax = axes[0]
    actions = ["raise", "call", "check", "fold"]
    act_labels = ["Raise", "Call", "Check", "Fold"]
    fx_rates = [100.0 * np.mean([fx_map[o]["action_rates"][a] for o in opponents]) for a in actions]
    sp_rates = [100.0 * np.mean([sp_map[o]["action_rates"][a] for o in opponents]) for a in actions]

    x = np.arange(len(actions))
    w = 0.35
    b1 = ax.bar(x - w / 2, fx_rates, w, color=BLUE, label="dqn_fixed")
    b2 = ax.bar(x + w / 2, sp_rates, w, color=CORAL, label="dqn_selfplay")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.4,
                f"{val:.1f}%".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=NAVY,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(act_labels)
    ax.set_ylabel("Tỷ lệ chọn hành động (%)")
    ax.set_title("Phân bố hành động trung bình trước 5 đối thủ held-out", fontsize=10.0, fontweight="bold", pad=8)
    ax.set_ylim(0, 80)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.5)

    # Right: Free-fold rate (folding when CHECK is free!) per opponent
    ax2 = axes[1]
    fx_ff = [100.0 * fx_map[o]["free_fold_rate"] for o in opponents]
    sp_ff = [100.0 * sp_map[o]["free_fold_rate"] for o in opponents]
    x2 = np.arange(len(opponents))
    rb1 = ax2.bar(x2 - w / 2, fx_ff, w, color=BLUE, label="dqn_fixed")
    rb2 = ax2.bar(x2 + w / 2, sp_ff, w, color=CORAL, label="dqn_selfplay")
    for bars in (rb1, rb2):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.35,
                f"{val:.1f}%".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=NAVY,
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Tỷ lệ bỏ bài khi check miễn phí (%)")
    ax2.set_title("Tỷ lệ bỏ bài bất hợp lý (Free-Fold) theo đối thủ", fontsize=10.0, fontweight="bold", pad=8)
    ax2.set_ylim(0, 13.5)
    ax2.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.5, loc="upper right")

    fig.tight_layout(pad=1.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    setup_style()
    data = json.loads(Path("ket_qua_tuan_4.json").read_text(encoding="utf-8"))
    plot_heldout_comparison(data, Path("figures/ket_qua_heldout_tuan_4.png"))
    plot_action_diagnostics(data, Path("figures/phan_bo_hanh_dong_tuan_4.png"))
    print("Generated Week 4 figures successfully.")


if __name__ == "__main__":
    main()
