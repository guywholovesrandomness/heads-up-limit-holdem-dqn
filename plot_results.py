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


def plot_learning_curves(fixed_log, selfplay_log, out_path):
    hands_f = [h["hand"] / 1000.0 for h in fixed_log["history"]]
    avg_f = [h["val"]["avg_bb_per_100"] for h in fixed_log["history"]]
    rf_f = [h["val"]["by_opponent_bb_per_100"]["raise_first"] for h in fixed_log["history"]]

    hands_s = [h["hand"] / 1000.0 for h in selfplay_log["history"]]
    avg_s = [h["val"]["avg_bb_per_100"] for h in selfplay_log["history"]]
    rf_s = [h["val"]["by_opponent_bb_per_100"]["raise_first"] for h in selfplay_log["history"]]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=300)

    ax = axes[0]
    ax.plot(hands_f, avg_f, marker="o", linewidth=2.0, markersize=4.5, color=BLUE, label="dqn_fixed")
    ax.plot(hands_s, avg_s, marker="s", linewidth=2.0, markersize=4.5, color=CORAL, label="dqn_selfplay")
    ax.axhline(0, color=SLATE, linewidth=0.9, linestyle=":")
    ax.set_title("Trung bình BB/100 trên 3 đối thủ (thẩm định)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Số ván huấn luyện (nghìn ván)")
    ax.set_ylabel("BB/100")
    ax.set_xticks(hands_f)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=9)

    ax = axes[1]
    ax.plot(hands_f, rf_f, marker="o", linewidth=2.0, markersize=4.5, color=BLUE, label="dqn_fixed")
    ax.plot(hands_s, rf_s, marker="s", linewidth=2.0, markersize=4.5, color=CORAL, label="dqn_selfplay")
    ax.axhline(0, color=SLATE, linewidth=0.9, linestyle=":")
    ax.set_title("BB/100 trước đối thủ raise_first (thẩm định)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Số ván huấn luyện (nghìn ván)")
    ax.set_ylabel("BB/100")
    ax.set_xticks(hands_f)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=9)

    fig.tight_layout(pad=1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_test_comparison(eval_data, out_path):
    opponents = ["random", "check_call", "raise_first"]
    fixed_map = {m["opponent"]: m for m in eval_data["dqn_fixed_vs_baselines"]}
    sp_map = {m["opponent"]: m for m in eval_data["dqn_selfplay_vs_baselines"]}

    f_means = [fixed_map[o]["bb_per_100_mean"] for o in opponents]
    f_sds = [fixed_map[o]["bb_per_100_sample_sd"] for o in opponents]
    s_means = [sp_map[o]["bb_per_100_mean"] for o in opponents]
    s_sds = [sp_map[o]["bb_per_100_sample_sd"] for o in opponents]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=300, gridspec_kw={"width_ratios": [1.5, 1.0]})

    # Left: vs random (large scale) & check_call/raise_first on right so bars are easy to read!
    ax = axes[0]
    x = np.arange(len(opponents))
    w = 0.35
    b1 = ax.bar(x - w / 2, f_means, w, yerr=f_sds, capsize=3.5, color=BLUE, label="dqn_fixed", error_kw={"ecolor": NAVY, "lw": 1.0})
    b2 = ax.bar(x + w / 2, s_means, w, yerr=s_sds, capsize=3.5, color=CORAL, label="dqn_selfplay", error_kw={"ecolor": NAVY, "lw": 1.0})
    ax.axhline(0, color=NAVY, linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(opponents)
    ax.set_ylabel("BB/100 (trung bình ± SD qua 3 seed)")
    ax.set_title("Hiệu quả trước 3 đối thủ cơ sở (6.000 ván/cặp)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=9)
    for bars, sds in ((b1, f_sds), (b2, s_sds)):
        for bar, sd in zip(bars, sds):
            val = bar.get_height()
            if val >= 0:
                y_pos = val + sd + 6
                va = "bottom"
            else:
                y_pos = val - sd - 6
                va = "top"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{val:+.1f}".replace(".", ","),
                ha="center",
                va=va,
                fontsize=8,
                color=NAVY,
            )
    ax.set_ylim(-45, 275)

    # Right: zoom-in on check_call, raise_first, and head-to-head
    ax2 = axes[1]
    h2h = eval_data["head_to_head"]
    labels = ["vs check_call", "vs raise_first", "Đối đầu trực tiếp\n(selfplay − fixed)"]
    sp_zoom = [sp_map["check_call"]["bb_per_100_mean"], sp_map["raise_first"]["bb_per_100_mean"], h2h["bb_per_100_mean"]]
    sp_zoom_sd = [sp_map["check_call"]["bb_per_100_sample_sd"], sp_map["raise_first"]["bb_per_100_sample_sd"], h2h["bb_per_100_sample_sd"]]
    fx_zoom = [fixed_map["check_call"]["bb_per_100_mean"], fixed_map["raise_first"]["bb_per_100_mean"]]
    fx_zoom_sd = [fixed_map["check_call"]["bb_per_100_sample_sd"], fixed_map["raise_first"]["bb_per_100_sample_sd"]]

    x2 = np.arange(2)
    rb1 = ax2.bar(x2 - w / 2, fx_zoom, w, yerr=fx_zoom_sd, capsize=3.5, color=BLUE, label="dqn_fixed", error_kw={"ecolor": NAVY, "lw": 1.0})
    rb2 = ax2.bar(x2 + w / 2, sp_zoom[:2], w, yerr=sp_zoom_sd[:2], capsize=3.5, color=CORAL, label="dqn_selfplay", error_kw={"ecolor": NAVY, "lw": 1.0})
    rb3 = ax2.bar([2.0], [sp_zoom[2]], w, yerr=[sp_zoom_sd[2]], capsize=3.5, color=SLATE, label="dqn_selfplay vs dqn_fixed", error_kw={"ecolor": NAVY, "lw": 1.0})
    for bars, sds in ((rb1, fx_zoom_sd), (rb2, sp_zoom_sd[:2]), (rb3, [sp_zoom_sd[2]])):
        for bar, sd in zip(bars, sds):
            val = bar.get_height()
            if val >= 0:
                y_pos = val + sd + 2.5
                va = "bottom"
            else:
                y_pos = val - sd - 2.5
                va = "top"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{val:+.1f}".replace(".", ","),
                ha="center",
                va=va,
                fontsize=8,
                color=NAVY,
            )
    ax2.axhline(0, color=NAVY, linewidth=0.9)
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("BB/100")
    ax2.set_title("Chi tiết đối thủ mạnh & đối đầu trực tiếp", fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_ylim(-30, 102)
    ax2.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=8, loc="upper left")

    fig.tight_layout(pad=1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    setup_style()
    fixed_log = json.loads(Path("logs/train_fixed.json").read_text(encoding="utf-8"))
    selfplay_log = json.loads(Path("logs/train_selfplay.json").read_text(encoding="utf-8"))
    eval_data = json.loads(Path("ket_qua_tuan_2.json").read_text(encoding="utf-8"))

    plot_learning_curves(fixed_log, selfplay_log, Path("figures/duong_hoc_tuan_2.png"))
    plot_test_comparison(eval_data, Path("figures/so_sanh_mo_hinh_tuan_2.png"))
    print("Generated figures successfully.")


if __name__ == "__main__":
    main()
