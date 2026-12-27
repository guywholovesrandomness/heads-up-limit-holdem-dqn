from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

NAVY = "#172B42"
OUT_DIR = Path("figures/equations")

EQUATIONS = {
    "eq_return": r"$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k}$",
    "eq_q_pi": r"$Q^{\pi}(s, a) = \mathbb{E}_{\pi}\,\left[\,G_t \mid s_t = s,\; a_t = a\,\right]$",
    "eq_bellman": r"$Q^{*}(s, a) = \mathbb{E}\,\left[\,r_t + \gamma \max_{a'}\, Q^{*}(s_{t+1}, a') \mid s_t = s,\; a_t = a\,\right]$",
    "eq_qlearning": r"$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha\,\left[\, r_t + \gamma \max_{a'}\, Q(s_{t+1}, a') - Q(s_t, a_t) \,\right]$",
    "eq_greedy_mask": r"$a^{*} = \arg\max_{a \in \mathcal{A}(s)}\, Q(s, a; \theta), \qquad Q(s, a; \theta) = -\infty \;\; \forall\, a \notin \mathcal{A}(s)$",
    "eq_td_dqn": r"$y_t^{\mathrm{DQN}} = r_t + \gamma (1 - d_t) \max_{a' \in \mathcal{A}(s_{t+1})}\, Q(s_{t+1}, a'; \theta^{-})$",
    "eq_td_ddqn": r"$y_t^{\mathrm{DDQN}} = r_t + \gamma (1 - d_t)\, Q\,\left(s_{t+1},\; \arg\max_{a' \in \mathcal{A}(s_{t+1})}\, Q(s_{t+1}, a'; \theta);\; \theta^{-}\right)$",
    "eq_loss": r"$\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s', d) \sim \mathcal{D}}\,\left[\,\mathrm{SmoothL1}\left(y - Q(s, a; \theta)\right)\,\right]$",
}


def render_equation(latex_str, out_path, fontsize=14, dpi=350):
    plt.rcParams.update({
        "mathtext.fontset": "stix",
        "font.family": "STIXGeneral",
    })
    fig = plt.figure(figsize=(10, 1.4), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_facecolor("white")
    ax.text(
        0.5,
        0.5,
        latex_str,
        fontsize=fontsize,
        color=NAVY,
        ha="center",
        va="center",
        transform=ax.transAxes,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # Trim excess white margins evenly and add small uniform padding.
    img = Image.open(out_path).convert("RGB")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    diff = Image.eval(
        Image.fromarray(
            __import__("numpy").abs(__import__("numpy").asarray(img, dtype=int) - 255).astype("uint8")
        ),
        lambda p: 255 if p > 8 else 0,
    )
    bbox = diff.getbbox()
    if bbox:
        pad_x, pad_y = 24, 16
        x0 = max(0, bbox[0] - pad_x)
        y0 = max(0, bbox[1] - pad_y)
        x1 = min(img.width, bbox[2] + pad_x)
        y1 = min(img.height, bbox[3] + pad_y)
        img = img.crop((x0, y0, x1, y1))
        img.save(out_path, dpi=(dpi, dpi))
    return img.size


def main():
    for name, expr in EQUATIONS.items():
        path = OUT_DIR / f"{name}.png"
        w, h = render_equation(expr, path)
        print(f"Rendered {path}: {w}x{h} px")


if __name__ == "__main__":
    main()
