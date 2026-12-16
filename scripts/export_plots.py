"""Draw one matplotlib figure. Reads JSON on stdin and writes a PNG to stdout."""

import json
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#c45c26", "#1e3f5a", "#2f6b45", "#6b3fa0", "#8a5a32", "#1f6f8a", "#8f3a2a"]


def main() -> None:
    payload = json.load(sys.stdin)
    points = list(payload.get("points") or [])
    if not points:
        points = [
            {
                "model": "This run",
                "technique": row.get("techniqueLabel") or row.get("technique") or "",
                "accuracy": row.get("accuracy"),
            }
            for row in payload.get("summary") or []
            if row.get("techniqueLabel") or row.get("technique")
        ]
    caption = str(payload.get("caption") or "No graded episodes yet.")
    techniques: list[str] = []
    models: list[str] = []
    scores: dict[tuple[str, str], float] = {}
    for point in points:
        technique = str(point.get("technique") or "")
        model = str(point.get("model") or "")
        if not technique or not model:
            continue
        if technique not in techniques:
            techniques.append(technique)
        if model not in models:
            models.append(model)
        scores[(model, technique)] = _unit(point.get("accuracy"))

    height = max(3.8, 1.5 + 0.42 * max(1, len(techniques)))
    fig, ax = plt.subplots(figsize=(8.6, height))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    positions = np.arange(max(1, len(techniques)))
    count = max(1, len(models))
    bar = min(0.72, 0.8 / count)
    for index, model in enumerate(models):
        offset = (index - (count - 1) / 2) * bar
        values = [100 * scores[(model, technique)] if (model, technique) in scores else np.nan for technique in techniques]
        ax.barh(positions + offset, values, height=bar * 0.9, color=COLORS[index % len(COLORS)], label=model, zorder=3)
    ax.set_yticks(positions, techniques or ["—"])
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Accuracy by technique", loc="left", color="#1e3f5a", pad=10)
    ax.xaxis.grid(True, color="#eee6d8", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#1e3f5a")
    ax.invert_yaxis()
    if models:
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    wrapped = "\n".join(textwrap.wrap(caption, width=88)[:4])
    fig.text(0.0, -0.02, wrapped, ha="left", va="top", fontsize=8, color="#5c4030", transform=fig.transFigure)
    fig.tight_layout()
    fig.savefig(sys.stdout.buffer, format="png", dpi=160, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


def _number(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    if number != number or number in (float("inf"), float("-inf")):
        return 0
    return number


def _unit(value: object) -> float:
    return min(1, max(0, _number(value)))


if __name__ == "__main__":
    main()
