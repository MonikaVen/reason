"""Draw the desk plots with matplotlib. Reads one JSON object on stdin and writes a PNG to stdout."""

import json
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    payload = json.load(sys.stdin)
    summary = payload.get("summary") or []
    ticks = payload.get("ticks") or []
    points = payload.get("points") or []
    caption = str(payload.get("caption") or "No graded episodes yet.")
    colors = ["#c45c26", "#1e3f5a", "#2f6b45", "#6b3fa0", "#8a5a32", "#1f6f8a", "#8f3a2a"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    fig.suptitle("REASON-CTRL", fontsize=14, color="#1e3f5a")

    accuracy = axes[0][0]
    if summary:
        labels = [f"{row.get('techniqueLabel', '')}\n{row.get('dataset', '')}" for row in summary]
        values = [100 * _unit(row.get("accuracy")) for row in summary]
        accuracy.bar(range(len(values)), values, color="#c45c26")
        accuracy.set_xticks(range(len(labels)), labels, fontsize=8)
    accuracy.set_ylim(0, 100)
    accuracy.set_ylabel("Accuracy (%)")
    accuracy.set_title("Accuracy")

    tokens = axes[0][1]
    if ticks:
        labels = [str(tick.get("techniqueLabel") or tick.get("technique") or "") for tick in ticks]
        values = [max(0, _number(tick.get("tokens"))) for tick in ticks]
        tokens.bar(range(len(values)), values, color="#1e3f5a")
        tokens.set_xticks(range(len(labels)), labels, fontsize=8)
    tokens.set_ylabel("Tokens")
    tokens.set_title("Tokens")

    outcomes = axes[1][0]
    outcomes.axis("off")
    outcomes.set_title("Outcomes")
    lines = []
    for row in summary:
        statuses = row.get("statuses") or {}
        detail = ", ".join(f"{count} {str(name).replace('_', ' ')}" for name, count in statuses.items()) or "none"
        lines.append(f"{row.get('techniqueLabel', '')} · {row.get('dataset', '')}: {detail}")
    outcomes.text(0, 1, "\n".join(lines) or "Waiting for the first calculation", va="top", fontsize=9, color="#1e3f5a")

    scatter = axes[1][1]
    techniques = []
    models = []
    for point in points:
        technique = str(point.get("technique") or "")
        model = str(point.get("model") or "")
        if technique not in techniques:
            techniques.append(technique)
        if model not in models:
            models.append(model)
    for point in points:
        technique = str(point.get("technique") or "")
        model = str(point.get("model") or "")
        x = techniques.index(technique) if technique in techniques else 0
        model_index = models.index(model) if model in models else 0
        jitter = (model_index - (len(models) - 1) / 2) * 0.12
        scatter.scatter(x + jitter, 100 * _unit(point.get("accuracy")), s=60, color=colors[model_index % len(colors)], label=model, zorder=3)
    if techniques:
        scatter.set_xticks(range(len(techniques)), techniques, fontsize=8)
    scatter.set_ylim(-4, 108)
    scatter.set_ylabel("Accuracy (%)")
    scatter.set_xlabel("Technique")
    scatter.set_title("Accuracy by model")
    handles, labels = scatter.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        scatter.legend(unique.values(), unique.keys(), fontsize=8, frameon=False)

    wrapped = "\n".join(textwrap.wrap(caption, width=120)[:6])
    fig.text(0.5, 0.01, wrapped, ha="center", va="bottom", fontsize=8, color="#5c4030")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(sys.stdout.buffer, format="png", dpi=140)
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
