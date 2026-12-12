"""Choose the plots for the learner and metric comparison."""

TEST_PANELS = {
    "effects_and_decisions": ("Root-PEHE", "Policy regret"),
    "outcomes_and_average_effects": ("Factual MSE", "ATE error"),
}
VALIDATION_METRICS = ("R-loss", "DR T", "Qini DR T")
METRIC_LABELS = {"DR T": "DR loss (T-learner nuisances)", "Qini DR T": "Qini (DR T)"}


def comparison_panels(scores):
    """Yield scenario-specific panels with all learners in the same order."""
    for scenario, rows in scores.groupby("scenario", sort=False):
        test = rows.loc[rows["split"].eq("test")]
        if test.empty:
            continue
        order = test.loc[test["metric"].eq("Root-PEHE")].groupby("method")["score"].mean()
        learners = order.sort_values(ascending=False).index.union(
            test["method"].unique(), sort=False)
        panels = [("test", name, metrics) for name, metrics in TEST_PANELS.items()]
        if scenario == "single-binary":
            panels.append(("validation", "selection_metrics", VALIDATION_METRICS))
        for split, name, metrics in panels:
            subset = rows.loc[rows["split"].eq(split) & rows["metric"].isin(metrics)]
            table = subset.pivot_table(index="method", columns="metric", values="score")
            available = [metric for metric in metrics if metric in table]
            if not available:
                continue
            directions = subset.drop_duplicates("metric").set_index("metric")["direction"]
            yield scenario, split, name, table.reindex(learners)[available], directions


def plot_comparison_panels(scores, output):
    """Export the selected raw-score comparisons to PNG and PDF."""
    import matplotlib.pyplot as plt

    for scenario, split, name, table, directions in comparison_panels(scores):
        fig, axes = plt.subplots(1, len(table.columns), sharey=True, squeeze=False,
                                 figsize=(4.1 * len(table.columns), max(3.2, .28 * len(table))))
        fig.subplots_adjust(left=1.45 / fig.get_figwidth(), right=.97,
                            bottom=.7 / fig.get_figheight(), top=1 - .45 / fig.get_figheight(),
                            wspace=.2)
        for ax, metric, color in zip(axes[0], table.columns, ("tab:blue", "tab:orange", "tab:green")):
            values = table[metric]
            ax.barh(table.index, values.fillna(0), color=color)
            zero = values.eq(0)
            ax.plot([0] * zero.sum(), values.index[zero], "o", ms=3, color=color, clip_on=False)
            for learner in values.index[values.isna()]:
                label = ax.text(.015, learner, "N/A", transform=ax.get_yaxis_transform(),
                                va="center", color="0.45", fontsize=8)
                label.set_in_layout(False)
            direction = "lower" if directions[metric] == "min" else "higher"
            if zero.all():
                ax.set_xticks([0])
            ax.set_xlabel(f"{METRIC_LABELS.get(metric, metric)}\n({direction} is better)")
        fig.suptitle(f"{scenario} · {split} scores by learner")
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{scenario}_{name}.{extension}", dpi=150)
        plt.close(fig)


def binary_diagnostic_figures(areas, calibration, curves, *, example_learner="h"):
    """Yield one AUTOC comparison and one worked calibration/TOC figure per seed."""
    import matplotlib.pyplot as plt
    import numpy as np

    for seed, rows in areas.groupby("seed", sort=True):
        rows = rows.sort_values("autoc")
        fig, ax = plt.subplots(figsize=(8, max(3, .28 * len(rows))), layout="constrained")
        ax.errorbar(rows["autoc"], rows["method"],
                    xerr=np.maximum(0, [rows["autoc"] - rows["ci_low"],
                                       rows["ci_high"] - rows["autoc"]]),
                    fmt="o", capsize=3)
        ax.axvline(0, color=".5", linestyle="--")
        ax.set(xlabel="AUTOC with pointwise 95% CI", title=f"Held-out binary rankings · seed {seed}")
        yield f"autoc_seed_{seed}", fig

        method = example_learner if example_learner in set(rows["method"]) else min(rows["method"])
        groups = calibration.loc[calibration["seed"].eq(seed) & calibration["method"].eq(method)]
        curve = curves.loc[curves["seed"].eq(seed) & curves["method"].eq(method)]
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
        left.scatter(groups["predicted_effect"], groups["estimated_effect"])
        valid = groups.dropna(subset=["ci_low", "ci_high"])
        left.errorbar(valid["predicted_effect"], valid["estimated_effect"],
                      yerr=np.maximum(0, [valid["estimated_effect"] - valid["ci_low"],
                                         valid["ci_high"] - valid["estimated_effect"]]),
                      fmt="none", capsize=3)
        limits = (min(left.get_xlim()[0], left.get_ylim()[0]),
                  max(left.get_xlim()[1], left.get_ylim()[1]))
        left.plot(limits, limits, "--", color=".5")
        left.set(xlim=limits, ylim=limits, xlabel="Mean predicted effect",
                 ylabel="Mean DR effect", title="Calibration")
        right.plot(curve["fraction"], curve["toc"])
        right.axhline(0, color=".5", linestyle="--")
        right.set(xlabel="Fraction prioritised", ylabel="Effect above population mean", title="TOC")
        fig.suptitle(f"Held-out binary contrast · {method} · seed {seed}")
        yield f"calibration_and_toc_seed_{seed}", fig
