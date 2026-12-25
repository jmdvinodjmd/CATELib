"""Plots consume saved tables; they never train estimators."""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json
from catelib.results import completed_model


def load_results(folder):
    """Load only checksum-verified completed evaluations, excluding reference contrasts."""
    rows = []
    for path in sorted(Path(folder).rglob('evaluation_complete.json')):
        status = completed_model(path.parent, 'evaluation')
        if status is None or status.get('status') != 'ok':
            continue
        payload = json.loads((path.parent/'evaluation_metrics.json').read_text())
        for metric, records in payload['metrics'].items():
            for row in records if isinstance(records,list) else [records]:
                if not row.get('is_reference',False):
                    rows.append(dict(method=payload['method'], seed=payload['seed'],
                                     scenario=payload['scenario'], metric=metric, **row))
    return pd.DataFrame(rows)


def plot_comparison(table, *, metric='cate_mse', ax=None):
    """Mean over saved rows; no inferential confidence claims across fixed-data seeds."""
    if table.empty or metric not in table:
        raise ValueError(f'No saved {metric} results available.')
    ax = ax or plt.subplots()[1]
    table.groupby('method')[metric].mean().sort_values().plot.bar(ax=ax)
    ax.set_ylabel(metric)
    ax.set_title('Mean saved error (evaluation seeds share patients)')
    ax.figure.tight_layout()
    return ax


def report_results(folder, *, scenario, expected_methods, expected_seeds, show=False):
    """Export saved-result tables and figures for one scenario; never fit models.

    CLI and notebooks call this same reporting function. Comparisons use verified
    artifacts, reject duplicate configurations, and display missing coverage.
    Output is reports/<scenario>/ under the result directory. show=True displays
    tables/figures in a notebook as well as saving them. Returned tables support
    further analysis-specific plots without fitting again.
    """
    OUTPUT = Path(folder) / 'reports' / scenario
    if show:
        from IPython.display import display
    else:
        def display(value):
            pass
    import pandas as pd
    import matplotlib.pyplot as plt
    from catelib.results import completed_model

    metric_rows, timing_rows, search_rows = [], [], []
    seen, searched = set(), set()
    for path in sorted(Path(folder).rglob('evaluation_complete.json')):
        if completed_model(path.parent, 'evaluation') is None:
            continue
        payload = json.loads((path.parent/'evaluation_metrics.json').read_text())
        name, seed = payload['method'], payload['seed']
        if name not in expected_methods or seed not in expected_seeds or payload['scenario'] != scenario:
            continue
        key = (name, seed)
        if key in seen:
            raise ValueError(f'Multiple saved configurations for {key}. Choose a separate OUTPUT directory before comparing.')
        seen.add(key)
        timing_rows.append(dict(method=name, seed=seed, fit_seconds=payload['fit_seconds']))
        for metric, records in payload['metrics'].items():
            for row in records if isinstance(records, list) else [records]:
                if not row.get('is_reference', False):
                    metric_rows.append(dict(method=name, seed=seed, metric=metric, **row))
        search_folder = path.parent.parent / 'tuning'
        if search_folder not in searched:
            searched.add(search_folder)
            for marker in search_folder.glob('*/search-*_complete.json'):
                record = completed_model(marker.parent, marker.name.removesuffix('_complete.json'))
                if record is None:
                    continue
                trials = record['records']
                successful = [trial for trial in trials if trial['status']=='ok']
                search_rows.append(dict(method=name, candidates=len(trials),
                    failed_candidates=len(trials)-len(successful),
                    tuning_seconds=sum(trial['fit_seconds'] for trial in trials),
                    best_validation_loss=min(trial['score'] for trial in successful)))

    completion = pd.DataFrame([dict(method=name, seed=seed, completed=(name,seed) in seen)
                              for name in expected_methods for seed in expected_seeds])
    display(completion.pivot(index='method',columns='seed',values='completed'))
    print(f'{len(seen)}/{len(completion)} expected evaluations completed')
    results = pd.DataFrame(metric_rows)
    timings = pd.DataFrame(timing_rows)
    searches = pd.DataFrame(search_rows, columns=['method','candidates','failed_candidates','tuning_seconds','best_validation_loss'])
    if results.empty:
        print('No completed results yet. Run study.sh or enable RUN_EXPERIMENTS above.')
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        completion.to_csv(OUTPUT/'completion.csv', index=False)
        results.to_csv(OUTPUT/'metrics.csv', index=False)
        searches.to_csv(OUTPUT/'tuning_summary.csv', index=False)
        display(searches)

    if not results.empty:
        effects = results[results.metric=='effects'].copy()
        effects['mean_mse'] = pd.to_numeric(effects['mean_mse'])
        effects['contrast'] = effects['intervention'].map(json.dumps)
        effects['supported'] = effects['cate_mse'].notna() & effects['status'].eq('ok')
        coverage = effects.groupby(['method','seed','outcome']).agg(
            requested=('supported','size'), supported=('supported','sum'))
        coverage['coverage'] = coverage['supported']/coverage['requested']
        coverage.to_csv(OUTPUT/'coverage.csv')
        display(coverage)
        available = effects[effects.supported].groupby(['method','seed','outcome'])[['cate_mse','mean_mse']].mean()
        available.to_csv(OUTPUT/'available_contrast_errors.csv')
        common_parts = []
        for (seed, outcome), group in effects.groupby(['seed','outcome']):
            if set(group.method) != set(expected_methods):
                continue
            valid = group[group.supported]
            counts = valid.groupby('contrast')['method'].nunique()
            common = counts[counts==len(expected_methods)].index
            common_parts.append(valid[valid.contrast.isin(common)])
        common_effects = pd.concat(common_parts, ignore_index=True) if common_parts else pd.DataFrame()
        if common_effects.empty:
            print('No complete common-contrast comparison yet; inspect completion/coverage above.')
        else:
            per_seed = common_effects.groupby(['method','seed','outcome'])[['cate_mse','mean_mse']].mean().reset_index()
            per_seed.to_csv(OUTPUT/'common_contrast_errors.csv', index=False)
            display(per_seed.groupby(['method','outcome'])[['cate_mse','mean_mse']].agg(['mean','std']))
            for outcome, rows in per_seed.groupby('outcome'):
                for metric in ('cate_mse','mean_mse'):
                    if not rows[metric].notna().any():
                        continue
                    ax = plot_comparison(rows, metric=metric)
                    ax.set_title(f'Outcome {int(outcome)}: common-contrast {metric}')
                    ax.figure.savefig(OUTPUT/f'outcome-{int(outcome)}-{metric}.png', dpi=150)
                    if not show: plt.close(ax.figure)

    if not results.empty:
        for metric_name in ('interactions','policy'):
            rows = results[results.metric==metric_name].copy()
            display(rows.dropna(axis=1, how='all'))
            rows.to_csv(OUTPUT/f'{metric_name}.csv', index=False)
            targets = ['interaction_mse'] if metric_name=='interactions' else ['policy_regret','policy_value']
            for metric in targets:
                if metric not in rows:
                    continue
                valid = rows[rows[metric].notna()]
                if valid.empty:
                    continue
                groups = valid.groupby('outcome') if metric_name=='interactions' else [('utility',valid)]
                for outcome, group in groups:
                    ax = plot_comparison(group, metric=metric)
                    ax.set_title(f'{metric}: {outcome} (see coverage/status above)')
                    ax.figure.savefig(OUTPUT/f'{metric}-{outcome}.png', dpi=150)
                    if not show: plt.close(ax.figure)

    if not timings.empty:
        fit_summary = timings.groupby('method').fit_seconds.agg(['mean','std']).rename(columns={'mean':'mean_fit_seconds','std':'fit_seconds_sd'})
        cost = fit_summary.join(searches.set_index('method')[['tuning_seconds','candidates','failed_candidates']])
        cost.to_csv(OUTPUT/'runtime.csv')
        display(cost)
        for column in ('mean_fit_seconds','tuning_seconds'):
            if cost[column].notna().sum() == 0:
                continue
            ax = cost[column].sort_values().plot.bar(figsize=(10,4), ylabel='seconds', title=column)
            ax.figure.tight_layout()
            ax.figure.savefig(OUTPUT/f'{column}.png', dpi=150)
            if show: plt.show()
            else: plt.close(ax.figure)

    return dict(results=results, completion=completion, timings=timings,
                searches=searches, output=OUTPUT)


def plot_comparison_curves(table, *, x, metrics, output, xlabel=None, ylabel=None, labels=None, title=None):
    """Plot replicate means with sample SD ribbons (not confidence intervals)."""
    import matplotlib.pyplot as plt
    from pathlib import Path
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for metric in metrics:
        grouped = table.groupby(x)[metric].agg(['mean', 'std']).sort_index()
        ax.plot(grouped.index, grouped['mean'], marker='o', label=(labels or {}).get(metric, metric), color='tab:blue' if metric.endswith('b1') else 'tab:orange')
        # With one repetition SD is undefined, so omit the ribbon.
        valid = grouped['std'].notna()
        if valid.any():
            g = grouped[valid]
            ax.fill_between(g.index, g['mean']-g['std'], g['mean']+g['std'], alpha=.15, color='tab:blue' if metric.endswith('b1') else 'tab:orange')
    ax.set(xlabel=xlabel or x, ylabel=ylabel or 'Policy comparison', title=title or '')
    ax.legend()
    fig.tight_layout()
    for suffix in ('.png', '.pdf'):
        fig.savefig(Path(output).with_suffix(suffix), dpi=180)
    plt.close(fig)


def report_holistic_results(folders, output):
    """Plots/tables for 'Causal AI for Personalised Treatments Needs a Holistic Approach'.

    https://openreview.net/forum?id=KPrzYB2IEj, Appendix B. Uses only explicitly
    selected, checksum-verified caches, preventing mixing different study runs.
    Missing/incomplete results raise instead of silently producing final plots.
    """
    import json
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from catelib.results import completed_model
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, support = [], []
    for folder in dict.fromkeys(map(str, folders)):
        folder = Path(folder)
        if completed_model(folder, 'policy') is None:
            raise ValueError(f'Missing or corrupt policy result: {folder}')
        row = json.loads((folder/'policy_summary.json').read_text())
        records.append(row)
        if row['experiment'] == 'support':
            with np.load(folder/'policy_arrays.npz') as arrays:
                for group in np.unique(arrays['support_group']):
                    mask = arrays['support_group'] == group
                    support.append(dict(row, support_group=int(group), count=int(mask.sum()),
                        **{key: float(arrays[key][mask].mean()) for key in
                           ('gap_b1','gap_b2','mismatch_b1','mismatch_b2')}))
    def legend_labels(dataset):
        b2 = 'Holistic vs B2 (fixed t2=0)' if dataset == 'synthetic' else 'Holistic vs B2 (fixed to observed)'
        return {key: ('Holistic vs B1 (background)' if key.endswith('b1') else b2)
                for key in ('gap_b1','gap_b2','mismatch_b1','mismatch_b2')}

    table = pd.DataFrame(records)
    if table.empty:
        raise ValueError('No completed results selected.')
    table.to_csv(output/'replications.csv', index=False)
    keys = ['dataset', 'model', 'experiment', 's', 'gamma']
    metrics = ['gap_b1','gap_b2','mismatch_b1','mismatch_b2']
    table.groupby(keys)[metrics].agg(['mean','std','count']).to_csv(output/'summary.csv')
    for (dataset, model, experiment), subset in table.groupby(keys[:3]):
        if experiment == 'support':
            continue
        x = 'gamma' if experiment == 'overlap' else 's'
        selected = metrics[:2] if experiment == 'interaction' else metrics[2:]
        plot_comparison_curves(subset, x=x, metrics=selected,
                               output=output/f'{dataset}_{model}_{experiment}',
                               labels=legend_labels(dataset),
                               xlabel='Overlap severity (gamma)' if x == 'gamma' else 'Interaction strength scale (s)',
                               ylabel='OIB (value gap)' if experiment == 'interaction' else 'Decision mismatch rate',
                               title=f'{dataset.upper() if dataset != "synthetic" else "Synthetic"}: model {model}')
    if support:
        support = pd.DataFrame(support)
        support.to_csv(output/'support_replications.csv', index=False)
        support.groupby(['dataset','model','support_group'])[metrics].agg(['mean','std','count']).to_csv(output/'support_summary.csv')
        for (dataset, model), subset in support.groupby(['dataset','model']):
            for label, selected in [('value',metrics[:2]), ('mismatch',metrics[2:])]:
                plot_comparison_curves(subset, x='support_group', metrics=selected,
                                       output=output/f'{dataset}_{model}_support_{label}',
                                       labels=legend_labels(dataset), xlabel='Joint-action support (low to high)',
                                       ylabel='OIB (value gap)' if label == 'value' else 'Decision mismatch rate',
                                       title=f'{dataset.upper()}: model {model}')
    # Paper-style dataset-by-model panel, also useful for a synthetic-only run.
    interaction = table[table['experiment'] == 'interaction']
    if not interaction.empty:
        import matplotlib.pyplot as plt
        datasets = [d for d in ('synthetic','ihdp','acic') if d in set(interaction['dataset'])]
        models = sorted(interaction['model'].unique())
        fig, axes = plt.subplots(len(datasets), len(models), squeeze=False,
                                 figsize=(5*len(models), 3.5*len(datasets)))
        for i, dataset in enumerate(datasets):
            for j, model in enumerate(models):
                ax = axes[i, j]
                subset = interaction[(interaction['dataset'] == dataset) & (interaction['model'] == model)]
                for metric in ('gap_b1','gap_b2'):
                    grouped = subset.groupby('s')[metric].agg(['mean','std'])
                    ax.plot(grouped.index, grouped['mean'], marker='o', label=legend_labels(dataset)[metric], color='tab:blue' if metric.endswith('b1') else 'tab:orange')
                    g = grouped.dropna(subset=['std'])
                    if not g.empty:
                        ax.fill_between(g.index, g['mean']-g['std'], g['mean']+g['std'], alpha=.15, color='tab:blue' if metric.endswith('b1') else 'tab:orange')
                ax.set(title=f'{dataset}: Model {model}', xlabel='Interaction strength scale (s)', ylabel='OIB (value gap)')
                ax.legend()
        fig.tight_layout()
        for suffix in ('.png','.pdf'):
            fig.savefig(output/('value_gap_panels'+suffix), dpi=180)
        plt.close(fig)
    return output


def plot_dag(dag, *, ax=None, pos=None, identification=None):
    """Draw a static DAG with latent nodes dashed. Return the Matplotlib axes."""
    import networkx as nx
    from matplotlib.patches import Patch
    from catelib.identification import read_dag

    if dag is None:
        raise ValueError("Supply a DAG for graph visualisation.")
    graph = read_dag(dag)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    if pos is None:
        pos = nx.spring_layout(graph, seed=7)
    roles = {"Observed": (set(graph), "#dde6ed")}
    if identification is not None:
        r = identification
        roles.update({
            "Personalisation": (r.personalisation, "#87d6c0"),
            "Adjustment": (r.adjustment or (), "#f2c879"),
            "Treatment": (r.treatment, "#89b9ee"),
            "Outcome": (r.outcome, "#ed9ca2"),
        })
        if r.strategy == 'iv':
            roles["Instrument candidate"] = (r.instruments, "#ceb4ed")
        if r.strategy == 'frontdoor':
            roles["Mediator candidate"] = (r.mediators, "#ceb4ed")
    colors = {n: color for nodes, color in roles.values() for n in nodes}
    nx.draw_networkx_edges(graph, pos, ax=ax, node_size=2100, arrowsize=18)
    for n, attrs in graph.nodes(data=True):
        label = n
        if identification and n in (r.adjustment or ()) and n in r.personalisation:
            label += "\n+ personalisation"
        ax.text(*pos[n], label, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.6", facecolor=colors[n],
                          linestyle="--" if attrs["latent"] else "-"))
    legend = [Patch(facecolor=c,label=k) for k,(_,c) in roles.items() if c in colors.values()]
    if any(a['latent'] for _,a in graph.nodes(data=True)):
        legend.append(Patch(facecolor="white",edgecolor="black",linestyle="--",label="Latent"))
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5,0), ncol=3)
    ax.margins(.22)
    ax.axis("off")
    return ax


def plot_identification(result, **kwargs):
    """Annotate the original graph with an identification result."""
    return plot_dag(result.graph, identification=result, **kwargs)


def plot_balance(balance, *, ax=None, threshold=None):
    """Love plot of absolute standardised mean differences by feature and contrast."""
    if balance.empty:
        raise ValueError("Need at least one disjoint comparison with two patients per arm.")
    if ax is None:
        _, ax = plt.subplots()
    for sample, rows in balance.groupby("sample", sort=False):
        labels = [f"{r.feature}   {r.first} vs {r.second}" for r in rows.itertuples()]
        ax.scatter(rows.smd.abs(), labels, label=sample)
    if threshold is not None:
        ax.axvline(threshold, ls="--", color="grey")
    ax.set_xlabel("Absolute standardised mean difference")
    ax.legend()
    return ax


def plot_overlap(probabilities, observed_arm, *, arm=1, ax=None):
    """Predicted probability of one discrete action by factual arm index."""
    import numpy as np
    if ax is None:
        _, ax = plt.subplots()
    p, observed = np.asarray(probabilities), np.asarray(observed_arm)
    for group in np.unique(observed):
        ax.hist(p[observed == group, arm], bins=np.linspace(0, 1, 21),
                histtype="step", label=f"Observed arm {group}", linewidth=2)
    ax.set(xlabel=f"Estimated probability of arm {arm}", ylabel="Patients")
    ax.legend()
    return ax


def plot_robustness(report, *, ax=None):
    """Display mean predicted effects across refits, each dot represents one fit."""
    if not report.draws:
        raise ValueError("Select a refit check for this plot.")
    if ax is None:
        _, ax = plt.subplots()
    for name, draws in report.draws.items():
        ax.scatter(draws.mean(axis=1), [name] * len(draws), alpha=.6)
    ax.axvline(0, color="grey", ls=":", label="Zero")
    ax.axvline(report.effects.mean(), color="black", ls="--", label="Original mean")
    ax.set_xlabel("Mean predicted contrast on evaluation patients")
    ax.legend()
    return ax
