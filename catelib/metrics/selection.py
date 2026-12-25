"""CATE model-selection losses for one binary contrast and one outcome.

Supply held-out or cross-fitted nuisances as 1D arrays. Propensity is P(T=1|X).
Causal interpretation requires identification and overlap. Lower is better,
except for r_score. Definitions are implemented independently from:
Mahajan et al. (ICLR 2024), §4 and App. B, https://arxiv.org/html/2211.01939
Doutreligne & Varoquaux (2025), Table 1 and App. A.4,
https://doi.org/10.1093/gigascience/giaf016
Machlanski et al. (2026), §4.2, https://doi.org/10.1007/s10994-026-07140-9
Yu & Sun (ICLR 2025), §3, https://arxiv.org/html/2410.07021

Curth and van der Schaar: https://proceedings.mlr.press/v202/curth23b.html
Reference implementations and benchmark differences are listed in docs/metrics.md.
"""

import numpy as np

from catelib.metrics.effects import average_effect_error, cate_mse, cate_rmse
from catelib.metrics.factual import _aligned


def _binary(treatment):
    if not np.isin(treatment, [0, 1]).all():
        raise ValueError("Treatment must encode exactly two actions as 0 and 1.")


def _propensity(propensity, minimum=None, *, weighting=True):
    if np.any((propensity < 0) | (propensity > 1)):
        raise ValueError("Propensity must be in [0, 1].")
    if minimum is not None:
        if not 0 < minimum < .5:
            raise ValueError("The propensity threshold must lie in (0, .5).")
        propensity = np.clip(propensity, minimum, 1 - minimum)
    if weighting and np.any((propensity == 0) | (propensity == 1)):
        raise ValueError("Inverse weighting needs overlap. Supply positive propensities or explicit clipping.")
    return propensity


def proxy_loss(estimated, proxy, *, loss="mse"):
    """S/T/DR/R plug-in, matching, or pseudo-outcome loss with a supplied proxy."""
    functions = {"mse": cate_mse, "rmse": cate_rmse, "ate": average_effect_error}
    if loss not in functions:
        raise ValueError("Choose mse, rmse or ate.")
    return functions[loss](estimated, proxy)


def plugin_effect(mu0, mu1):
    """Mean outcome contrast from an S-learner or separate arm models."""
    mu0, mu1 = _aligned(mu0, mu1)
    return mu1 - mu0


def x_pseudo_outcome(y, treatment, mu0, mu1, *, propensity=None):
    """X-score proxy. Default follows released code's observed-arm imputation.

    With propensity supplied, use the weighted mixture printed in Appendix B.
    """
    y, treatment, mu0, mu1 = _aligned(y, treatment, mu0, mu1, vector=True)
    _binary(treatment)
    if propensity is None:
        return np.where(treatment == 1, y - mu0, mu1 - y)
    _, e = _aligned(y, propensity, vector=True)
    _propensity(e, weighting=False)
    return e * (mu1 - y) + (1 - e) * (y - mu0)


def matching_pseudo_outcome(X, y, treatment, *, n_neighbors=1):
    """Opposite-arm Euclidean matching, inverse-distance weights for k > 1."""
    from sklearn.neighbors import KNeighborsRegressor

    y, treatment = _aligned(y, treatment, vector=True)
    _binary(treatment)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError("X must be a finite matrix aligned with y.")
    if not isinstance(n_neighbors, (int, np.integer)) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a positive integer.")
    proxy = np.empty_like(y)
    for arm in (0, 1):
        own = treatment == arm
        if min(own.sum(), (~own).sum()) < n_neighbors:
            raise ValueError("Both arms need at least n_neighbors observations.")
        model = KNeighborsRegressor(n_neighbors=n_neighbors, weights="distance")
        counterfactual = model.fit(X[~own], y[~own]).predict(X[own])
        proxy[own] = (2 * arm - 1) * (y[own] - counterfactual)
    return proxy


def weighted_pseudo_outcome(y, treatment, propensity, *, mu0=None, mu1=None,
                            clip=None):
    """IPW (no means) or DR (both means), with optional symmetric clipping."""
    y, t, e = _aligned(y, treatment, propensity, vector=True)
    _binary(t)
    e = _propensity(e, clip)
    p = np.where(t == 1, e, 1 - e)
    if mu0 is None and mu1 is None:
        return (2*t - 1) * y / p
    if mu0 is None or mu1 is None:
        raise ValueError("Supply both outcome nuisance predictions together.")
    _, mu0, mu1 = _aligned(y, mu0, mu1, vector=True)
    baseline = mu1 - mu0
    return baseline + (2*t - 1) * (y - np.where(t == 1, mu1, mu0)) / p


def adaptive_pseudo_outcome(y, treatment, propensity, mu0, mu1, *,
                            method="dr", adjustment="switch", threshold=.1):
    """Mahajan's IPW/DR Switch and CAB using the observed-arm propensity."""
    y, t, e, mu0, mu1 = _aligned(y, treatment, propensity, mu0, mu1, vector=True)
    _binary(t)
    _propensity(e, weighting=False)
    if method not in ("ipw", "dr") or adjustment not in ("switch", "cab") or not 0 < threshold < .5:
        raise ValueError("Choose ipw/dr, switch/cab and a threshold in (0, .5).")
    p = np.where(t == 1, e, 1 - e)
    plug_in = mu1 - mu0
    if method == "dr":
        y = y - np.where(t == 1, mu1, mu0)
    if adjustment == "switch":
        weight = np.divide(1., p, out=np.zeros_like(p), where=p >= threshold)
        return plug_in * ((p < threshold) | (method == "dr")) + (2*t - 1)*y*weight
    blend = np.minimum(p/threshold, 1)
    baseline = plug_in if method == "dr" else (1 - blend)*plug_in
    return baseline + (2*t - 1)*y/np.maximum(p, threshold)


def targeted_effect(mu0, mu1, propensity, fluctuation, *, treatment=None):
    """Mahajan §4.2 targeted contrast using supplied fluctuation epsilon(X).

    Passing observed treatment selects the released code's observed-arm
    correction. Otherwise use the difference between both targeted means.
    """
    mu0, mu1, e, epsilon = _aligned(mu0, mu1, propensity, fluctuation, vector=True)
    _propensity(e)
    if treatment is None:
        return mu1 - mu0 + epsilon / (e*(1-e))
    _, t = _aligned(mu0, treatment, vector=True)
    _binary(t)
    return mu1 - mu0 + epsilon*(t - e)/(e*(1-e))


def influence_loss(estimated, y, treatment, propensity, mu0, mu1, *, trim=None):
    """Mahajan App. B influence-corrected loss. The Clip variant trims rows."""
    tau, y, t, e, mu0, mu1 = _aligned(estimated, y, treatment, propensity, mu0, mu1, vector=True)
    _binary(t)
    _propensity(e, weighting=False)
    if trim is not None:
        if not 0 < trim < .5:
            raise ValueError("trim must lie in (0, .5).")
        keep = (e >= trim) & (e <= 1 - trim)
        tau, y, t, e, mu0, mu1 = (a[keep] for a in (tau, y, t, e, mu0, mu1))
        if not len(e):
            raise ValueError("Trimming removed every observation.")
    _propensity(e)
    plugin = mu1 - mu0
    a = t - e
    b = 2*t*a/(e*(1-e))
    return float(np.mean((1-b)*plugin**2 + b*y*(plugin-tau) - a*(plugin-tau)**2 + tau**2))


def residual_loss(estimated, y, treatment, marginal_mean, propensity, *,
                  kind="r", clip=None):
    """R-risk, U-risk, or IPW R-risk (Doutreligne & Varoquaux, App. A.4)."""
    tau, y, t, m, e = _aligned(estimated, y, treatment, marginal_mean, propensity, vector=True)
    _binary(t)
    _propensity(e, weighting=kind == "u")
    residual = y - m - (t - e)*tau
    if kind == "r":
        return float(np.mean(residual**2))
    if kind == "u":
        return float(np.mean((residual/(t-e))**2))
    if kind == "ipw_r":
        p = _propensity(e, clip)
        return float(np.mean(residual**2 / np.where(t == 1, p, 1-p)))
    raise ValueError("Choose r, u or ipw_r.")


def r_score(estimated, y, treatment, marginal_mean, propensity, *, baseline=None):
    """One minus R-loss relative to a constant-effect or supplied baseline."""
    tau, y, t, m, e = _aligned(estimated, y, treatment, marginal_mean, propensity, vector=True)
    if baseline is None:
        t_res = t - e
        if not np.any(t_res):
            raise ValueError("Constant baseline needs treatment residual variation.")
        baseline = np.full_like(tau, np.dot(t_res, y-m)/np.dot(t_res, t_res))
    risk = residual_loss(baseline, y, t, m, e)
    if risk <= 0:
        raise ValueError("R-score requires a positive baseline loss.")
    return 1 - residual_loss(tau, y, t, m, e)/risk


def ipw_factual_loss(y, predicted, treatment, propensity, *, clip=None):
    """Inverse-propensity-weighted factual MSE, divided by sample size."""
    y, prediction, t, e = _aligned(y, predicted, treatment, propensity, vector=True)
    _binary(t)
    e = _propensity(e, clip)
    return float(np.mean((y-prediction)**2 / np.where(t == 1, e, 1-e)))


def q_score(estimated, pseudo_outcome, *, sample_weight=None, correction=None):
    """Yu & Sun Eq. 3. Supply IPW, DR or centred IPW pseudo-outcomes.

    For location adjustment centre y by a constant before IPW; for R-style
    adjustment centre by the held-out marginal outcome mean. The paper's exact
    R-loss equivalence assumes a balanced randomized trial. The optional
    correction supplies a control variate directly on the Q scale.
    """
    tau, proxy = _aligned(estimated, pseudo_outcome, vector=True)
    terms = tau**2 - 2*tau*proxy
    if correction is not None:
        terms, correction = _aligned(terms, correction, vector=True)
        terms = terms + correction
    if sample_weight is not None:
        _, sample_weight = _aligned(terms, sample_weight, vector=True)
        if np.any(sample_weight < 0) or not sample_weight.sum() > 0:
            raise ValueError("Weights must be nonnegative with positive sum.")
    return float(np.average(terms, weights=sample_weight))


def q_approximate_mse(score, plugin):
    """Yu & Sun Remark 3.6, using the same rows as the unweighted Q-score."""
    _, plugin = _aligned(plugin, plugin, vector=True)
    return float(score + np.mean(plugin**2))


def calibration_error(estimated, pseudo_outcome, *, n_groups=4, reference_scores=None):
    """Mahajan §4.3 weighted mean absolute error between group effects.

    Supply training scores for the released implementation's bin boundaries.
    Its reported calibration score is one minus this error.
    """
    tau, proxy = _aligned(estimated, pseudo_outcome, vector=True)
    if not isinstance(n_groups, (int, np.integer)) or n_groups < 1:
        raise ValueError("n_groups must be a positive integer.")
    reference = tau if reference_scores is None else np.asarray(reference_scores, dtype=float)
    _aligned(reference, reference, vector=True)
    cuts = np.quantile(reference, np.arange(1, n_groups)/n_groups)
    groups = np.searchsorted(cuts, tau, side="right")
    discrepancies = np.bincount(groups, weights=tau-proxy)
    return float(np.abs(discrepancies).sum()/len(tau))
