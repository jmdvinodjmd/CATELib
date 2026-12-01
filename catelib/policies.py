"""Policy selection over explicit candidate interventions.

Background sampling follows Appendix B of 'Causal AI for Personalised
Treatments Needs a Holistic Approach', https://openreview.net/forum?id=KPrzYB2IEj.
These utilities are estimator-independent; candidate grids can mix continuous
and binary actions. Maximisation assumes larger predicted outcome is better.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression


def select_joint_policy(model, X, candidates):
    """Select among an explicit grid; ties select the first candidate.

    Single-outcome models only. Continuous interventions need a user-specified
    candidate grid; this is not continuous global optimisation.
    """
    candidates = np.asarray(candidates)
    predictions = [np.asarray(model.predict(X, treatment=a)).reshape(len(X), -1)
                   for a in candidates]
    if not predictions or any(p.shape[1] != 1 for p in predictions):
        raise ValueError('Provide candidates and a single-outcome estimator.')
    scores = np.column_stack([p[:, 0] for p in predictions])
    if not np.isfinite(scores).all():
        raise ValueError('Policy predictions must be finite.')
    return candidates[np.argmax(scores, axis=1)]


def select_focal_policy(model, X, context, *, focal_index=0, values=(0, 1)):
    """Optimise one intervention while keeping each patient's others fixed."""
    context = np.asarray(context)
    actions, scores = [], []
    for value in values:
        A = context.astype(float).copy()
        A[:, focal_index] = value
        actions.append(A)
        prediction = np.asarray(model.predict(X, treatment=A)).reshape(len(X), -1)
        if prediction.shape[1] != 1 or not np.isfinite(prediction).all():
            raise ValueError('Expected finite single-outcome predictions.')
        scores.append(prediction[:, 0])
    choices = np.argmax(np.column_stack(scores), axis=1)
    return np.stack(actions, axis=1)[np.arange(len(X)), choices]


class BackgroundInterventionModel:
    """Independent logistic omitted-action models conditional on X and focal A.

    Independence is an explicit modelling assumption. Constant training actions
    use their observed probability instead of an unidentified logistic fit.
    """
    def __init__(self, max_iter=2000):
        self.max_iter = max_iter

    def fit(self, X, treatment):
        Z = np.column_stack((X, treatment[:, 0]))
        self.models_ = []
        for y in treatment[:, 1:].T:
            if not np.isin(y, [0, 1]).all():
                raise ValueError('Background actions must be binary.')
            self.models_.append(float(y[0]) if len(np.unique(y)) == 1 else
                                LogisticRegression(max_iter=self.max_iter).fit(Z, y))
        return self

    def sample(self, X, focal, rng):
        Z = np.column_stack((X, focal))
        omitted = [rng.binomial(1, np.full(len(X), m) if isinstance(m, float)
                               else m.predict_proba(Z)[:, 1]) for m in self.models_]
        return np.column_stack([focal]+omitted)

    def expected_value(self, response, X, focal, *, rng, n_samples=50):
        if n_samples < 1:
            raise ValueError('n_samples must be positive.')
        return sum(response.predict(X, self.sample(X, focal, rng))
                   for _ in range(n_samples))/n_samples
