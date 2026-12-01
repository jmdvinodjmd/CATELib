"""Engineered Model A features from the holistic-modelling paper, Appendix B.

"Causal AI for Personalised Treatments Needs a Holistic Approach"
https://openreview.net/forum?id=KPrzYB2IEj
Specification: supplementary "Holistic approach - simulation.ipynb", features_A.
Synthetic: [X,A,A_i*A_j,X*A_i*A_j]. Semi-synthetic: replace X in interaction
modulation with g(X)=X@beta_g. beta_g is the known DGP parameter, deliberately
provided by the paper's oracle-informed, well-specified feature construction.
It must not be described as a learned feature or used silently for other studies.
"""
from itertools import combinations
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class HolisticFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, n_covariates, heterogeneity_weights=None):
        self.n_covariates = n_covariates
        self.heterogeneity_weights = heterogeneity_weights

    def fit(self, Z, y=None):
        Z = np.asarray(Z)
        if Z.ndim != 2 or not 0 < self.n_covariates < Z.shape[1]:
            raise ValueError('Provide [X,A] and its positive covariate count.')
        self.n_features_in_ = Z.shape[1]
        self.pairs_ = tuple(combinations(range(Z.shape[1]-self.n_covariates), 2))
        return self

    def transform(self, Z):
        check_is_fitted(self, 'pairs_')
        Z = np.asarray(Z, dtype=float)
        if Z.ndim != 2 or Z.shape[1] != self.n_features_in_:
            raise ValueError('Feature dimensions differ from training.')
        X, A = Z[:, :self.n_covariates], Z[:, self.n_covariates:]
        if not self.pairs_:
            return Z
        if self.heterogeneity_weights is None:
            if X.shape[1] != 1:
                raise ValueError('The multi-feature construction requires explicit beta_g.')
            g = X[:, 0]
        else:
            weights = np.asarray(self.heterogeneity_weights)
            if weights.shape != (X.shape[1],):
                raise ValueError('beta_g must have one weight per covariate.')
            g = X @ weights
        pairs = np.column_stack([A[:, i]*A[:, j] for i,j in self.pairs_])
        return np.column_stack((Z, pairs, g[:, None]*pairs))
