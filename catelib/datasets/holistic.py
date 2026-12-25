"""DGPs from 'Causal AI for Personalised Treatments Needs a Holistic Approach'.

Paper: https://openreview.net/forum?id=KPrzYB2IEj, Appendix B and
'Holistic approach - simulation.ipynb'. Independent implementation of its
synthetic and semi-synthetic specifications. Real covariates/actions require
local CSVs; outcomes are simulated, not clinical causal effects. Paper
preprocessing scales the full covariate population before splitting.

IHDP study archive: https://www.icpsr.umich.edu/web/HMCA/studies/9795
ACIC 2016 competition: https://doi.org/10.1214/18-STS667
The study-specific input formats and source repositories are in docs/credits.md.
"""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from catelib.data import Dataset


class HolisticResponse:
    """Known response surface, used for simulation and evaluation only."""
    def __init__(self, s=1., gamma=2., beta_x=None, beta_g=None, k=2):
        self.s, self.gamma = s, gamma
        self.beta_x, self.beta_g, self.k = beta_x, beta_g, k

    def predict(self, X, treatment):
        A = np.broadcast_to(treatment, (len(X), self.k))
        if self.beta_x is None:
            return -.2*A[:, 0] + self.s*(2.5+.5*X[:, 0])*A[:, 0]*A[:, 1]
        alpha = np.full(self.k, .1)
        alpha[0] = -.25
        value = X@self.beta_x + A@alpha
        g = X@self.beta_g
        for i, j in combinations(range(self.k), 2):
            c0, c1 = (1.2-.1*min(j-1, 4), .35) if i == 0 else (.25, .08)
            value += self.s*(c0+c1*g)*A[:, i]*A[:, j]
        return value

    def background_value(self, X, focal):
        if self.beta_x is not None:
            raise ValueError('Semi-synthetic background requires fitted assignment models.')
        p = expit(self.gamma*(-2+.6*X[:, 0]+.2*focal))
        return -.2*focal+self.s*(2.5+.5*X[:, 0])*focal*p


def holistic_synthetic(*, n=25000, data_seed=0, s=1., gamma=2., noise_sd=.5):
    rng = np.random.default_rng(data_seed)
    X = rng.normal(size=(n, 1))
    a = rng.binomial(1, expit(gamma*.6*X[:, 0]), size=n)
    b = rng.binomial(1, expit(gamma*(-2+.6*X[:, 0]+.2*a)), size=n)
    A = np.column_stack((a, b))
    truth = HolisticResponse(s, gamma)
    Y = truth.predict(X, A)+rng.normal(0, noise_sd, n)
    data = Dataset(X, Y[:, None], A, ('binary',)*2, ('continuous',), truth)
    data.background_rng_state = rng.bit_generator.state
    return data


def holistic_covariates(dataset, *, path, assignment_path=None):
    """Read the exact named IHDP/ACIC tables used by the supplement.

    IHDP needs treat/prenatal/cig/booze/drugs plus numeric covariates. ACIC
    needs x.csv (including x_15,x_16,x_22) and zymu_1.csv (column z).
    No substitution of differently formatted benchmark variants is performed.
    The supplement labels x_15/x_16/x_22 as lifestyle actions; these are its
    modelling choices, not verified clinical interpretations of ACIC columns.
    """
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    if dataset == 'ihdp':
        cols = ['treat', 'prenatal', 'cig', 'booze', 'drugs']
        A = frame[cols].to_numpy(dtype=int)
        if not np.isin(A, [0, 1]).all():
            raise ValueError('IHDP action source columns must be binary.')
        A[:, 2:] = 1-A[:, 2:]
        X = frame.drop(columns=cols).astype(float)
        continuous = [c for c in ['bw','b.head','preterm','birth.o','nnhealth','momage'] if c in X]
        if continuous:
            X[continuous] = StandardScaler().fit_transform(X[continuous])
    elif dataset == 'acic':
        if assignment_path is None:
            raise ValueError('ACIC requires assignment_path pointing to zymu_1.csv.')
        assignment = pd.read_csv(assignment_path)
        assignment.columns = assignment.columns.str.strip()
        z = assignment['z'].to_numpy(dtype=int)
        if len(z) != len(frame):
            raise ValueError('ACIC covariate and assignment rows must match.')
        if not all(f'x_{i+1}' in frame for i in range(frame.shape[1])):
            frame.columns = [f'x_{i+1}' for i in range(frame.shape[1])]
        cols = ['x_15', 'x_16', 'x_22']
        A = np.column_stack((z, 1-(frame[cols].to_numpy(dtype=float)>0).astype(int)))
        X = pd.get_dummies(frame.drop(columns=cols), drop_first=False)
        X = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
    else:
        raise ValueError('dataset must be ihdp or acic.')
    if not np.isin(A, [0, 1]).all() or not np.isfinite(X.to_numpy()).all():
        raise ValueError('Expected finite covariates and binary actions.')
    return X.to_numpy(dtype=float), A


def holistic_semisynthetic(*, dataset, path, assignment_path=None, data_seed=0,
                            s=1., noise_sd=.5):
    X, A = holistic_covariates(dataset, path=path, assignment_path=assignment_path)
    rng = np.random.default_rng(data_seed)
    truth = HolisticResponse(s=s, beta_x=rng.normal(0, .15, X.shape[1]),
                             beta_g=rng.normal(0, .20, X.shape[1]), k=A.shape[1])
    Y = truth.predict(X, A)+rng.normal(0, noise_sd, len(X))
    data = Dataset(X, Y[:, None], A, ('binary',)*A.shape[1], ('continuous',), truth)
    data.background_rng_state = rng.bit_generator.state
    return data
