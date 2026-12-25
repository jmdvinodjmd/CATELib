"""Adversarial de-confounding for binary treatment.

Chauhan et al. (AISTATS 2023), https://proceedings.mlr.press/v206/chauhan23a.html
Companion capsule: https://codeocean.com/capsule/1529546
SNet+ capsule export: architecture and loss reference. The scheduled
reversal coefficient clamps progress, correcting the original cutoff branch.
SNet+ uses five representations and DRCFR+ uses three. Only the confounder
representation receives the reversed treatment-classification gradient.
"""

from itertools import combinations
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from catelib.training import outcome_loss
from .._inputs import validate_treatment
from .base import NeuralEstimator


def _mlp(inputs, hidden, outputs):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.ReLU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))
from catelib.identification import inputs


class _ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, strength):
        ctx.strength = strength
        return features.view_as(features)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.strength * gradient, None


class _BinaryOutcomeLearner(NeuralEstimator):
    supported_treatment_types = ("binary",)
    max_treatments = 1

    def _train(self, X, Y, *, treatment, validation_data=None):
        treatment = validate_treatment(self, treatment)
        if len(np.unique(treatment)) != 2:
            raise ValueError("Fit on rows containing both binary treatment arms.")
        if np.asarray(Y).ndim > 1 and np.asarray(Y).shape[1] != 1:
            raise ValueError("This estimator requires one outcome.")
        if validation_data is not None:
            Xv, Yv, Tv = validation_data
            validation_data = Xv, Yv, validate_treatment(self, Tv)
        return super()._train(X, Y, treatment=treatment, validation_data=validation_data)

    def predict(self, X=None, *, treatment, data=None):
        X = inputs.query_features(self, X, data)
        if not np.isin(treatment, (0, 1)).all():
            raise ValueError("Predict with binary actions 0 and 1.")
        return super().predict(X, treatment=treatment)


class _AdversarialNetwork(nn.Module):
    def __init__(self, estimator, layout):
        super().__init__()
        p = estimator.n_features_in_
        width = estimator.representation_dim
        self.layout = layout
        self.domain_weight = estimator.domain_weight
        self.orthogonality = estimator.orthogonality
        self.reversal_strength = estimator.reversal_strength
        self.reversal_epochs = estimator.reversal_epochs
        self.set_epoch(0)

        roles = {"shared": ("C",), "three": ("I", "C", "A"),
                 "five": ("I", "C", "A", "A0", "A1")}[layout]
        self.representations = nn.ModuleDict(
            {role: nn.Sequential(nn.Linear(p, width), nn.ReLU()) for role in roles})
        outcome_width = width * {"shared": 1, "three": 2, "five": 3}[layout]
        propensity_width = width if layout == "shared" else 2 * width
        self.heads = estimator._build_heads((outcome_width, outcome_width, propensity_width))

    def set_epoch(self, epoch):
        progress = min(epoch / self.reversal_epochs, 1.0)
        self.strength = self.reversal_strength * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)

    def _head(self, index, features):
        if isinstance(self.heads, nn.ModuleList):
            return self.heads[index](features)
        return self.heads(features, index)

    def _outcomes(self, X):
        reps = {role: network(X) for role, network in self.representations.items() if role != "I"}
        mu = []
        for arm in (0, 1):
            parts = [reps[role] for role in ("A", f"A{arm}", "C") if role in reps]
            mu.append(self._head(arm, torch.cat(parts, dim=1)))
        return mu, reps["C"]

    def forward(self, X, treatment):
        (mu0, mu1), _ = self._outcomes(X)
        return torch.where(treatment == 1, mu1, mu0)

    def training_loss(self, X, Y, treatment, outcome_types):
        (mu0, mu1), confounder = self._outcomes(X)
        fit = outcome_loss(torch.where(treatment == 1, mu1, mu0), Y, outcome_types)
        if fit is None:
            return None
        reversed_features = _ReverseGradient.apply(confounder, self.strength)
        if "I" in self.representations:
            reversed_features = torch.cat((self.representations["I"](X), reversed_features), dim=1)
        assignment = self._head(2, reversed_features)
        loss = fit + self.domain_weight * F.binary_cross_entropy_with_logits(assignment, treatment)
        if self.orthogonality and len(self.representations) > 1:
            contributions = [rep[0].weight.abs().mean(0) for rep in self.representations.values()]
            overlap = sum(a @ b for a, b in combinations(contributions, 2))
            normalization = sum((value.sum() - 1).square() for value in contributions)
            loss = loss + self.orthogonality * (overlap + normalization)
        return loss


class DRCFRPlus(_BinaryOutcomeLearner):
    """Three-representation adversarial learner for one binary action."""

    representation_layout = "three"

    def __init__(self, hidden_sizes=(16,), representation_dim=16, domain_weight=1.,
                 reversal_strength=1., reversal_epochs=300, orthogonality=.01,
                 outcome_types=None, learning_rate=.001, weight_decay=0., batch_size=64,
                 max_epochs=50, patience=10, random_state=0, device="cpu"):
        self.hidden_sizes = hidden_sizes
        self.representation_dim = representation_dim
        self.domain_weight = domain_weight
        self.reversal_strength = reversal_strength
        self.reversal_epochs = reversal_epochs
        self.orthogonality = orthogonality
        self.outcome_types = outcome_types
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state
        self.device = device

    def _build_heads(self, dimensions):
        return nn.ModuleList(_mlp(size, self.hidden_sizes, 1) for size in dimensions)

    def _build_network(self):
        if self.reversal_epochs <= 0 or min(self.reversal_strength, self.domain_weight, self.orthogonality) < 0:
            raise ValueError("Set positive reversal_epochs and nonnegative loss weights.")
        return _AdversarialNetwork(self, self.representation_layout)


class SNetPlus(DRCFRPlus):
    """Five-representation version with a separate outcome branch per arm."""

    representation_layout = "five"
