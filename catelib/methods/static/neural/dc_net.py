"""DC-Net for simultaneous continuous doses, adapted from Schweisthal et al.

Paper: https://arxiv.org/abs/2305.19742
Architecture source (MIT, Copyright 2023 Jonas Schweisthal):
https://github.com/JSchweisthal/ReliableDosageCombi/blob/f781ab56bb044773ffe559f1686ea36ae8cee82a/src/models/dynamic_net.py
The tensor-product truncated-power basis and dose-varying head follow the
upstream model. This port vectorizes the basis and uses CATELib's training
loop. The upstream policy and density networks are separate from this estimator.

Earlier architecture credited by the upstream source: Nie et al., VCNet.
https://openreview.net/forum?id=RmB-88r9dL
https://github.com/lushleaf/varying-coefficient-net-with-functional-tr
"""

import torch
from torch import nn

from .._inputs import validate_treatment
from .base import NeuralEstimator
from catelib.identification import inputs


class DoseLayer(nn.Module):
    def __init__(self, inputs, outputs, basis_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(inputs, outputs, basis_size))
        self.bias = nn.Parameter(torch.zeros(outputs, basis_size))
        nn.init.normal_(self.weight)

    def forward(self, features, basis):
        return torch.einsum("ni,iob,nb->no", features, self.weight, basis) + basis @ self.bias.T


class DoseCombinationNetwork(nn.Module):
    def __init__(self, n_features, n_doses, width, head_width, degree, knots):
        super().__init__()
        self.degree = degree
        self.register_buffer("knots", torch.tensor(knots, dtype=torch.float32))
        self.representation = nn.Sequential(nn.Linear(n_features, width), nn.ReLU(),
                                            nn.Linear(width, width), nn.ReLU())
        for layer in self.representation:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=.01)
                nn.init.zeros_(layer.bias)
        basis_size = (degree + 1 + len(knots))**n_doses
        self.hidden = DoseLayer(width, head_width, basis_size)
        self.outcome = DoseLayer(head_width, 1, basis_size)

    def forward(self, X, dose):
        terms = [torch.ones_like(dose)] + [dose**power for power in range(1, self.degree + 1)]
        terms.extend((dose - knot).clamp_min(0)**self.degree for knot in self.knots)
        basis = torch.stack(terms, dim=-1)
        joint = basis[:, 0]
        for component in range(1, dose.shape[1]):
            joint = (joint[:, :, None]*basis[:, component, None, :]).flatten(1)
        hidden = self.hidden(self.representation(X), joint).relu()
        return self.outcome(hidden, joint)


class DCNet(NeuralEstimator):
    """One continuous outcome and up to three simultaneous doses in [0, 1]."""

    supported_treatment_types = ("continuous",)
    max_treatments = 3
    dose_bounds = (0, 1)

    def __init__(self, width=32, head_width=16, degree=2, knots=(1/3, 2/3),
                 outcome_types=None, learning_rate=.001, weight_decay=0.,
                 max_epochs=100, batch_size=64, patience=15, random_state=0, device="cpu"):
        self.width = width
        self.head_width = head_width
        self.degree = degree
        self.knots = knots
        self.outcome_types = outcome_types
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state
        self.device = device

    def _train(self, X, Y, *, treatment, validation_data=None):
        treatment = validate_treatment(self, treatment)
        if validation_data is not None:
            validate_treatment(self, validation_data[2])
        return super()._train(X, Y, treatment=treatment, validation_data=validation_data)

    def _build_network(self):
        if self.outcome_types_ != ("continuous",):
            raise ValueError("DCNet requires one continuous outcome.")
        if not isinstance(self.degree, int) or self.degree < 1:
            raise ValueError("Spline degree must be a positive integer.")
        if any(not 0 < knot < 1 for knot in self.knots) or tuple(sorted(set(self.knots))) != tuple(self.knots):
            raise ValueError("Spline knots must be unique, increasing and inside (0, 1).")
        return DoseCombinationNetwork(self.n_features_in_, self.n_treatments_, self.width,
                                      self.head_width, self.degree, self.knots)

    def predict(self, X=None, *, treatment, data=None):
        X = inputs.query_features(self, X, data)
        import numpy as np
        action = np.asarray(treatment, dtype=float)
        validate_treatment(self, action[None, :] if action.ndim == 1 else action)
        return super().predict(X, treatment=action)
