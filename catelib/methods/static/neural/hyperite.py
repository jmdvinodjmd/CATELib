"""HyperITE variants for a single binary treatment.

Chauhan et al. (AISTATS 2024), https://proceedings.mlr.press/v238/chauhan24a.html
Reference implementation: https://github.com/jmdvinodjmd/HyperITE
This implementation uses the all-weights generator, with CATELib's shared
training loop. H-learner separately embeds simultaneous treatment vectors.
"""

import numpy as np
import torch
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from catelib.metrics.selection import weighted_pseudo_outcome, x_pseudo_outcome
from catelib.training import outcome_loss
from .._effect import BinaryEffectEstimator
from .adversarial import DRCFRPlus, _BinaryOutcomeLearner, _mlp
from catelib.identification import inputs


class _GeneratedHeads(nn.Module):
    """Generate the parameters of each head from its learned task embedding."""

    def __init__(self, heads, inputs, estimator):
        super().__init__()
        self.sizes = inputs, *estimator.hidden_sizes, 1
        self.embedding = nn.Embedding(heads, estimator.task_embedding_dim)
        count = sum((left + 1) * right for left, right in zip(self.sizes, self.sizes[1:]))
        self.hypernetwork = _mlp(estimator.task_embedding_dim, estimator.hypernet_sizes, count)

    def forward(self, X, head):
        weights = self.hypernetwork(self.embedding.weight[head])
        values = F.pad(X, (0, self.sizes[0] - X.shape[1]))
        offset = 0
        for layer, (left, right) in enumerate(zip(self.sizes, self.sizes[1:])):
            end = offset + left * right
            values = F.linear(values, weights[offset:end].reshape(right, left), weights[end:end + right])
            if layer < len(self.sizes) - 2:
                values = F.relu(values)
            offset = end + right
        return values


class _HyperOutcomeNetwork(nn.Module):
    def __init__(self, estimator, architecture):
        super().__init__()
        self.architecture = architecture
        p = estimator.n_features_in_
        self.representation = nn.Identity()
        heads, inputs = 2, p
        if architecture == "s":
            heads, inputs = 1, p + 1
        elif architecture == "tarnet":
            inputs = estimator.representation_dim
            self.representation = nn.Sequential(nn.Linear(p, inputs), nn.ReLU())
        elif architecture == "dr":
            heads = 3
        self.heads = _GeneratedHeads(heads, inputs, estimator)

    def forward(self, X, treatment):
        if self.architecture == "s":
            return self.heads(torch.cat((X, treatment), dim=1), 0)
        X = self.representation(X)
        return torch.where(treatment == 1, self.heads(X, 1), self.heads(X, 0))

    def training_loss(self, X, Y, treatment, outcome_types):
        loss = outcome_loss(self(X, treatment), Y, outcome_types)
        if loss is not None and self.architecture == "dr":
            loss = loss + F.binary_cross_entropy_with_logits(self.heads(X, 2), treatment)
        return loss


class HyperTLearner(_BinaryOutcomeLearner):
    """Generate two distinct outcome networks from learned arm embeddings."""

    architecture = "t"

    def __init__(self, hidden_sizes=(16,), hypernet_sizes=(16,), task_embedding_dim=8,
                 representation_dim=16, outcome_types=None, learning_rate=.001,
                 weight_decay=0., batch_size=64, max_epochs=50, patience=10,
                 random_state=0, device="cpu"):
        self.hidden_sizes = hidden_sizes
        self.hypernet_sizes = hypernet_sizes
        self.task_embedding_dim = task_embedding_dim
        self.representation_dim = representation_dim
        self.outcome_types = outcome_types
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state
        self.device = device

    def _build_network(self):
        return _HyperOutcomeNetwork(self, self.architecture)


class HyperSLearner(HyperTLearner):
    """Generate one joint X-and-treatment outcome model."""

    architecture = "s"


class HyperTARNet(HyperTLearner):
    """Generate arm-specific outcome heads on a shared learned representation."""

    architecture = "tarnet"


class HyperMitNet(DRCFRPlus):
    """Generate outcome and assignment heads on an adversarial shared trunk."""

    representation_layout = "shared"

    def __init__(self, hidden_sizes=(16,), hypernet_sizes=(16,), task_embedding_dim=8,
                 representation_dim=16, domain_weight=1., reversal_strength=1.,
                 reversal_epochs=300, orthogonality=.01, outcome_types=None,
                 learning_rate=.001, weight_decay=0., batch_size=64, max_epochs=50,
                 patience=10, random_state=0, device="cpu"):
        super().__init__(hidden_sizes, representation_dim, domain_weight,
                         reversal_strength, reversal_epochs, orthogonality,
                         outcome_types, learning_rate, weight_decay, batch_size,
                         max_epochs, patience, random_state, device)
        self.hypernet_sizes = hypernet_sizes
        self.task_embedding_dim = task_embedding_dim

    def _build_heads(self, dimensions):
        return _GeneratedHeads(len(dimensions), max(dimensions), self)


class HyperSNet(HyperMitNet):
    """Use generated heads in the five-representation SNet+ architecture."""

    representation_layout = "five"


class _HyperDRNuisance(HyperTLearner):
    architecture = "dr"

    def propensity(self, X):
        device = next(self.network_.parameters()).device
        X = torch.as_tensor(self.x_scaler_.transform(X), dtype=torch.float32, device=device)
        with torch.no_grad():
            return self.network_.heads(X, 2).sigmoid().cpu().numpy()[:, 0]


class HyperRALearner(BinaryEffectEstimator):
    """Regress imputed effects from cross-fitted HyperT outcome heads."""

    def __init__(self, nuisance_model=None, effect_model=None, cv=2, min_propensity=.01,
                 nuisance_epochs=50, outcome_types=None, random_state=0):
        self.nuisance_model = nuisance_model
        self.effect_model = effect_model
        self.cv = cv
        self.min_propensity = min_propensity
        self.nuisance_epochs = nuisance_epochs
        self.outcome_types = outcome_types
        self.random_state = random_state

    def _nuisance(self):
        return HyperTLearner(max_epochs=self.nuisance_epochs, random_state=self.random_state)

    def _proxy(self, y, t, mu0, mu1, propensity):
        return x_pseudo_outcome(y, t, mu0, mu1)

    supported_strategies = ("backdoor",)

    fit = inputs.fit
    plot_dag = inputs.plot_dag
    plot_identification = inputs.plot_identification

    def _train(self, X, Y, *, treatment, validation_data=None):
        X, y, T = self._fit_arrays(X, Y, treatment)
        t = T[:, 0].astype(int)
        if self.cv < 2 or np.bincount(t).min() < self.cv:
            raise ValueError("Each training arm needs at least cv patients, with cv >= 2.")
        template = self._nuisance() if self.nuisance_model is None else self.nuisance_model
        splitter = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        proxy = np.empty(len(X))
        for train, held in splitter.split(X, t):
            nuisance = clone(template).fit(X[train], y[train], treatment=T[train])
            mu0 = nuisance.predict(X[held], treatment=[0])[:, 0]
            mu1 = nuisance.predict(X[held], treatment=[1])[:, 0]
            propensity = nuisance.propensity(X[held]) if hasattr(nuisance, "propensity") else None
            proxy[held] = self._proxy(y[held], t[held], mu0, mu1, propensity)
        model = (make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16,),
                                                            random_state=self.random_state))
                 if self.effect_model is None else clone(self.effect_model))
        self.model_ = model.fit(X, proxy)
        return self

    def _treated_effect(self, X):
        return self.model_.predict(X)


class HyperDRLearnerPartial(HyperRALearner):
    """Regress DR scores from joint hypernetwork outcome and propensity heads."""

    def _nuisance(self):
        return _HyperDRNuisance(max_epochs=self.nuisance_epochs, random_state=self.random_state)

    def _proxy(self, y, t, mu0, mu1, propensity):
        if propensity is None:
            raise ValueError("The DR nuisance model must expose propensity(X).")
        if not 0 < self.min_propensity < .5:
            raise ValueError("min_propensity must lie in (0, .5).")
        return weighted_pseudo_outcome(y, t, propensity, mu0=mu0, mu1=mu1,
                                       clip=self.min_propensity)
