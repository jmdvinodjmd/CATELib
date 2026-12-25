"""Binary CausalPFN-style conditional potential-outcome prediction.

Paper: https://arxiv.org/abs/2506.07918
Checkpoint format and model architecture: https://github.com/vdblm/CausalPFN
CATELib adapts the author's TabDPT architecture for local weights and episodic
training. It uses full context and a fixed temperature, without the authors'
retrieval, ensembling or calibration pipeline. See THIRD_PARTY_NOTICES.md.

Earlier TabDPT architecture: https://arxiv.org/abs/2410.18164
The upstream licence is reproduced in LICENSE-CausalPFN.
"""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from catelib.results import file_hash
from .._effect import BinaryEffectEstimator
from catelib.identification import inputs


class _ContextBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.q_proj = nn.Linear(width, 3 * width, bias=False)
        self.kv_proj = nn.Linear(width, 2 * width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        self.attn_norm = nn.RMSNorm(width, eps=1e-6)
        self.ff_norm = nn.RMSNorm(width, eps=1e-6)
        self.q_norm = nn.RMSNorm(self.head_width, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_width, eps=1e-6)

    def _heads(self, x):
        return x.reshape(-1, self.heads, self.head_width).transpose(0, 1)

    def forward(self, tokens, n_context):
        h = self.attn_norm(tokens)
        q, features, gate = self.q_proj(h).chunk(3, dim=-1)
        k, v = self.kv_proj(h[:n_context]).chunk(2, dim=-1)
        q = self.q_norm(self.q_norm(self._heads(q)) * (math.log2(n_context) / 10))
        k = self.k_norm(self.k_norm(self._heads(k)))
        attention = F.scaled_dot_product_attention(q, k, self._heads(v))
        attention = attention.transpose(0, 1).reshape_as(tokens)
        return tokens + self.ff_norm(self.out_proj(attention + features * F.silu(gate)))


class _PotentialOutcomeTransformer(nn.Module):
    def __init__(self, features, width, heads, layers, hidden, classes, bins):
        super().__init__()
        self.features = features
        self.bins = bins
        self.encoder = nn.Linear(features, width)
        self.y_encoder = nn.Linear(1, width)
        self.xnorm = nn.LayerNorm(width, bias=False)
        self.ynorm = nn.LayerNorm(width, bias=False)
        self.transformer_encoder = nn.ModuleList(_ContextBlock(width, heads) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(width, hidden, bias=False), nn.GELU(),
                                  nn.Linear(hidden, classes + bins, bias=False))

    def forward(self, context, y, query):
        features = F.pad(torch.cat((context, query)), (0, self.features - context.shape[1]))
        n = len(context)
        x = (features - features[:n].mean(0)) / (features[:n].std(0) + 1e-6)
        observed = x[:n]
        center = observed.mean(0)
        keep = (observed - center).abs() <= 10 * observed.std(0)
        count = keep.sum(0).clamp_min(2)
        mean = torch.where(keep, observed, 0).sum(0) / count
        cutoff = 10 * (torch.where(keep, (observed - mean)**2, 0).sum(0) / (count - 1)).sqrt()
        x = self.xnorm(self.encoder(x.clamp(center - cutoff, center + cutoff)))
        tokens = torch.cat((x[:n] + self.ynorm(self.y_encoder(y[:, None])), x[n:]))
        for layer in self.transformer_encoder:
            tokens = layer(tokens, n)
        logits = self.head(tokens[n:])
        return 30 * torch.tanh(logits[:, -self.bins:] / (7.5 * math.sqrt(tokens.shape[-1])))


class CausalPFN(BinaryEffectEstimator):
    def __init__(self, checkpoint=None, device="cpu", outcome_types=None, width=64, heads=4,
                 layers=2, training_steps=100, context_size=128, learning_rate=.001,
                 random_state=0):
        self.checkpoint = checkpoint
        self.device = device
        self.outcome_types = outcome_types
        self.width = width
        self.heads = heads
        self.layers = layers
        self.training_steps = training_steps
        self.context_size = context_size
        self.learning_rate = learning_rate
        self.random_state = random_state

    def checkpoint_identity(self):
        return None if self.checkpoint is None else file_hash(Path(self.checkpoint))

    def _initialize(self, features):
        if self.checkpoint is None:
            if min(self.width, self.heads, self.layers) < 1 or self.width % self.heads:
                raise ValueError("Use positive width, heads and layers, with width divisible by heads.")
            config = dict(features=features, width=self.width, heads=self.heads, layers=self.layers,
                          hidden=2 * self.width, classes=0, bins=64)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.random_state)
                model = _PotentialOutcomeTransformer(**config)
        else:
            saved = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            if "architecture" in saved:
                model = _PotentialOutcomeTransformer(**saved["architecture"])
                state = saved["state_dict"]
            else:
                cfg = saved["model_config"]["model"]
                model = _PotentialOutcomeTransformer(
                    cfg["max_num_features"], cfg["emsize"], cfg["nhead"], cfg["nlayers"],
                    cfg["emsize"] * cfg["nhid_factor"], cfg["max_num_classes"], cfg["nbins"])
                state = {key.removeprefix("model.").removeprefix("_orig_mod."): value
                         for key, value in saved["model_state_dict"].items() if key.startswith("model.")}
            model.load_state_dict(state, strict=True)
        if features > model.features:
            raise ValueError(f"This checkpoint supports at most {model.features - 1} covariates.")
        return model.to(self.device)

    def _episode(self, model, context, y, query):
        group = context[:, 0].long()
        means = torch.stack([y[group == arm].mean() for arm in (0, 1)])
        scales = torch.stack([y[group == arm].std(unbiased=False) for arm in (0, 1)]).clamp_min(1e-6)
        logits = model(context, (y - means[group]) / scales[group], query)
        centers = -10 + (torch.arange(model.bins, device=query.device) + .5) * (20 / model.bins)
        actions = query[:, 0].long()
        return logits, centers, means[actions], scales[actions]

    def _tensor(self, array):
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    supported_strategies = ("backdoor",)

    fit = inputs.fit
    plot_dag = inputs.plot_dag
    plot_identification = inputs.plot_identification

    def _train(self, X, Y, *, treatment, validation_data=None):
        """Fit from factual episodes, or condition pretrained weights on these rows."""
        X, y, T = self._fit_arrays(X, Y, treatment)
        context = self._tensor(np.column_stack((T, X)))
        outcomes = self._tensor(y)
        model = self._initialize(context.shape[1])
        if self.checkpoint is None:
            if min(self.training_steps, self.context_size - 1) < 1 or len(X) < 3:
                raise ValueError("Scratch training requires positive steps, context of at least two and three rows.")
            rng = np.random.default_rng(self.random_state)
            groups = [np.flatnonzero(T[:, 0] == arm) for arm in (0, 1)]
            optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate)
            for _ in range(self.training_steps):
                anchors = [rng.choice(rows) for rows in groups]
                remaining = rng.permutation(np.setdiff1d(np.arange(len(X)), anchors))
                size = min(self.context_size - 2, len(remaining) // 2)
                context_rows = np.r_[anchors, remaining[:size]].tolist()
                query_rows = remaining[size:size + 64].tolist()
                self._train_episode(model, optimizer, context[context_rows], outcomes[context_rows],
                                    context[query_rows], outcomes[query_rows])
        self.model_ = model.eval()
        self.context_ = context
        self.outcomes_ = outcomes
        return self

    def _train_episode(self, model, optimizer, context, outcomes, query, targets):
        logits, centers, shift, scale = self._episode(model, context, outcomes, query)
        standardized_target = ((targets - shift) / scale).clamp(-10, 10)
        labels = (-.5 * ((standardized_target[:, None] - centers) / .5)**2).softmax(-1)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def pretrain(self, tasks, *, n_features, checkpoint_path):
        """Train across tasks and save weights.

        Each task is (X_context, T_context, Y_context, X_query, Y0_query,
        Y1_query), with both treatment arms represented in its context.
        """
        if self.checkpoint is not None:
            raise ValueError("Start pretraining with checkpoint=None.")
        model = self._initialize(n_features + 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate)
        steps = 0
        for X, T, y, query, y0, y1 in tasks:
            X, y, T = self._fit_arrays(X, y, T)
            query = np.asarray(query)
            if X.shape[1] != n_features or query.ndim != 2 or query.shape[1] != n_features:
                raise ValueError("Context and query must match n_features.")
            y0, y1 = np.ravel(y0), np.ravel(y1)
            if (not len(query) or len(y0) != len(query) or len(y1) != len(query)
                    or not all(np.isfinite(values).all() for values in (query, y0, y1))):
                raise ValueError("Each task needs finite query rows and two aligned outcome vectors.")
            actions = np.repeat([0, 1], len(query))
            self._train_episode(model, optimizer, self._tensor(np.column_stack((T, X))),
                                self._tensor(y),
                                self._tensor(np.column_stack((actions, np.tile(query, (2, 1))))),
                                self._tensor(np.concatenate((y0, y1))))
            steps += 1
        if not steps:
            raise ValueError("Supply at least one pretraining task.")
        torch.save(dict(architecture=dict(features=n_features + 1, width=self.width, heads=self.heads,
                                          layers=self.layers, hidden=2*self.width, classes=0, bins=64),
                        state_dict=model.state_dict()), checkpoint_path)
        return Path(checkpoint_path)

    @torch.no_grad()
    def _treated_effect(self, X):
        results = []
        for chunk in np.array_split(X, math.ceil(len(X) / 256)):
            actions = np.repeat([0, 1], len(chunk))
            query = self._tensor(np.column_stack((actions, np.tile(chunk, (2, 1)))))
            logits, centers, shift, scale = self._episode(self.model_, self.context_, self.outcomes_, query)
            predictions = (logits.softmax(-1) @ centers) * scale + shift
            control, treated = predictions.chunk(2)
            results.append((treated - control).cpu().numpy())
        return np.concatenate(results)
