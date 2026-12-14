"""Iterative propagation and node classification with I2HGNN."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _IncidenceMultiply(torch.autograd.Function):
    """Apply a fixed sparse operator and reuse its transpose during backpropagation."""

    @staticmethod
    def forward(ctx, matrix, transpose, features):
        ctx.save_for_backward(transpose)
        return matrix @ features

    @staticmethod
    def backward(ctx, gradient):
        transpose, = ctx.saved_tensors
        return None, None, transpose @ gradient.contiguous()


class I2HGNNConv(nn.Module):
    """Apply the iterative updates to the projected node features."""

    def __init__(self, incidence, config):
        super().__init__()
        self.gamma = config.gamma
        self.beta = config.beta
        self.steps = config.steps
        self.proximal = config.proximal
        self.initialization = config.initialization
        self.gain = nn.Parameter(torch.empty(1, 1))
        self.bias = nn.Parameter(torch.empty(1, 1))
        self.register_buffer("incidence", incidence.to_sparse_csr(), persistent=False)
        self.register_buffer("transpose", incidence.t().coalesce().to_sparse_csr(), persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.gain)
        nn.init.xavier_normal_(self.bias)
        if self.initialization is not None:
            gain, bias = self.initialization
            nn.init.constant_(self.gain, gain)
            nn.init.constant_(self.bias, bias)

    def forward(self, features):
        node_state = features
        edge_state = 0
        correction = 0
        for _ in range(self.steps):
            mixed = (1 - self.gamma) * node_state + self.gamma * features
            extrapolated = mixed - self.gamma * correction
            edge_state = edge_state + self.beta * _IncidenceMultiply.apply(
                self.transpose, self.incidence, extrapolated
            )
            edge_state = edge_state * self.gain + self.bias
            if self.proximal == "relu":
                edge_state = F.relu(edge_state)
            correction = _IncidenceMultiply.apply(self.incidence, self.transpose, edge_state)
            node_state = mixed - self.gamma * correction
        return node_state


class I2HGNN(nn.Module):
    """Encode, propagate and classify hypergraph nodes."""

    def __init__(self, in_channels, num_classes, incidence, config):
        super().__init__()
        self.encoder = nn.Linear(in_channels, config.hidden)
        self.classifier = nn.Linear(config.hidden, num_classes)
        self.propagation = I2HGNNConv(incidence, config)
        self.input_dropout = nn.Dropout(config.input_dropout)
        self.dropout = nn.Dropout(config.dropout)
        self.mixing_logit = nn.Parameter(torch.zeros(1, 1))
        self.propagation_weight = config.propagation_weight

    def reset_parameters(self):
        self.encoder.reset_parameters()
        self.classifier.reset_parameters()
        self.propagation.reset_parameters()
        nn.init.uniform_(self.mixing_logit)
        if self.propagation_weight is not None:
            weight = self.propagation_weight
            nn.init.constant_(self.mixing_logit, math.log((1 - weight) / weight))

    def forward(self, features):
        encoded = self.dropout(F.relu(self.encoder(self.input_dropout(features))))
        propagated = self.propagation(encoded)
        mixing = self.mixing_logit.sigmoid()
        return self.classifier(mixing * encoded + (1 - mixing) * propagated)
