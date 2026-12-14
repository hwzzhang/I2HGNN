"""Fixed configurations for the node classification benchmarks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    dataset: str
    epochs: int
    hidden: int
    lr: float
    weight_decay: float
    input_dropout: float
    dropout: float
    beta: float
    gamma: float
    steps: int
    # Table 4 controls whether to add missing singleton hyperedges.
    self_loops: bool = True
    # Hyperedge update map. The ReLU form clips the affine output at zero.
    proximal: str = "affine"
    initialization: tuple[float, float] | None = None
    propagation_weight: float | None = None
    optimizer: str = "adam"
    # Prefer lower validation loss when two epochs have the same accuracy.
    loss_tiebreak: bool = False
    # Mix the one-hot training targets with a uniform class distribution.
    label_smoothing: float = 0.0
    # Map observed labels to consecutive class indices starting at zero.
    compact_labels: bool = False
    scale_features: bool = False
    noise: float | None = None


EXPERIMENTS = {
    "cora": Experiment(
        "cora", epochs=1000, hidden=128, lr=0.01, weight_decay=0.0,
        input_dropout=0.3, dropout=0.9, beta=3.0, gamma=0.35, steps=5,
        initialization=(-0.5, 0.0),
        propagation_weight=0.5,
        optimizer="adamw",
        loss_tiebreak=True,
    ),
    "citeseer": Experiment(
        "citeseer", epochs=1000, hidden=256, lr=0.015, weight_decay=0.0005,
        input_dropout=0.3, dropout=0.95, beta=0.8, gamma=0.65, steps=3,
        initialization=(-0.5, 0.0),
    ),
    "pubmed": Experiment(
        "pubmed", epochs=1000, hidden=96, lr=0.015, weight_decay=0.0001,
        input_dropout=0.2, dropout=0.5, beta=0.8, gamma=1.0, steps=2,
        initialization=(-0.5, 0.0),
        propagation_weight=0.9,
    ),
    "cora-ca": Experiment(
        "coauthor_cora", epochs=1000, hidden=128, lr=0.002, weight_decay=0.0005,
        input_dropout=0.5, dropout=0.9, beta=2.5, gamma=1.15, steps=3,
        self_loops=False,
        initialization=(-0.5, 0.0),
        propagation_weight=0.5,
        loss_tiebreak=True,
    ),
    "dblp-ca": Experiment(
        "coauthor_dblp", epochs=3000, hidden=256, lr=0.01, weight_decay=0.0005,
        input_dropout=0.5, dropout=0.5, beta=0.4, gamma=0.65, steps=1,
        initialization=(-0.5, 0.0),
    ),
    "zoo": Experiment(
        "zoo", epochs=1000, hidden=64, lr=0.02, weight_decay=0.0005,
        input_dropout=0.5, dropout=0.5, beta=0.8, gamma=1.25, steps=3,
        initialization=(-0.5, 0.0),
        loss_tiebreak=True,
        compact_labels=True,
    ),
    "20news": Experiment(
        "20newsW100", epochs=1000, hidden=256, lr=0.01, weight_decay=0.0,
        input_dropout=0.3, dropout=0.5, beta=0.15, gamma=1.0, steps=3,
    ),
    "mushroom": Experiment(
        "Mushroom", epochs=1000, hidden=256, lr=0.015, weight_decay=0.0,
        input_dropout=0.0, dropout=0.5, beta=0.2, gamma=1.0, steps=1,
        initialization=(0.5, 0.05),
        propagation_weight=0.2,
        loss_tiebreak=True,
    ),
    "ntu2012": Experiment(
        "NTU2012", epochs=1000, hidden=256, lr=0.015, weight_decay=0.0005,
        input_dropout=0.0, dropout=0.5, beta=0.8, gamma=1.0, steps=1,
        loss_tiebreak=True,
        label_smoothing=0.1,
    ),
    "modelnet40": Experiment(
        "ModelNet40", epochs=2000, hidden=256, lr=0.02, weight_decay=0.0005,
        input_dropout=0.0, dropout=0.65, beta=0.2, gamma=1.0, steps=1,
        self_loops=False,
    ),
    "yelp": Experiment(
        "yelp", epochs=8000, hidden=64, lr=0.001, weight_decay=0.0005,
        input_dropout=0.1, dropout=0.6, beta=5.0, gamma=1.0, steps=1,
        self_loops=False,
        initialization=(1.0, 0.0),
        propagation_weight=0.95,
        compact_labels=True,
    ),
    "house-1": Experiment(
        "house-committees", epochs=1000, hidden=128, lr=0.03, weight_decay=0.001,
        input_dropout=0.3, dropout=0.9, beta=0.5, gamma=0.35, steps=1,
        proximal="relu",
        initialization=(0.5, 0.05),
        compact_labels=True,
        scale_features=True,
        noise=1.0,
    ),
    "walmart-1": Experiment(
        "walmart-trips", epochs=2000, hidden=256, lr=0.01, weight_decay=0.0005,
        input_dropout=0.0, dropout=0.5, beta=5.0, gamma=0.35, steps=3,
        self_loops=False,
        initialization=(-0.5, 0.0),
        compact_labels=True,
        noise=1.0,
    ),
    "house-0.6": Experiment(
        "house-committees", epochs=1000, hidden=96, lr=0.01, weight_decay=0.0005,
        input_dropout=0.6, dropout=0.9, beta=0.4, gamma=1.0, steps=4,
        proximal="relu",
        compact_labels=True,
        noise=0.6,
    ),
    "walmart-0.6": Experiment(
        "walmart-trips", epochs=2000, hidden=256, lr=0.02, weight_decay=0.0005,
        input_dropout=0.0, dropout=0.5, beta=2.0, gamma=0.8, steps=4,
        self_loops=False,
        initialization=(1.0, 0.0),
        compact_labels=True,
        noise=0.6,
    ),
}
