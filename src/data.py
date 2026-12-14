"""Load benchmark data and construct the normalized incidence operator."""

from hashlib import sha256
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
import torch
from torch_geometric.utils import coalesce


COCITATION = {"cora", "citeseer", "pubmed"}
COAUTHORSHIP = {"coauthor_cora": "cora", "coauthor_dblp": "dblp"}
ASSETS = Path(__file__).resolve().parents[1] / "assets"
CORNELL_FEATURES = {
    "house-committees": ASSETS / "house-features.npz",
    "walmart-trips": ASSETS / "walmart-features.npz",
}


def bipartite_edges(vertices, hyperedges, num_nodes):
    vertices = torch.as_tensor(vertices, dtype=torch.long)
    hyperedges = torch.as_tensor(hyperedges, dtype=torch.long) + num_nodes
    edges = torch.stack((torch.cat((vertices, hyperedges)), torch.cat((hyperedges, vertices))))
    return coalesce(edges, num_nodes=int(edges.max()) + 1)


def load_citation(directory):
    with (directory / "features.pickle").open("rb") as stream:
        features = pickle.load(stream).todense()
    with (directory / "labels.pickle").open("rb") as stream:
        labels = pickle.load(stream)
    with (directory / "hypergraph.pickle").open("rb") as stream:
        hypergraph = pickle.load(stream)

    vertices, hyperedges = [], []
    for index, members in enumerate(hypergraph.values()):
        vertices.extend(members)
        hyperedges.extend([index] * len(members))
    edges = bipartite_edges(vertices, hyperedges, len(labels))
    return torch.tensor(np.asarray(features), dtype=torch.float32), torch.as_tensor(labels).long(), edges


def load_line_expansion(directory):
    name = directory.name
    content = np.genfromtxt(directory / f"{name}.content", dtype=str)
    source_edges = np.genfromtxt(directory / f"{name}.edges", dtype=np.int32)
    index = {int(node): position for position, node in enumerate(content[:, 0])}
    vertices, hyperedges = np.array([index[node] for node in source_edges.flat]).reshape(-1, 2).T
    num_nodes = int(vertices.max()) + 1
    features = torch.tensor(content[:num_nodes, 1:-1].astype(np.float32))
    labels = torch.tensor(content[:num_nodes, -1].astype(float), dtype=torch.long)
    edges = bipartite_edges(vertices, hyperedges - num_nodes, num_nodes)
    return features, labels, edges


def load_yelp(directory):
    coordinates = pd.read_csv(directory / "yelp_restaurant_latlong.csv").to_numpy()
    locations = pd.read_csv(directory / "yelp_restaurant_locations.csv")
    names = pd.read_csv(directory / "yelp_restaurant_name.csv").to_numpy().ravel()
    vectorizer = CountVectorizer(max_features=1000, stop_words="english", strip_accents="ascii")
    name_features = vectorizer.fit_transform(names).toarray()
    rows = np.arange(len(locations))
    state = np.zeros((len(locations), locations.state_int.max()))
    city = np.zeros((len(locations), locations.city_int.max()))
    state[rows, locations.state_int.to_numpy() - 1] = 1
    city[rows, locations.city_int.to_numpy() - 1] = 1
    features = torch.tensor(np.hstack((coordinates, state, city, name_features)), dtype=torch.float32)
    labels = torch.tensor(
        pd.read_csv(directory / "yelp_restaurant_business_stars.csv").to_numpy().ravel(), dtype=torch.long
    )
    memberships = pd.read_csv(directory / "yelp_restaurant_incidence_H.csv")
    edges = bipartite_edges(
        memberships.node.to_numpy() - 1, memberships.he.to_numpy() - 1, len(labels)
    )
    return features, labels, edges


def load_cornell(directory, noise):
    name = directory.name
    labels = np.loadtxt(directory / f"node-labels-{name}.txt", dtype=np.int64)
    feature_key = "noise_0_6" if name == "house-committees" and noise == 0.6 else "noise_1"
    with np.load(CORNELL_FEATURES[name], allow_pickle=False) as archive:
        label_digest = sha256(labels.astype("<i8", copy=False).tobytes()).hexdigest()
        if label_digest != archive["node_labels_sha256"].item():
            raise ValueError(f"The bundled features for {name} require the AllSet node order and labels")
        matrix = archive[feature_key]
    if matrix.shape != (len(labels), 100) or matrix.dtype != np.float32:
        raise ValueError(f"The bundled features for {name} must have 100 float32 columns")
    features = torch.from_numpy(matrix)
    if name == "walmart-trips" and noise == 0.6:
        # Keep the benchmark's class centers and rescale the archived Gaussian residual.
        centers = torch.zeros_like(features)
        centers[torch.arange(len(labels)), labels - 1] = 1
        features = centers + noise * (features - centers)

    vertices, hyperedges = [], []
    with (directory / f"hyperedges-{name}.txt").open() as stream:
        for index, line in enumerate(stream):
            members = [int(node) - 1 for node in line.strip().split(",")]
            vertices.extend(members)
            hyperedges.extend([index] * len(members))
    edges = bipartite_edges(vertices, hyperedges, len(labels))
    return features, torch.as_tensor(labels), edges


def normalize_incidence(edges, num_nodes, self_loops):
    order = torch.argsort(edges[0])
    edges = edges[:, order]
    vertices, hyperedges = edges[:, edges[0] < num_nodes]
    hyperedges = hyperedges - num_nodes
    if self_loops:
        _, index, cardinality = torch.unique(hyperedges, return_inverse=True, return_counts=True)
        needs_loop = torch.ones(num_nodes, dtype=torch.bool)
        needs_loop[vertices[cardinality[index] == 1]] = False
        nodes = needs_loop.nonzero(as_tuple=True)[0]
        loop_ids = torch.arange(nodes.numel()) + hyperedges.max() + 1
        vertices = torch.cat((vertices, nodes))
        hyperedges = torch.cat((hyperedges, loop_ids))
        order = torch.argsort(vertices)
        vertices, hyperedges = vertices[order], hyperedges[order]

    shape = (num_nodes, int(hyperedges.max()) + 1)
    incidence = sparse.coo_matrix((np.ones(vertices.numel()), (vertices.numpy(), hyperedges.numpy())), shape=shape)
    node_degree = np.asarray(incidence.sum(axis=1)).ravel()
    edge_degree = np.asarray(incidence.sum(axis=0)).ravel()
    with np.errstate(divide="ignore"):
        node_scale = node_degree ** -0.5
        edge_scale = edge_degree ** -0.5
    node_scale[node_degree == 0] = 0
    edge_scale[edge_degree == 0] = 0
    normalized = (sparse.diags(node_scale) @ incidence @ sparse.diags(edge_scale)).tocoo()
    indices = torch.from_numpy(np.vstack((normalized.row, normalized.col))).long()
    values = torch.from_numpy(normalized.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, shape).coalesce()


def load_benchmark(config, data_dir):
    raw = data_dir / "raw_data" / "AllSet_all_raw_data"
    name = config.dataset
    if name in COCITATION:
        features, labels, edges = load_citation(raw / "cocitation" / name)
    elif name in COAUTHORSHIP:
        features, labels, edges = load_citation(raw / "coauthorship" / COAUTHORSHIP[name])
    elif name == "yelp":
        features, labels, edges = load_yelp(raw / name)
    elif config.noise is not None:
        features, labels, edges = load_cornell(raw / name, config.noise)
    else:
        features, labels, edges = load_line_expansion(raw / name)

    labeled = labels >= 0
    if config.compact_labels:
        _, labels[labeled] = torch.unique(labels[labeled], sorted=True, return_inverse=True)
    if config.scale_features:
        features = torch.nn.functional.normalize(features, dim=1) * np.sqrt(features.size(1))
    incidence = normalize_incidence(edges, len(labels), config.self_loops)
    return features, labels, incidence


def random_split(labels, rng):
    labeled = (labels >= 0).nonzero(as_tuple=True)[0]
    count = labeled.numel()
    n_train, n_valid = int(0.5 * count), int(0.25 * count)
    order = labeled[torch.from_numpy(rng.permutation(count))]
    return order[:n_train], order[n_train:n_train + n_valid], order[n_train + n_valid:]
