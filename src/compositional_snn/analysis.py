"""Post-learning diagnostics. This module never changes synapses."""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.spatial.distance import cosine
from scipy.stats import t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _probe(Xtr, ytr, Xte, yte):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=1000)).fit(Xtr, ytr)
    return accuracy_score(yte, m.predict(Xte))


def cross_condition(X, c, s, held, rng, n_perm=100):
    familiar = ~held;
    out = {}
    specs = {'color': (c, s, ([0, 1], [2, 3])), 'shape': (s, c, ([0, 1], [2, 3]))}
    for name, (target, nuis, (a, b)) in specs.items():
        scores = [];
        perms = []
        for trvals, tevals in [(a, b), (b, a)]:
            tr = familiar & np.isin(nuis, trvals);
            te = familiar & np.isin(nuis, tevals)
            scores.append(_probe(X[tr], target[tr], X[te], target[te]))
            for _ in range(n_perm): perms.append(_probe(X[tr], rng.permutation(target[tr]), X[te], target[te]))
        out[name + '_cross'] = float(np.mean(scores));
        out[name + '_perm'] = float(np.mean(perms));
        out[name + '_perm95'] = float(np.quantile(perms, .95))
    return out


def held_out(X, c, s, held, rng, n_perm=100):
    out = {}
    for name, y in [('color', c), ('shape', s)]:
        score = _probe(X[~held], y[~held], X[held], y[held]);
        null = []
        for _ in range(n_perm): null.append(_probe(X[~held], rng.permutation(y[~held]), X[held], y[held]))
        out['held_' + name] = float(score);
        out['held_' + name + '_perm'] = float(np.mean(null));
        out['held_' + name + '_perm95'] = float(np.quantile(null, .95))
    return out


def geometry(X, c, s, held, rng):
    means = {(i, j): X[(c == i) & (s == j)].mean(0) for i in range(4) for j in range(4)};
    sims = [];
    null = []
    for i, j in sorted(set(zip(c[held].tolist(), s[held].tolist()))):
        cr = (i + 1) % 4;
        sr = (j + 2) % 4
        pred = means[(i, sr)] + means[(cr, j)] - means[(cr, sr)];
        obs = means[(i, j)]
        sims.append(1 - cosine(obs, pred))
        for _ in range(50): null.append(1 - cosine(obs, rng.permutation(pred)))
    return {'recombination_cosine': float(np.nanmean(sims)), 'recombination_perm': float(np.nanmean(null)),
            'recombination_perm95': float(np.nanquantile(null, .95))}


def community_analysis(edges, weights, X, c, s, n_null=20):
    n = X.shape[1];
    G = nx.Graph();
    G.add_nodes_from(range(n))
    for a, b, w in zip(edges[0], edges[1], weights):
        if w > 0: G.add_edge(int(a), int(b), weight=float(w))
    comms = list(nx.community.greedy_modularity_communities(G, weight='weight'))
    mod = nx.community.modularity(G, comms, weight='weight') if len(comms) > 1 else 0.
    null = [];
    edge_count = G.number_of_edges();
    original_weights = np.array([d['weight'] for _, _, d in G.edges(data=True)])
    for k in range(n_null):
        H = G.copy()
        if edge_count > 2:
            nx.double_edge_swap(H, nswap=3 * edge_count, max_tries=100 * edge_count, seed=1000 + k)
        shuffled = np.random.default_rng(2000 + k).permutation(original_weights)
        for (_, _, d), w in zip(H.edges(data=True), shuffled): d['weight'] = float(w)
        hc = list(nx.community.greedy_modularity_communities(H, weight='weight'))
        null.append(nx.community.modularity(H, hc, weight='weight') if len(hc) > 1 else 0.)
    details = []
    for k, nodes in enumerate(comms):
        idx = np.array(sorted(nodes));
        z = X[:, idx].mean(1);
        M = np.array([[z[(c == i) & (s == j)].mean() for j in range(4)] for i in range(4)])
        grand = M.mean();
        ss = ((M - grand) ** 2).sum() + 1e-12;
        sc = 4 * ((M.mean(1) - grand) ** 2).sum();
        ss_ = 4 * ((M.mean(0) - grand) ** 2).sum();
        inter = max(0., ss - sc - ss_)
        parts = np.array([sc, ss_, inter]) / ss;
        labels = ['color', 'shape', 'conjunction'];
        best = int(np.argmax(parts));
        label = labels[best] if parts[best] >= .45 else 'neither'
        details.append({'id': k, 'size': len(idx), 'color_fraction': float(parts[0]), 'shape_fraction': float(parts[1]),
                        'interaction_fraction': float(parts[2]), 'label': label, 'nodes': idx.tolist()})
    return {'n_communities': len(comms), 'modularity': float(mod), 'modularity_null_mean': float(np.mean(null)),
            'modularity_null_95': float(np.quantile(null, .95)),
            'modularity_empirical_p': float((1 + np.sum(np.asarray(null) >= mod)) / (1 + len(null))),
            'communities': details}


def ci95(values):
    a = np.asarray(values, float);
    mean = a.mean();
    half = float(t.ppf(.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))
    return [float(mean - half), float(mean + half)]
