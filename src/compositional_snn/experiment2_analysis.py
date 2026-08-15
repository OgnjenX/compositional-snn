"""Post-hoc analyses for Experiment 2. Never imported by the learning model."""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.spatial.distance import cosine


def condition_means(X, c, s): return np.array([[X[(c == i) & (s == j)].mean(0) for j in range(4)] for i in range(4)])


def additive_factor_geometry(X, c, s, held, rng, n_perm=100):
    M = condition_means(X, c, s);
    pairs = [(i, j) for i in range(4) for j in range(4)];
    familiar = [p for p in pairs if i_ne(p, held, c, s)]

    def design(ps):
        return np.array([[1] + [int(i == k) for k in range(1, 4)] + [int(j == k) for k in range(1, 4)] for i, j in ps],
                        float)

    F = np.array(familiar);
    H = np.array(sorted(set(zip(c[held].tolist(), s[held].tolist()))));
    Y = np.array([M[i, j] for i, j in F]);
    obs = np.array([M[i, j] for i, j in H])
    coef = np.linalg.lstsq(design(F), Y, rcond=None)[0];
    pred = design(H) @ coef

    def score(P):
        cos = float(
            np.mean([1 - cosine(a, b) if np.linalg.norm(a) * np.linalg.norm(b) > 0 else 0 for a, b in zip(obs, P)]))
        corr = float(np.mean([np.corrcoef(a, b)[0, 1] if np.std(a) * np.std(b) > 0 else 0 for a, b in zip(obs, P)]))
        nrmse = float(np.sqrt(np.mean((obs - P) ** 2)) / (np.std(obs) + 1e-12));
        r2 = float(1 - np.sum((obs - P) ** 2) / (np.sum((obs - obs.mean(0)) ** 2) + 1e-12))
        return np.array([cos, corr, nrmse, r2])

    actual = score(pred);
    null = []
    for _ in range(n_perm):
        shuffled = Y[rng.permutation(len(Y))];
        null.append(score(design(H) @ np.linalg.lstsq(design(F), shuffled, rcond=None)[0]))
    null = np.asarray(null);
    names = ['cosine', 'correlation', 'nrmse', 'r2'];
    out = {}
    for k, name in enumerate(names):
        out['additive_' + name] = float(actual[k]);
        out['additive_' + name + '_null_mean'] = float(null[:, k].mean())
        out['additive_' + name + '_null95'] = float(np.quantile(null[:, k], .95 if name != 'nrmse' else .05))
    return out


def i_ne(pair, held, c, s):
    i, j = pair;
    return not bool(np.any(held & (c == i) & (s == j)))


def variance_partition(X, c, s):
    M = condition_means(X, c, s);
    grand = M.mean((0, 1));
    total = ((M - grand) ** 2).sum((0, 1)) + 1e-12
    color = 4 * ((M.mean(1) - grand) ** 2).sum(0) / total;
    shape = 4 * ((M.mean(0) - grand) ** 2).sum(0) / total;
    interaction = np.clip(1 - color - shape, 0, 1)
    P = np.stack([color, shape, interaction], 1);
    dom = np.argmax(P, 1)
    return {'mean_color_fraction': float(color.mean()), 'mean_shape_fraction': float(shape.mean()),
            'mean_interaction_fraction': float(interaction.mean()),
            'color_dominated_fraction': float(np.mean(dom == 0)), 'shape_dominated_fraction': float(np.mean(dom == 1)),
            'interaction_dominated_fraction': float(np.mean(dom == 2)),
            'per_neuron': P.tolist()}


def subspace_separation(X, c, s):
    M = condition_means(X, c, s);
    C = M.mean(1);
    S = M.mean(0);
    C -= C.mean(0);
    S -= S.mean(0)
    qc = np.linalg.qr(C.T)[0][:, :3];
    qs = np.linalg.qr(S.T)[0][:, :3];
    sv = np.linalg.svd(qc.T @ qs, compute_uv=False)
    return {'color_shape_subspace_overlap': float(np.mean(sv ** 2)), 'principal_angle_cosines': sv.tolist(),
            'color_contrast_energy': float(np.sum(C * C)), 'shape_contrast_energy': float(np.sum(S * S))}


def _semantics(comms, X, c, s):
    out = []
    for k, nodes in enumerate(comms):
        idx = np.array(sorted(nodes));
        z = X[:, idx].mean(1);
        vp = variance_partition(z[:, None], c, s);
        vals = [vp['mean_color_fraction'], vp['mean_shape_fraction'], vp['mean_interaction_fraction']];
        labels = ['color', 'shape', 'conjunction'];
        b = int(np.argmax(vals))
        out.append(
            {'id': k, 'size': len(idx), 'nodes': idx.tolist(), 'color_fraction': vals[0], 'shape_fraction': vals[1],
             'interaction_fraction': vals[2], 'label': labels[b] if vals[b] >= .45 else 'neither'})
    return out


def _modularity_from_matrix(A):
    G = nx.from_numpy_array(A);
    comms = list(nx.community.greedy_modularity_communities(G, weight='weight'));
    q = nx.community.modularity(G, comms, weight='weight') if len(comms) > 1 else 0.
    return G, comms, float(q)


def _directed_swap(mask, rng, nswap):
    edges = np.argwhere(mask);
    aset = {tuple(x) for x in edges.tolist()}
    for _ in range(nswap * 10):
        if nswap <= 0: break
        a, b = edges[rng.integers(len(edges))];
        c, d = edges[rng.integers(len(edges))]
        if len({a, b, c, d}) < 4 or (a, d) in aset or (c, b) in aset: continue
        aset.remove((a, b));
        aset.remove((c, d));
        aset.add((a, d));
        aset.add((c, b));
        edges = np.array(list(aset));
        nswap -= 1
    out = np.zeros_like(mask);
    e = np.array(list(aset));
    out[e[:, 0], e[:, 1]] = True;
    return out


def _strength_fit(mask, out_strength, in_strength, rng, weights):
    A = np.zeros(mask.shape);
    A[mask] = rng.permutation(weights)[:mask.sum()]
    for _ in range(80):
        A *= np.divide(out_strength, A.sum(1), out=np.ones_like(out_strength), where=A.sum(1) > 0)[:, None]
        A *= np.divide(in_strength, A.sum(0), out=np.ones_like(in_strength), where=A.sum(0) > 0)[None, :]
    return A


def structural_communities(i, j, w, n, X, c, s, rng, n_null=100):
    D = np.zeros((n, n));
    D[i, j] = w;
    A = (D + D.T) / 2;
    _, comms, q = _modularity_from_matrix(A)
    # Directed in/out degree is preserved by swaps; iterative row/column scaling
    # approximately preserves directed out/in strength before explicit symmetrization.
    mask = D > 0;
    outs = D.sum(1);
    ins = D.sum(0);
    vals = D[mask];
    null = []
    for _ in range(n_null):
        m = _directed_swap(mask, rng, 3 * len(vals));
        R = _strength_fit(m, outs, ins, rng, vals);
        null.append(_modularity_from_matrix((R + R.T) / 2)[2])
    null = np.asarray(null)
    return {'symmetrization': '(W + W.T) / 2 after directed degree/strength-preserving null generation',
            'n_communities': len(comms), 'modularity': q,
            'null_mean': float(null.mean()), 'null95': float(np.quantile(null, .95)),
            'empirical_p': float((1 + np.sum(null >= q)) / (len(null) + 1)), 'communities': _semantics(comms, X, c, s)}


def functional_communities(X, c, s, rng, n_null=100):
    R = np.corrcoef(condition_means(X, c, s).reshape(16, -1).T);
    R = np.nan_to_num(R);
    np.fill_diagonal(R, 0);
    pos = R[R > 0];
    threshold = np.quantile(pos, .85) if len(pos) else 1;
    A = np.where(R >= threshold, R, 0);
    _, comms, q = _modularity_from_matrix(A)
    null = []
    base = condition_means(X, c, s).reshape(16, -1)
    for _ in range(n_null):
        Z = np.stack([base[rng.permutation(16), k] for k in range(base.shape[1])], 1);
        Q = np.nan_to_num(np.corrcoef(Z.T));
        np.fill_diagonal(Q, 0);
        p = Q[Q > 0];
        th = np.quantile(p, .85) if len(p) else 1;
        null.append(_modularity_from_matrix(np.where(Q >= th, Q, 0))[2])
    null = np.asarray(null)
    return {'construction': 'positive response correlations at the within-network 85th percentile',
            'n_communities': len(comms), 'modularity': q, 'null_mean': float(null.mean()),
            'null95': float(np.quantile(null, .95)), 'empirical_p': float((1 + np.sum(null >= q)) / (len(null) + 1)),
            'communities': _semantics(comms, X, c, s)}
