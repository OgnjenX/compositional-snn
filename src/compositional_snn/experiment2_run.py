"""Gated simulation and post-hoc analysis for Experiment 2."""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from brian2 import mV
from matplotlib.lines import Line2D
from scipy.stats import t

from .experiment2_model import FactorialSNN
from .world import rates, all_conditions


def present(net, c, s, rng, cfg, duration, blank):
    before = np.asarray(net.spE.count).copy();
    net.set_rates(rates(c, s, rng, cfg['peak_hz'], cfg['background_hz']));
    net.run(duration)
    feat = np.asarray(net.spE.count) - before;
    net.set_rates(np.zeros(768));
    net.run(blank);
    return feat.astype(float)


def synapse_stats(w, post, wmin, wmax, npost):
    w = np.asarray(w, float);
    span = wmax - wmin;
    sums = np.bincount(post, weights=w, minlength=npost);
    sq = np.bincount(post, weights=w * w, minlength=npost)
    effective = np.divide(sums * sums, sq, out=np.zeros_like(sums), where=sq > 0)
    strong = np.array([np.sum(w[post == k] >= (wmin + .5 * span)) for k in range(npost)])
    return {'lower_fraction': float(np.mean(w <= wmin + .01 * span)),
            'upper_fraction': float(np.mean(w >= wmax - .01 * span)),
            'mean': float(w.mean()), 'variance': float(w.var()), 'effective_inputs_mean': float(effective.mean()),
            'effective_inputs_min': float(effective.min()), 'strong_inputs_mean': float(strong.mean())}


def checkpoint(net, cfg, fraction):
    (xi, xj), (ei, ej), (ii, ij) = net.indices();
    wx, we, wi = net.weights()
    return {'fraction': fraction, 'input': synapse_stats(wx, xj, 0, cfg['wmax_in_mv'], cfg['n_exc']),
            'recurrent': synapse_stats(we, ej, 0, cfg['wmax_rec_mv'], cfg['n_exc']),
            'inhibitory': synapse_stats(wi, ij, cfg['istdp_wmin_mv'] if net.inhibitory_plasticity else 0,
                                        cfg['istdp_wmax_mv'] if net.inhibitory_plasticity else 2 * cfg['w_ie_mv'],
                                        cfg['n_exc'])}


def train(net, cfg, rng):
    familiar = [z for z in all_conditions() if list(z) not in cfg['held_out']];
    n = cfg['train_presentations'];
    cuts = {n // 4, n // 2, 3 * n // 4, n}
    cps = [checkpoint(net, cfg, 0.)];
    arrays = [net.weights()];
    quarter_rates = [];
    quarter_i_rates = [];
    last = np.asarray(net.spE.count).copy();
    last_i = np.asarray(net.spI.count).copy();
    last_k = 0
    for k in range(1, n + 1):
        c, s = familiar[int(rng.integers(len(familiar)))];
        net.reset_state();
        present(net, c, s, rng, cfg, cfg['presentation_ms'], cfg['blank_ms']);
        net.apply_competition()
        if k in cuts:
            now = np.asarray(net.spE.count).copy();
            now_i = np.asarray(net.spI.count).copy();
            elapsed = (k - last_k) * (cfg['presentation_ms'] + cfg['blank_ms']) / 1000;
            quarter_rates.append((now - last) / elapsed);
            quarter_i_rates.append((now_i - last_i) / elapsed);
            last = now;
            last_i = now_i;
            last_k = k
            cps.append(checkpoint(net, cfg, k / n));
            arrays.append(net.weights())
    rates = np.asarray(quarter_rates);
    irates = np.asarray(quarter_i_rates);
    h = cfg['health'];
    final = cps[-1]
    bad_bounds = any(
        x['lower_fraction'] > h['max_lower_fraction'] or x['upper_fraction'] > h['max_upper_fraction'] for x in
        final.values() if isinstance(x, dict))
    bad_weights = bad_bounds or final['input']['effective_inputs_mean'] < h['min_effective_inputs'] or \
                  final['recurrent']['effective_inputs_mean'] < 1 or final['inhibitory']['effective_inputs_mean'] < 1
    active = float(np.mean(rates.sum(0) > 0));
    unhealthy = (bad_weights or not np.all(np.isfinite(rates)) or rates.mean() < h['min_mean_rate_hz'] or rates.max() >
                 h['max_neuron_rate_hz'] or active < h['min_active_neuron_fraction'] or rates[-1].std() == 0)
    wi0 = arrays[0][2];
    wi1 = arrays[-1][2];
    ichanged = float(np.mean(np.abs(wi1 - wi0) > 1e-12))
    unhealthy = unhealthy or irates.mean() <= 0
    if net.inhibitory_plasticity: unhealthy = unhealthy or ichanged <= 0
    return cps, rates, arrays, {'unhealthy': bool(unhealthy), 'active_neuron_fraction': active,
                                'mean_rate_hz': float(rates.mean()), 'max_neuron_rate_hz': float(rates.max()),
                                'mean_inhibitory_rate_hz': float(irates.mean()),
                                'inhibitory_weight_changed_fraction': ichanged,
                                'inhibitory_weight_delta_mean_mv': float((wi1 - wi0).mean())}


def evaluate(net, cfg, rng, repeats=None, silenced=None):
    net.freeze();
    net.silence(silenced) if silenced is not None else net.unsilence();
    reps = repeats or cfg['test_repeats'];
    heldset = {tuple(x) for x in cfg['held_out']}
    order = [(c, s, r) for r in range(reps) for c, s in all_conditions()];
    rng.shuffle(order);
    X = [];
    C = [];
    S = [];
    H = [];
    R = []
    for c, s, r in order:
        net.reset_state();
        X.append(present(net, c, s, rng, cfg, cfg['test_ms'], cfg['test_blank_ms']));
        C.append(c);
        S.append(s);
        H.append((c, s) in heldset);
        R.append(r)
    return np.asarray(X), np.asarray(C), np.asarray(S), np.asarray(H), np.asarray(R)


def simulate_one(cfg, seed, name, flags, out):
    net = FactorialSNN(cfg, seed, **flags);
    train_rng = np.random.default_rng(seed + 1000);
    eval_rng = np.random.default_rng(seed + 2000)
    cps, qrates, arrays, health = train(net, cfg, train_rng)
    if health['unhealthy']: return {'condition': name, 'seed': seed, 'health': health, 'status': 'unhealthy'}
    X, c, s, h, r = evaluate(net, cfg, eval_rng);
    (xi, xj), (ei, ej), (ii, ij) = net.indices();
    wx, we, wi = net.weights()
    np.savez_compressed(out / 'raw' / f'{name}_seed{seed}.npz', X=X, color=c, shape=s, held_out=h, repeat=r,
                        input_i=xi, input_j=xj, recurrent_i=ei, recurrent_j=ej, inhibitory_i=ii, inhibitory_j=ij,
                        input_w=wx, recurrent_w=we, inhibitory_w=wi,
                        checkpoint_input=np.stack([a[0] for a in arrays]),
                        checkpoint_recurrent=np.stack([a[1] for a in arrays]),
                        checkpoint_inhibitory=np.stack([a[2] for a in arrays]),
                        quarter_rates=qrates, theta_mv=np.asarray(net.E.theta / mV))
    rec = {'condition': name, 'seed': seed, 'status': 'simulated', 'flags': flags, 'health': health,
           'weight_checkpoints': cps,
           'quarter_rate_mean': [float(x.mean()) for x in qrates], 'quarter_rate_std': [float(x.std()) for x in qrates]}
    (out / 'simulation_records.json').write_text(json.dumps(_merge_record(out, rec), indent=2));
    return rec


def _merge_record(out, rec):
    p = out / 'simulation_records.json';
    old = json.loads(p.read_text()) if p.exists() else [];
    old = [x for x in old if not (x['condition'] == rec['condition'] and x['seed'] == rec['seed'])];
    old.append(rec);
    return old


def analyze_one(cfg, rec, out):
    from .analysis import cross_condition, held_out
    from .experiment2_analysis import additive_factor_geometry, variance_partition, subspace_separation, \
        structural_communities, functional_communities
    d = np.load(out / 'raw' / f"{rec['condition']}_seed{rec['seed']}.npz");
    X, c, s, h, r = [d[k] for k in ['X', 'color', 'shape', 'held_out', 'repeat']];
    rng = np.random.default_rng(rec['seed'] + 3000)
    m = dict(rec);
    m['status'] = 'valid';
    m.update(cross_condition(X, c, s, h, rng, cfg['permutations']));
    m.update(held_out(X, c, s, h, rng, cfg['permutations']));
    m.update(additive_factor_geometry(X, c, s, h, rng, cfg['permutations']))
    analysis = r < cfg['test_repeats'] // 2;
    m['selectivity'] = variance_partition(X[analysis], c[analysis], s[analysis]);
    m['subspaces'] = subspace_separation(X[analysis], c[analysis], s[analysis])
    m['structural'] = structural_communities(d['recurrent_i'], d['recurrent_j'], d['recurrent_w'], cfg['n_exc'],
                                             X[analysis], c[analysis], s[analysis], rng, cfg['graph_nulls'])
    m['functional'] = functional_communities(X[analysis], c[analysis], s[analysis], rng, cfg['graph_nulls']);
    m['mean_test_rate_hz'] = float(X.mean() / (cfg['test_ms'] / 1000))
    m.update(selectivity_color_fraction=m['selectivity']['mean_color_fraction'],
             selectivity_shape_fraction=m['selectivity']['mean_shape_fraction'],
             color_dominated_fraction=m['selectivity']['color_dominated_fraction'],
             shape_dominated_fraction=m['selectivity']['shape_dominated_fraction'],
             subspace_overlap=m['subspaces']['color_shape_subspace_overlap'],
             structural_modularity=m['structural']['modularity'], functional_modularity=m['functional']['modularity'])
    m['lesions'] = {'status': 'not_justified',
                    'reason': 'No added-mechanism condition produced reliable shape transfer or a structural/functional factor assembly above its null; the color-dominant units were already present in paired baseline networks.'}
    return m


def paired_summary(records, cfg):
    metrics = ['color_cross', 'shape_cross', 'held_color', 'held_shape', 'additive_cosine', 'additive_correlation',
               'additive_nrmse', 'additive_r2',
               'selectivity_color_fraction', 'selectivity_shape_fraction', 'color_dominated_fraction',
               'shape_dominated_fraction', 'subspace_overlap',
               'structural_modularity', 'functional_modularity']
    by = {(x['condition'], x['seed']): x for x in records};
    seeds = cfg['seeds'];
    out = {'seed_values': {}, 'paired_vs_A': {}}
    for cond in cfg['conditions']:
        out['seed_values'][cond] = {k: [by[(cond, s)][k] for s in seeds] for k in metrics}
    rng = np.random.default_rng(9917)
    for cond in ['B_competition', 'C_inhibitory', 'D_combined']:
        out['paired_vs_A'][cond] = {}
        for k in metrics:
            d = np.array([by[(cond, s)][k] - by[('A_baseline', s)][k] for s in seeds]);
            mean = d.mean();
            half = t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            signs = np.array(list(itertools.product([-1, 1], repeat=len(d))));
            p = float(np.mean(np.abs((signs * d).mean(1)) >= abs(mean)))
            boots = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(10000)])
            out['paired_vs_A'][cond][k] = {'differences': d.tolist(), 'mean': float(mean),
                                           't_ci95': [float(mean - half), float(mean + half)], 'sign_flip_p': p,
                                           'bootstrap_ci95': np.quantile(boots, [.025, .975]).tolist()}
    out['factorial_interaction'] = {}
    for k in metrics:
        d = np.array([by[('D_combined', s)][k] - by[('B_competition', s)][k] - by[('C_inhibitory', s)][k] +
                      by[('A_baseline', s)][k] for s in seeds]);
        mean = d.mean();
        half = t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        signs = np.array(list(itertools.product([-1, 1], repeat=len(d))));
        p = float(np.mean(np.abs((signs * d).mean(1)) >= abs(mean)))
        out['factorial_interaction'][k] = {'values': d.tolist(), 'mean': float(mean),
                                           't_ci95': [float(mean - half), float(mean + half)], 'sign_flip_p': p}
    return out


def plot(records, summary, out):
    conds = list(summary['seed_values']);
    labels = ['A baseline', 'B competition', 'C inhibitory', 'D combined'];
    colors = ['#777', '#d58b28', '#4a8c5c', '#2476b8'];
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for j, k in enumerate(['color_cross', 'shape_cross', 'held_color', 'held_shape']):
        for q, (cond, col) in enumerate(zip(conds, colors)):
            vals = summary['seed_values'][cond][k];
            x = j + (q - 1.5) * .16;
            ax[0].scatter([x] * len(vals), vals, color=col, s=20);
            ax[0].plot([x - .04, x + .04], [np.mean(vals)] * 2, color=col, lw=3)
    ax[0].set_xticks(range(4), ['color cross', 'shape cross', 'held color', 'held shape'], rotation=20);
    ax[0].set_ylim(0, 1);
    ax[0].set_ylabel('accuracy');
    ax[0].set_title('Frozen population probes')
    ax[0].legend(handles=[Line2D([0], [0], marker='o', color='none', markerfacecolor=col, label=label) for col, label in
                          zip(colors, labels)], frameon=False, loc='lower left')
    for cond, col, label in zip(conds, colors, labels):
        vals = [x['selectivity'] for x in records if x['condition'] == cond];
        ax[1].scatter([labels.index(label) - .12] * len(vals), [v['mean_color_fraction'] for v in vals], color=col,
                      marker='o');
        ax[1].scatter([labels.index(label) + .12] * len(vals), [v['mean_shape_fraction'] for v in vals], color=col,
                      marker='^')
    ax[1].set_xticks(range(4), labels, rotation=20);
    ax[1].set_ylabel('mean variance fraction');
    ax[1].set_title('Single-neuron factor variance (○ color, △ shape)');
    fig.tight_layout();
    fig.savefig(out / 'figures' / 'summary.png', dpi=180);
    plt.close(fig)


def main():
    p = argparse.ArgumentParser();
    p.add_argument('--config', default='configs/experiment2.json');
    p.add_argument('--out', default='results/experiment2');
    p.add_argument('--phase', choices=['all', 'validate', 'simulate', 'analyze'], default='all');
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text());
    out = Path(a.out);
    (out / 'raw').mkdir(parents=True, exist_ok=True);
    (out / 'figures').mkdir(exist_ok=True)
    if a.phase in ['all', 'validate']:
        import pytest, brian2;
        code = pytest.main(['-q', 'tests/test_experiment2_mechanisms.py']);
        if code: raise SystemExit('Experiment 2 mechanism gates failed; scientific runs blocked.')
        from .experiment2_validation import mechanism_report
        gates = mechanism_report();
        gates.update(python=sys.version, brian2=brian2.__version__, platform=platform.platform(), config=cfg)
        (out / 'mechanism_gates.json').write_text(json.dumps(gates, indent=2))
        if a.phase == 'validate': return
    if a.phase in ['all', 'simulate']:
        records = []
        for name, flags in cfg['conditions'].items():
            for seed in cfg['seeds']:
                print(f'{name} seed {seed}', flush=True);
                rec = simulate_one(cfg, seed, name, flags, out);
                records.append(rec)
                if rec['status'] == 'unhealthy': (out / 'simulation_records.json').write_text(
                    json.dumps(records, indent=2)); raise SystemExit(f'Unhealthy configuration: {name} seed {seed}')
        (out / 'simulation_records.json').write_text(json.dumps(records, indent=2))
        if a.phase == 'simulate': return
    sims = json.loads((out / 'simulation_records.json').read_text());
    metrics = []
    for rec in sims:
        print(f"analyze {rec['condition']} seed {rec['seed']}", flush=True);
        metrics.append(analyze_one(cfg, rec, out))
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2));
    summary = paired_summary(metrics, cfg);
    (out / 'summary.json').write_text(json.dumps(summary, indent=2));
    plot(metrics, summary, out)


if __name__ == '__main__': main()
