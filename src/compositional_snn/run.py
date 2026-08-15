"""Run the validated protocol and write complete, reproducible artifacts."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .analysis import cross_condition, held_out, geometry, community_analysis, ci95, _probe
from .model import BrianSNN
from .world import rates, all_conditions


def present(net, c, s, rng, cfg, duration, blank):
    before = np.asarray(net.spE.count).copy();
    net.set_rates(rates(c, s, rng, cfg['peak_hz'], cfg['background_hz']));
    net.run(duration)
    feat = np.asarray(net.spE.count) - before;
    net.set_rates(np.zeros(768));
    net.run(blank);
    return feat.astype(float)


def evaluate(net, cfg, rng, repeats=None, silenced=None):
    net.freeze();
    net.silence(silenced) if silenced is not None else net.unsilence();
    reps = repeats or cfg['test_repeats']
    rows = [];
    cs = [];
    ss = [];
    hs = [];
    rr = [];
    heldset = {tuple(x) for x in cfg['held_out']}
    order = [(c, s, r) for r in range(reps) for c, s in all_conditions()];
    rng.shuffle(order)
    for c, s, r in order:
        net.reset_state();
        rows.append(present(net, c, s, rng, cfg, cfg['test_ms'], cfg['test_blank_ms']))
        cs.append(c);
        ss.append(s);
        hs.append((c, s) in heldset);
        rr.append(r)
    return np.asarray(rows), np.asarray(cs), np.asarray(ss), np.asarray(hs), np.asarray(rr)


def saturation(weights, wmax):
    return float(np.mean((weights <= .01 * wmax) | (weights >= .99 * wmax)))


def train(net, cfg, rng, plastic):
    familiar = [z for z in all_conditions() if list(z) not in cfg['held_out']];
    n = cfg['train_presentations'];
    cuts = {0, n // 4, n // 2, 3 * n // 4, n}
    checkpoints = [];
    rate_quarters = [];
    last_counts = np.asarray(net.spE.count).copy();
    last_i = 0

    def snap(frac):
        wx, wr = net.weights();
        checkpoints.append({'fraction': frac, 'input_weights': wx, 'recurrent_weights': wr,
                            'input_boundary_fraction': saturation(wx, cfg['wmax_in_mv']),
                            'recurrent_boundary_fraction': saturation(wr, cfg['wmax_rec_mv'])})

    snap(0.)
    for i in range(1, n + 1):
        c, s = familiar[int(rng.integers(len(familiar)))];
        net.reset_state();
        present(net, c, s, rng, cfg, cfg['presentation_ms'], cfg['blank_ms'])
        if i in cuts:
            now = np.asarray(net.spE.count).copy();
            elapsed = (i - last_i) * (cfg['presentation_ms'] + cfg['blank_ms']) / 1000
            rate_quarters.append(((now - last_counts) / elapsed).astype(float));
            last_counts = now;
            last_i = i;
            snap(i / n)
    pathological = any(
        max(x['input_boundary_fraction'], x['recurrent_boundary_fraction']) >= cfg['saturation_abort_fraction'] for x in
        checkpoints[1:])
    return checkpoints, np.asarray(rate_quarters), pathological


def metrics_for(X, c, s, h, r, edges, weights, rng, cfg):
    d = {};
    d.update(cross_condition(X, c, s, h, rng, cfg['permutations']));
    d.update(held_out(X, c, s, h, rng, cfg['permutations']));
    d.update(geometry(X, c, s, h, rng))
    # Community semantics use only the first half of trials; downstream lesion
    # decisions therefore remain independent of the second-half outcome subset.
    analysis = r < cfg['test_repeats'] // 2;
    comm = community_analysis(edges, weights, X[analysis], c[analysis], s[analysis]);
    d['community'] = comm
    d['mean_test_rate_hz'] = float(X.mean() / (cfg['test_ms'] / 1000));
    return d


def maybe_lesion(net, comm, base_metrics, X, c, s, h, r, cfg, rng):
    results = {}
    # A partition is not a causal target unless its modularity exceeds the
    # degree-preserving, weight-shuffled graph null.
    if comm.get('modularity_empirical_p', 1.0) >= .05:
        return {'status': 'not_run_no_significant_community'}
    outcome = r >= cfg['test_repeats'] // 2
    for factor, other in [('color', 'shape'), ('shape', 'color')]:
        targets = [x for x in comm['communities'] if x['label'] == factor]
        if not targets or base_metrics[factor + '_cross'] <= base_metrics[factor + '_perm95'] + .05: continue
        target = max(targets, key=lambda x: x['size']);
        nodes = np.array(target['nodes']);
        XL, cl, sl, hl, _ = evaluate(net, cfg, rng, repeats=4, silenced=nodes)
        y = {'color': c, 'shape': s};
        yl = {'color': cl, 'shape': sl};
        tr = outcome & (~h)
        actual = {f: _probe(X[tr], y[f][tr], XL[hl], yl[f][hl]) for f in [factor, other]};
        random = []
        for _ in range(5):
            rn = rng.choice(cfg['n_exc'], len(nodes), replace=False);
            XR, cr, sr, hr, _ = evaluate(net, cfg, rng, repeats=4, silenced=rn)
            yr = {'color': cr, 'shape': sr};
            random.append({f: _probe(X[tr], y[f][tr], XR[hr], yr[f][hr]) for f in [factor, other]})
        results[factor] = {'community_id': target['id'], 'size': len(nodes), 'lesion': actual,
                           'random_lesion_mean': {f: float(np.mean([x[f] for x in random])) for f in [factor, other]}}
    net.unsilence();
    return results


def run_one(cfg, seed, condition, out):
    train_rng = np.random.default_rng(seed + 1000);
    eval_rng = np.random.default_rng(seed + 2000);
    net = BrianSNN(cfg, seed, plastic=condition == 'plastic')
    checkpoints = [];
    qrates = np.empty((0, cfg['n_exc']));
    pathological = False
    if condition != 'random': checkpoints, qrates, pathological = train(net, cfg, train_rng, condition == 'plastic')
    if pathological: return {'seed': seed, 'condition': condition, 'status': 'pathological'}, None
    X, c, s, h, r = evaluate(net, cfg, eval_rng);
    ei, ej, ew = net.recurrent_edges();
    met = metrics_for(X, c, s, h, r, (ei, ej), ew, eval_rng, cfg)
    met.update(seed=seed, condition=condition, status='valid', lesions={})
    if condition == 'plastic': met['lesions'] = maybe_lesion(net, met['community'], met, X, c, s, h, r, cfg, eval_rng)
    np.savez_compressed(out / 'raw' / f'{condition}_seed{seed}.npz', X=X, color=c, shape=s, held_out=h, repeat=r,
                        recurrent_i=ei, recurrent_j=ej, recurrent_w=ew, input_w=net.weights()[0], quarter_rates=qrates,
                        checkpoint_input=np.stack(
                            [x['input_weights'] for x in checkpoints]) if checkpoints else np.empty((0, 0)),
                        checkpoint_recurrent=np.stack(
                            [x['recurrent_weights'] for x in checkpoints]) if checkpoints else np.empty((0, 0)))
    met['weight_checkpoints'] = [{k: v for k, v in x.items() if not k.endswith('weights')} for x in checkpoints]
    met['quarter_rate_mean'] = [float(x.mean()) for x in qrates];
    met['quarter_rate_std'] = [float(x.std()) for x in qrates]
    return met, (X, c, s, h)


def summarize(records):
    scalar = ['color_cross', 'shape_cross', 'held_color', 'held_shape', 'recombination_cosine', 'mean_test_rate_hz']
    out = {}
    for condition in ['random', 'static', 'plastic']:
        rr = [r for r in records if r['condition'] == condition and r['status'] == 'valid'];
        out[condition] = {}
        for k in scalar: out[condition][k] = {'values': [x[k] for x in rr], 'mean': float(np.mean([x[k] for x in rr])),
                                              'ci95': ci95([x[k] for x in rr])}
    return out


def plot_summary(records, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4));
    conds = ['random', 'static', 'plastic'];
    colors = ['#777', '#d58b28', '#2476b8']
    for j, k in enumerate(['color_cross', 'shape_cross', 'held_color', 'held_shape']):
        x = j + np.array([-.22, 0, .22]);
        for xx, cond, col in zip(x, conds, colors):
            vals = [r[k] for r in records if r['condition'] == cond and r['status'] == 'valid'];
            ax[0].scatter([xx] * len(vals), vals, color=col, s=22);
            ax[0].plot([xx - .06, xx + .06], [np.mean(vals)] * 2, color=col, lw=3)
    ax[0].set_xticks(range(4), ['color cross', 'shape cross', 'held color', 'held shape'], rotation=20);
    ax[0].set_ylabel('accuracy');
    ax[0].set_ylim(0, 1)
    ax[0].set_title('Frozen population probes')
    ax[0].legend(handles=[Line2D([0], [0], marker='o', color='none', markerfacecolor=col, label=label)
                          for col, label in zip(colors, ['random', 'static exposure', 'STDP + homeostasis'])],
                 frameon=False, loc='lower left')
    pr = [r for r in records if r['condition'] == 'plastic' and r['status'] == 'valid']
    for r in pr: ax[1].plot([.25, .5, .75, 1], r['quarter_rate_mean'], alpha=.6)
    ax[1].set(xlabel='training fraction', ylabel='E firing rate (Hz)', title='Homeostatic activity by seed')
    fig.tight_layout();
    fig.savefig(out / 'figures' / 'summary.png', dpi=180);
    plt.close(fig)


def main():
    p = argparse.ArgumentParser();
    p.add_argument('--config', default='configs/experiment1.json');
    p.add_argument('--out', default='results/experiment1');
    p.add_argument('--skip-gates', action='store_true');
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text());
    out = Path(a.out);
    (out / 'raw').mkdir(parents=True, exist_ok=True);
    (out / 'figures').mkdir(exist_ok=True)
    if not a.skip_gates:
        import pytest;
        code = pytest.main(['-q', 'tests/test_mechanisms.py']);
        if code: raise SystemExit('Mechanism gates failed; five-seed experiment was not run.')
        import brian2
        from .validation import mechanism_report
        gates = mechanism_report();
        gates.update(python=sys.version, brian2=brian2.__version__, platform=platform.platform(),
                     command='uv run python -m compositional_snn.run')
        (out / 'mechanism_gates.json').write_text(json.dumps(gates, indent=2))
    records = []
    for condition in ['random', 'static', 'plastic']:
        for seed in cfg['seeds']:
            print(f'{condition} seed {seed}', flush=True);
            m, _ = run_one(cfg, seed, condition, out);
            records.append(m)
            if m['status'] != 'valid': raise SystemExit(f'Pathological model: {condition} seed {seed}')
    (out / 'metrics.json').write_text(json.dumps(records, indent=2));
    (out / 'summary.json').write_text(json.dumps(summarize(records), indent=2));
    plot_summary(records, out)


if __name__ == '__main__': main()
