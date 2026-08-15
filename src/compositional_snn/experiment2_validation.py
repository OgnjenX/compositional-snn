"""Outcome-blind mechanism calibration gates for Experiment 2."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from brian2 import start_scope, defaultclock, SpikeGeneratorGroup, Synapses, Network, ms, mV

from .experiment2_model import FactorialSNN
from .experiment2_run import train
from .validation import recurrent_check, inhibition_check, stdp_check


def competition_check():
    cfg = json.loads(Path('configs/experiment2.json').read_text());
    cfg.update(n_exc=32, n_inh=8)
    net = FactorialSNN(cfg, 8801, competition=True, inhibitory_plasticity=False);
    j = np.asarray(net.Sx.j);
    w0 = np.asarray(net.Sx.w / mV).copy();
    factors = np.where(np.arange(len(w0)) % 2, 1.7, .25);
    net.Sx.w = np.clip(w0 * factors, 0, cfg['wmax_in_mv']) * mV

    def error(): return float(np.mean(np.abs(np.bincount(j, weights=np.asarray(net.Sx.w / mV), minlength=cfg[
        'n_exc']) - net.input_budget) / net.input_budget))

    before = error();
    distorted = np.asarray(net.Sx.w / mV).copy()
    for _ in range(40): net.apply_competition()
    after = error();
    change = np.asarray(net.Sx.w / mV) - distorted
    return {'resource_error_before': before, 'resource_error_after': after,
            'weights_increased_fraction': float(np.mean(change > 0)),
            'weights_decreased_fraction': float(np.mean(change < 0)),
            'passed': bool(after < .02 and after < before / 5 and np.any(change > 0) and np.any(change < 0))}


def inhibitory_stdp_check():
    start_scope();
    defaultclock.dt = .1 * ms
    pre = SpikeGeneratorGroup(2, [0, 1], [10, 10] * ms);
    post = SpikeGeneratorGroup(2, [0], [20] * ms)
    model = '''w:volt\ndapre/dt=-apre/(20*ms):1 (event-driven)\ndapost/dt=-apost/(20*ms):1 (event-driven)'''
    S = Synapses(pre, post, model, on_pre='apre+=1; w=clip(w+.002*mV*(apost-.24),.1*mV,5*mV)',
                 on_post='apost+=1; w=clip(w+.002*mV*apre,.1*mV,5*mV)');
    S.connect(j='i');
    S.w = 2.2 * mV;
    Network(pre, post, S).run(40 * ms);
    w = np.asarray(S.w / mV)
    return {'paired_delta_mv': float(w[0] - 2.2), 'pre_only_delta_mv': float(w[1] - 2.2),
            'passed': bool(w[0] > 2.2 and w[1] < 2.2)}


def condition_health_checks():
    cfg = json.loads(Path('configs/experiment2.json').read_text());
    cfg.update(train_presentations=48, graph_nulls=5, permutations=5);
    out = {}
    for q, (name, flags) in enumerate(cfg['conditions'].items()):
        net = FactorialSNN(cfg, 9100, **flags);
        cps, rates, arrays, health = train(net, cfg, np.random.default_rng(10100));
        out[name] = {'health': health, 'final_weights': cps[-1], 'quarter_rate_means': [float(x.mean()) for x in rates],
                     'passed': not health['unhealthy']}
    return out


def mechanism_report():
    checks = {'recurrent_excitation': recurrent_check(), 'fixed_inhibitory_suppression': inhibition_check(),
              'excitatory_bidirectional_stdp': stdp_check(),
              'heterosynaptic_competition': competition_check(), 'inhibitory_stdp': inhibitory_stdp_check()}
    health = condition_health_checks();
    return {'passed': all(x['passed'] for x in checks.values()) and all(x['passed'] for x in health.values()),
            'checks': checks, 'condition_health': health}
