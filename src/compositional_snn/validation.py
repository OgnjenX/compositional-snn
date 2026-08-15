"""Quantitative mechanism checks used as gates before scientific runs."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
from brian2 import (start_scope, defaultclock, NeuronGroup, Synapses, SpikeGeneratorGroup,
                    SpikeMonitor, StateMonitor, Network, BrianLogger, ms, mV)

BrianLogger.log_level_error()


def recurrent_check():
    start_scope();
    defaultclock.dt = .1 * ms
    E = NeuronGroup(3, 'dv/dt=(-(v+65*mV)+ge)/(10*ms):volt\ndge/dt=-ge/(4*ms):volt', threshold='v>-50*mV',
                    reset='v=-65*mV', method='euler');
    E.v = [-49, -65, -65] * mV
    S = Synapses(E, E, on_pre='ge_post+=8*mV');
    S.connect(i=[0], j=[1]);
    V = StateMonitor(E, 'v', record=[1, 2]);
    Network(E, S, V).run(12 * ms)
    target = float(np.max(V.v[0] / mV));
    control = float(np.max(V.v[1] / mV))
    return {'target_peak_mv': target, 'control_peak_mv': control, 'recurrent_effect_mv': target - control,
            'passed': target - control > .5}


def inhibition_check():
    start_scope();
    defaultclock.dt = .1 * ms
    E = NeuronGroup(2, 'dv/dt=(-(v+65*mV)+18*mV-gi)/(10*ms):volt\ndgi/dt=-gi/(8*ms):volt', threshold='v>-52*mV',
                    reset='v=-65*mV', method='euler');
    E.v = -65 * mV
    times = np.arange(5, 100, 5) * ms;
    I = SpikeGeneratorGroup(1, np.zeros(len(times), int), times);
    S = Synapses(I, E, on_pre='gi_post+=7*mV');
    S.connect(i=[0], j=[1]);
    M = SpikeMonitor(E);
    Network(E, I, S, M).run(100 * ms)
    return {'control_spikes': int(M.count[0]), 'inhibited_spikes': int(M.count[1]),
            'suppression_fraction': float(1 - M.count[1] / M.count[0]), 'passed': bool(M.count[1] < M.count[0])}


def stdp_check():
    start_scope();
    defaultclock.dt = .1 * ms
    pre = SpikeGeneratorGroup(2, [0, 1], [10, 20] * ms);
    post = SpikeGeneratorGroup(2, [0, 1], [20, 10] * ms)
    model = '''w:1\ndapre/dt=-apre/(20*ms):1 (event-driven)\ndapost/dt=-apost/(20*ms):1 (event-driven)'''
    S = Synapses(pre, post, model, on_pre='apre+=.01; w=clip(w+apost,0,1)',
                 on_post='apost+=-.0105; w=clip(w+apre,0,1)');
    S.connect(j='i');
    S.w = .5;
    Network(pre, post, S).run(40 * ms);
    w = np.asarray(S.w)
    return {'causal_delta': float(w[0] - .5), 'anticausal_delta': float(w[1] - .5),
            'passed': bool(w[0] > .5 and w[1] < .5)}


def ordinary_run_check():
    from .model import BrianSNN
    from .run import train
    cfg = json.loads(Path('configs/experiment1.json').read_text());
    cfg.update(n_exc=48, n_inh=12, train_presentations=48)
    net = BrianSNN(cfg, 991, plastic=True);
    checkpoints, rates, pathological = train(net, cfg, np.random.default_rng(991), True)
    threshold_mean = float(np.mean(net.E.theta / mV))
    passed = (not pathological and np.all(np.isfinite(rates)) and rates.mean() > 0 and rates.max() < 300
              and np.std(rates[-1]) > 0 and threshold_mean > cfg['threshold_mv'])
    return {'quarter_rate_means_hz': [float(x.mean()) for x in rates], 'final_rate_std_hz': float(rates[-1].std()),
            'final_input_boundary_fraction': checkpoints[-1]['input_boundary_fraction'],
            'final_recurrent_boundary_fraction': checkpoints[-1]['recurrent_boundary_fraction'],
            'mean_final_threshold_mv': threshold_mean, 'pathological': pathological, 'passed': bool(passed)}


def mechanism_report():
    checks = {'recurrent_excitation': recurrent_check(), 'inhibitory_suppression': inhibition_check(),
              'bidirectional_stdp': stdp_check(), 'ordinary_run': ordinary_run_check()}
    return {'passed': all(x['passed'] for x in checks.values()), 'checks': checks}


def main():
    import brian2
    p = argparse.ArgumentParser();
    p.add_argument('--out', required=True);
    a = p.parse_args();
    report = mechanism_report()
    report.update(python=sys.version, brian2=brian2.__version__, platform=platform.platform(),
                  command='uv run python -m compositional_snn.run')
    Path(a.out).write_text(json.dumps(report, indent=2))
    if not report['passed']: raise SystemExit('mechanism validation failed')


if __name__ == '__main__': main()
