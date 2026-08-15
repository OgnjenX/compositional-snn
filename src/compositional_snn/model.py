"""Brian2 recurrent E/I SNN with local STDP and intrinsic homeostasis."""
from __future__ import annotations

import numpy as np
from brian2 import (NeuronGroup, PoissonGroup, Synapses, SpikeMonitor, Network, BrianLogger, ms, mV, Hz,
                    seed as brian_seed, defaultclock)

BrianLogger.log_level_error()


class BrianSNN:
    def __init__(self, cfg: dict, seed: int, plastic: bool = True, monitors: bool = True):
        brian_seed(seed);
        np.random.seed(seed);
        defaultclock.dt = cfg.get('dt_ms', .5) * ms
        self.cfg = cfg;
        self.rng = np.random.default_rng(seed);
        nE = cfg['n_exc'];
        nI = cfg['n_inh'];
        nX = 16 * 16 * 3
        self.X = PoissonGroup(nX, rates=np.zeros(nX) * Hz, name='pixels')
        eqE = '''
        dv/dt = (-(v-vrest) + ge - gi)/tau_m : volt (unless refractory)
        dge/dt = -ge/tau_e : volt
        dgi/dt = -gi/tau_i : volt
        dtheta/dt = homeo*(theta0-theta)/tau_homeo : volt
        enabled : 1
        homeo : 1
        vrest : volt (constant)
        theta0 : volt (constant)
        '''
        self.E = NeuronGroup(nE, eqE, threshold='v>theta and enabled>0.5', reset='v=vreset; theta+=homeo*theta_jump',
                             refractory=3 * ms, method='euler',
                             namespace=dict(tau_m=20 * ms, tau_e=5 * ms, tau_i=10 * ms,
                                            tau_homeo=cfg['homeo_tau_ms'] * ms, vreset=-65 * mV,
                                            theta_jump=cfg['theta_jump_mv'] * mV), name='E')
        self.E.v = -65 * mV;
        self.E.vrest = -65 * mV;
        self.E.theta0 = cfg['threshold_mv'] * mV;
        self.E.theta = self.E.theta0;
        self.E.enabled = 1;
        self.E.homeo = int(plastic)
        eqI = '''dv/dt = (-(v+65*mV)+ge)/10/ms : volt (unless refractory)
               dge/dt=-ge/5/ms : volt'''
        self.I = NeuronGroup(nI, eqI, threshold='v>-52*mV', reset='v=-65*mV', refractory=2 * ms, method='euler',
                             name='I');
        self.I.v = -65 * mV
        stdp = '''w:volt
                dApre/dt=-Apre/taupre:volt (event-driven)
                dApost/dt=-Apost/taupost:volt (event-driven)
                plastic:1 (shared)'''
        onpre = 'ge_post += w; Apre += apre; w=clip(w+plastic*Apost,0*mV,wmax)'
        onpost = 'Apost += apost; w=clip(w+plastic*Apre,0*mV,wmax)'
        ns = dict(taupre=20 * ms, taupost=20 * ms, apre=cfg['a_plus_mv'] * mV,
                  apost=-cfg['a_plus_mv'] * cfg['ltd_ratio'] * mV, wmax=cfg['wmax_in_mv'] * mV)
        self.Sx = Synapses(self.X, self.E, stdp, on_pre=onpre, on_post=onpost, namespace=ns, name='X_E');
        self.Sx.connect(p=cfg['p_input'])
        self.Sx.w = 'rand()*wmax*.45';
        self.Sx.plastic = int(plastic)
        ns2 = dict(taupre=20 * ms, taupost=20 * ms, apre=cfg['a_plus_rec_mv'] * mV,
                   apost=-cfg['a_plus_rec_mv'] * cfg['ltd_ratio'] * mV, wmax=cfg['wmax_rec_mv'] * mV)
        self.See = Synapses(self.E, self.E, stdp, on_pre=onpre, on_post=onpost, namespace=ns2, name='E_E');
        self.See.connect(condition='i!=j', p=cfg['p_ee'])
        self.See.w = 'rand()*wmax*.35';
        self.See.plastic = int(plastic)
        self.Sei = Synapses(self.E, self.I, 'w:volt', on_pre='ge_post+=w', name='E_I');
        self.Sei.connect(p=cfg['p_ei']);
        self.Sei.w = cfg['w_ei_mv'] * mV
        self.Sie = Synapses(self.I, self.E, 'w:volt', on_pre='gi_post+=w', name='I_E');
        self.Sie.connect(p=cfg['p_ie']);
        self.Sie.w = cfg['w_ie_mv'] * mV
        self.spE = SpikeMonitor(self.E, name='spE') if monitors else None;
        self.spI = SpikeMonitor(self.I, name='spI') if monitors else None
        objs = [self.X, self.E, self.I, self.Sx, self.See, self.Sei, self.Sie] + (
            [self.spE, self.spI] if monitors else [])
        self.net = Network(*objs)

    def set_rates(self, r): self.X.rates = np.asarray(r) * Hz

    def run(self, duration_ms): self.net.run(duration_ms * ms)

    def freeze(self): self.Sx.plastic = 0; self.See.plastic = 0; self.E.homeo = 0

    def enable_plasticity(self, yes=True): self.Sx.plastic = int(yes); self.See.plastic = int(yes); self.E.homeo = int(
        yes)

    def weights(self): return np.asarray(self.Sx.w / mV).copy(), np.asarray(self.See.w / mV).copy()

    def recurrent_edges(self): return np.asarray(self.See.i), np.asarray(self.See.j), np.asarray(self.See.w / mV)

    def reset_state(
            self): self.E.v = -65 * mV; self.E.ge = 0 * mV; self.E.gi = 0 * mV; self.I.v = -65 * mV; self.I.ge = 0 * mV

    def silence(self, indices): self.E.enabled = 1; self.E.enabled[np.asarray(indices, dtype=int)] = 0

    def unsilence(self): self.E.enabled = 1
