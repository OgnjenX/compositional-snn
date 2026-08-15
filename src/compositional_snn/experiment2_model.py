"""Brian2 model for the preregistered Experiment 2 factorial mechanisms."""
from __future__ import annotations

import numpy as np
from brian2 import (NeuronGroup, PoissonGroup, Synapses, SpikeMonitor, Network, BrianLogger,
                    ms, mV, Hz, seed as brian_seed, defaultclock)

BrianLogger.log_level_error()


class FactorialSNN:
    def __init__(self, cfg, seed, competition=False, inhibitory_plasticity=False):
        brian_seed(seed)
        np.random.seed(seed)
        defaultclock.dt = cfg['dt_ms'] * ms
        self.cfg = cfg
        self.competition = competition;
        self.inhibitory_plasticity = inhibitory_plasticity
        nE, nI = cfg['n_exc'], cfg['n_inh'];
        self.X = PoissonGroup(768, rates=np.zeros(768) * Hz, name='pixels2')
        eqE = '''dv/dt=(-(v-vrest)+ge-gi)/tau_m:volt (unless refractory)
               dge/dt=-ge/tau_e:volt
               dgi/dt=-gi/tau_i:volt
               dtheta/dt=homeo*(theta0-theta)/tau_homeo:volt
               enabled:1
               homeo:1
               vrest:volt (constant)
               theta0:volt (constant)'''
        self.E = NeuronGroup(nE, eqE, threshold='v>theta and enabled>.5', reset='v=vreset; theta+=homeo*theta_jump',
                             refractory=3 * ms, method='euler',
                             namespace=dict(tau_m=20 * ms, tau_e=5 * ms, tau_i=10 * ms,
                                            tau_homeo=cfg['homeo_tau_ms'] * ms, vreset=-65 * mV,
                                            theta_jump=cfg['theta_jump_mv'] * mV), name='E2')
        self.E.v = -65 * mV;
        self.E.vrest = -65 * mV;
        self.E.theta0 = cfg['threshold_mv'] * mV;
        self.E.theta = self.E.theta0;
        self.E.enabled = 1;
        self.E.homeo = 1
        self.I = NeuronGroup(nI, 'dv/dt=(-(v+65*mV)+ge)/(10*ms):volt (unless refractory)\ndge/dt=-ge/(5*ms):volt',
                             threshold='v>-52*mV', reset='v=-65*mV', refractory=2 * ms, method='euler', name='I2');
        self.I.v = -65 * mV
        stdp = '''w:volt
                dApre/dt=-Apre/taupre:volt (event-driven)
                dApost/dt=-Apost/taupost:volt (event-driven)
                plastic:1 (shared)'''
        onpre = 'ge_post+=w; Apre+=apre; w=clip(w+plastic*Apost,0*mV,wmax)';
        onpost = 'Apost+=apost; w=clip(w+plastic*Apre,0*mV,wmax)'
        ns = dict(taupre=20 * ms, taupost=20 * ms, apre=cfg['a_plus_mv'] * mV,
                  apost=-cfg['a_plus_mv'] * cfg['ltd_ratio'] * mV, wmax=cfg['wmax_in_mv'] * mV)
        self.Sx = Synapses(self.X, self.E, stdp, on_pre=onpre, on_post=onpost, namespace=ns, name='X_E2');
        self.Sx.connect(p=cfg['p_input']);
        self.Sx.w = 'rand()*wmax*.45';
        self.Sx.plastic = 1
        nsr = dict(taupre=20 * ms, taupost=20 * ms, apre=cfg['a_plus_rec_mv'] * mV,
                   apost=-cfg['a_plus_rec_mv'] * cfg['ltd_ratio'] * mV, wmax=cfg['wmax_rec_mv'] * mV)
        self.See = Synapses(self.E, self.E, stdp, on_pre=onpre, on_post=onpost, namespace=nsr, name='E_E2');
        self.See.connect(condition='i!=j', p=cfg['p_ee']);
        self.See.w = 'rand()*wmax*.35';
        self.See.plastic = 1
        self.Sei = Synapses(self.E, self.I, 'w:volt', on_pre='ge_post+=w', name='E_I2');
        self.Sei.connect(p=cfg['p_ei']);
        self.Sei.w = cfg['w_ei_mv'] * mV
        if inhibitory_plasticity:
            imodel = '''w:volt
                      dApre_i/dt=-Apre_i/tau_i_stdp:1 (event-driven)
                      dApost_i/dt=-Apost_i/tau_i_stdp:1 (event-driven)
                      plastic_i:1 (shared)'''
            ipre = 'gi_post+=w; Apre_i+=1; w=clip(w+plastic_i*eta_i*(Apost_i-alpha_i),wmin_i,wmax_i)'
            ipost = 'Apost_i+=1; w=clip(w+plastic_i*eta_i*Apre_i,wmin_i,wmax_i)'
            ins = dict(tau_i_stdp=cfg['istdp_tau_ms'] * ms, eta_i=cfg['istdp_eta_mv'] * mV, alpha_i=cfg['istdp_alpha'],
                       wmin_i=cfg['istdp_wmin_mv'] * mV, wmax_i=cfg['istdp_wmax_mv'] * mV)
            self.Sie = Synapses(self.I, self.E, imodel, on_pre=ipre, on_post=ipost, namespace=ins, name='I_E2')
        else:
            self.Sie = Synapses(self.I, self.E, 'w:volt', on_pre='gi_post+=w', name='I_E2')
        self.Sie.connect(p=cfg['p_ie']);
        self.Sie.w = cfg['w_ie_mv'] * mV
        if inhibitory_plasticity: self.Sie.plastic_i = 1
        self.spE = SpikeMonitor(self.E, name='spE2');
        self.spI = SpikeMonitor(self.I, name='spI2')
        self.net = Network(self.X, self.E, self.I, self.Sx, self.See, self.Sei, self.Sie, self.spE, self.spI)
        j = np.asarray(self.Sx.j);
        w = np.asarray(self.Sx.w / mV);
        self.input_budget = np.bincount(j, weights=w, minlength=nE)

    def set_rates(self, r):
        self.X.rates = np.asarray(r) * Hz

    def run(self, duration_ms):
        self.net.run(duration_ms * ms)

    def freeze(self):
        self.Sx.plastic = 0
        self.See.plastic = 0
        self.E.homeo = 0
        if self.inhibitory_plasticity: self.Sie.plastic_i = 0

    def apply_competition(self):
        if not self.competition: return
        j = np.asarray(self.Sx.j)
        w = np.asarray(self.Sx.w / mV)
        current = np.bincount(j, weights=w, minlength=len(self.E))
        ratio = self.input_budget / np.maximum(current, 1e-12)
        scale = 1 + self.cfg['competition_rate'] * (ratio - 1)
        self.Sx.w = np.clip(w * scale[j], 0, self.cfg['wmax_in_mv']) * mV

    def reset_state(self):
        self.E.v = -65 * mV; self.E.ge = 0 * mV; self.E.gi = 0 * mV; self.I.v = -65 * mV; self.I.ge = 0 * mV

    def silence(self, idx):
        self.E.enabled = 1; self.E.enabled[np.asarray(idx, dtype=int)] = 0

    def unsilence(self):
        self.E.enabled = 1

    def weights(self):
        return np.asarray(self.Sx.w / mV).copy(), np.asarray(self.See.w / mV).copy(), np.asarray(self.Sie.w / mV).copy()

    def indices(self):
        return (np.asarray(self.Sx.i), np.asarray(self.Sx.j)), (np.asarray(self.See.i), np.asarray(self.See.j)), (
            np.asarray(self.Sie.i), np.asarray(self.Sie.j))
