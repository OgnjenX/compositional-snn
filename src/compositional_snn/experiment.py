"""Fixed-protocol experiment for local learning in a compositional toy world.

The representation learner never receives a label, reward, or held-out sample.
Labels below are used only after plasticity has been frozen for evaluation.
"""
from __future__ import annotations

import argparse, json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.decomposition import PCA

@dataclass
class Net:
    nE: int; nI: int; rng: np.random.Generator; cfg: dict
    def __post_init__(self):
        self.Wx = self.rng.uniform(.05, .15, (self.nE, 8))
        self.Wee = self.rng.random((self.nE,self.nE)) < .08
        self.Wee = self.Wee * self.rng.uniform(0, .055, (self.nE,self.nE)); np.fill_diagonal(self.Wee, 0)
        self.Wei = (self.rng.random((self.nE,self.nI)) < .35) * .12
        self.Wie = (self.rng.random((self.nI,self.nE)) < .35) * .15
        self.theta = np.full(self.nE, .68); self.vE=np.zeros(self.nE); self.vI=np.zeros(self.nI)
    def present(self, c, s, plastic, record=False):
        x = np.zeros(8); x[c]=1; x[4+s]=1
        trace_x=np.zeros(8); trace_e=np.zeros(self.nE); total=np.zeros(self.nE)
        for _ in range(self.cfg['presentation_ms']):
            inp=(self.rng.random(8)<self.cfg['input_rate']*x).astype(float)
            eprev=(self.vE > self.theta).astype(float)
            iprev=(self.vI > .7).astype(float)
            self.vE=.82*self.vE + self.Wx@inp + self.Wee@eprev - self.Wei@iprev
            esp=(self.vE>self.theta).astype(float); self.vE[esp>0]=0
            self.vI=.8*self.vI + self.Wie@esp; isp=(self.vI>.7).astype(float); self.vI[isp>0]=0
            if plastic:
                # pre/post eligibility STDP on input and recurrent E->E synapses
                self.Wx += self.cfg['learning_rate'] * np.outer(esp, trace_x) - .0007*np.outer(eprev, inp)
                self.Wee += self.cfg['recurrent_learning_rate'] * np.outer(esp, trace_e) - .00015*np.outer(eprev, esp)
                self.Wx=np.clip(self.Wx,0,.36); self.Wee=np.clip(self.Wee,0,.09); np.fill_diagonal(self.Wee,0)
                # local firing-rate homeostasis: threshold rises with excess spikes
                self.theta=np.clip(self.theta+.006*(esp-self.cfg['target_rate']), .3, 1.5)
            trace_x=.8*trace_x+inp; trace_e=.8*trace_e+esp; total+=esp
        return total / self.cfg['presentation_ms']

def conditions(cfg):
    held={tuple(x) for x in cfg['held_out']}
    allc=[(c,s) for c in range(4) for s in range(4)]
    return [z for z in allc if z not in held], [z for z in allc if z in held]

def collect(net, conds, repeats):
    X=[]; yC=[]; yS=[]; groups=[]
    for c,s in conds:
        for _ in range(repeats): X.append(net.present(c,s,False)); yC.append(c); yS.append(s); groups.append(c*4+s)
    return np.array(X),np.array(yC),np.array(yS),np.array(groups)

def cross_decode(X,y,groups):
    vals=[]
    for tr,te in LeaveOneGroupOut().split(X,y,groups):
        # A group is the nuisance factor: each test fold therefore contains all
        # target-factor classes.  This measures genuine cross-condition transfer.
        # With diagonal held-out stimuli, any one nuisance-factor slice contains
        # three rather than four target classes; it remains a valid transfer test.
        if len(np.unique(y[tr]))==4 and len(np.unique(y[te]))>=3:
            m=LogisticRegression(C=1,max_iter=800).fit(X[tr],y[tr]); vals.append(accuracy_score(y[te],m.predict(X[te])))
    return float(np.mean(vals)) if vals else float('nan')

def held_decode(Xtr,ytr,Xh,yh):
    m=LogisticRegression(C=1,max_iter=800).fit(Xtr,ytr)
    return float(accuracy_score(yh,m.predict(Xh)))

def assembly_alignment(Wx, cond_means):
    # Each neuron is assigned its strongest input factor; selectivity compares
    # variance explained by color/shape marginal means versus conjunction means.
    labels=np.argmax(Wx,axis=1); factor=np.mean((labels<4) | (labels>=4))
    M=np.array([cond_means[c*4+s] for c in range(4) for s in range(4)]).reshape(4,4,-1)
    grand=M.mean((0,1)); total=((M-grand)**2).mean( (0,1) )+1e-9
    color=((M.mean(1)-grand)**2).mean(0)/total; shape=((M.mean(0)-grand)**2).mean(0)/total
    return float(np.mean(np.maximum(color,shape))), float(np.mean((color+shape).clip(0,1)))

def run_seed(cfg, seed, out):
    train,held=conditions(cfg); net=Net(cfg['n_exc'],cfg['n_inh'],np.random.default_rng(seed),cfg)
    for i in range(cfg['train_presentations']):
        c,s=train[i%len(train)]; net.present(c,s,True)
    X,yc,ys,g=collect(net,train,cfg['test_repeats']); Xh,yhc,yhs,gh=collect(net,held,cfg['test_repeats'])
    means={c*4+s: X[g==c*4+s].mean(0) for c,s in train}
    # Fill withheld means separately for geometry/assembly summary.
    means.update({c*4+s:Xh[gh==c*4+s].mean(0) for c,s in held})
    # lesion: remove the most color-selective 10% based solely on learned Wx and re-decode
    color_score=np.max(net.Wx[:,:4],1)-np.max(net.Wx[:,4:],1); keep=np.argsort(np.abs(color_score))[:-max(1,cfg['n_exc']//10)]
    return {'seed':seed,'within_color_cross_condition':cross_decode(X,yc,ys),'within_shape_cross_condition':cross_decode(X,ys,yc),
      'held_color':held_decode(X,yc,Xh,yhc),'held_shape':held_decode(X,ys,Xh,yhs),
      'held_color_lesion':held_decode(X[:,keep],yc,Xh[:,keep],yhc),'mean_rate':float(X.mean()),
      'factor_selectivity':assembly_alignment(net.Wx,means)[0],'marginal_variance':assembly_alignment(net.Wx,means)[1],
      'weights':net.Wx.tolist(),'train_X':X.tolist(),'train_c':yc.tolist(),'train_s':ys.tolist(),'held_X':Xh.tolist(),'held_c':yhc.tolist(),'held_s':yhs.tolist()}

def figure(records,out):
    vals=lambda k:[r[k] for r in records]
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    keys=['within_color_cross_condition','within_shape_cross_condition','held_color','held_shape','held_color_lesion']
    ax[0].boxplot([vals(k) for k in keys]); ax[0].axhline(.25,color='k',ls='--',lw=1); ax[0].set_xticklabels(['C cross','S cross','C held','S held','C lesion'],rotation=25); ax[0].set_ylabel('accuracy'); ax[0].set_title('Frozen-representation decoding')
    r=records[0]; X=np.array(r['train_X']+r['held_X']); labels=np.array(r['train_c']+r['held_c'])*4+np.array(r['train_s']+r['held_s']); Z=PCA(2).fit_transform(X)
    sc=ax[1].scatter(Z[:,0],Z[:,1],c=labels,cmap='tab20',s=15); ax[1].set_title('Seed 11 response geometry'); ax[1].set_xlabel('PC1'); ax[1].set_ylabel('PC2')
    fig.tight_layout(); fig.savefig(out/'figures'/'summary.png',dpi=180); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/first_experiment.json'); p.add_argument('--out',default='.'); a=p.parse_args()
    out=Path(a.out); cfg=json.loads(Path(a.config).read_text()); records=[]
    for seed in cfg['seeds']:
        print(f'running seed {seed}',flush=True); records.append(run_seed(cfg,seed,out))
    compact=[{k:v for k,v in r.items() if k not in {'weights','train_X','train_c','train_s','held_X','held_c','held_s'}} for r in records]
    (out/'results').mkdir(exist_ok=True); (out/'results'/'metrics.json').write_text(json.dumps(compact,indent=2)); (out/'results'/'raw_results.json').write_text(json.dumps(records))
    figure(records,out)
    for k in compact[0]:
        if k!='seed': print(k, np.mean([r[k] for r in compact]), np.std([r[k] for r in compact]))
if __name__=='__main__': main()
