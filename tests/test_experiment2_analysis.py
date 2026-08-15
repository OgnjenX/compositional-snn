import numpy as np
from compositional_snn.experiment2_analysis import (additive_factor_geometry,variance_partition,subspace_separation,
                                                     structural_communities,functional_communities)

def synthetic_additive(seed=4):
    rng=np.random.default_rng(seed); color=rng.normal(size=(4,12)); shape=rng.normal(size=(4,12)); X=[]; c=[]; s=[]; h=[]
    for rep in range(6):
        for i in range(4):
            for j in range(4): X.append(color[i]+shape[j]+rng.normal(0,.01,12)); c.append(i); s.append(j); h.append(i==j)
    return np.asarray(X),np.asarray(c),np.asarray(s),np.asarray(h)

def test_additive_model_predicts_held_combinations():
    X,c,s,h=synthetic_additive(); m=additive_factor_geometry(X,c,s,h,np.random.default_rng(8),20)
    assert m['additive_correlation']>.99 and m['additive_nrmse']<.05 and m['additive_r2']>.99

def test_variance_and_subspace_metrics_are_finite():
    X,c,s,h=synthetic_additive(); v=variance_partition(X,c,s); q=subspace_separation(X,c,s)
    assert np.isfinite(v['mean_color_fraction']) and np.isfinite(q['color_shape_subspace_overlap'])

def test_structural_and_functional_null_analyses_run():
    X,c,s,h=synthetic_additive(); rng=np.random.default_rng(9); n=X.shape[1]; mask=rng.random((n,n))<.25; np.fill_diagonal(mask,False); i,j=np.where(mask); w=rng.uniform(.1,1,len(i))
    a=structural_communities(i,j,w,n,X,c,s,rng,3); b=functional_communities(X,c,s,rng,3)
    assert 0<=a['empirical_p']<=1 and 0<=b['empirical_p']<=1
