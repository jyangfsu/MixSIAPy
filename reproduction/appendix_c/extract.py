"""Export posterior means, SDs and chain diagnostics for the 72 fixed-level predictions."""
import sys, json
from pathlib import Path
import numpy as np,pandas as pd,arviz as az
base=Path(__file__).resolve().parent/'outputs'
for sub in sys.argv[1:]:
    out=base/sub
    fit=az.from_netcdf(out/'posterior.nc')
    p=fit.posterior
    st=fit.sample_stats
    q=p.p_fac1.transpose('chain','draw','fac1_level','source')
    assert q.shape==(4,2000,24,3) and np.allclose(q.sum('source'),1)
    keys=[f'{x}.{y}' for x in q.fac1_level.values for y in q.source.values]
    z=q.values.reshape(4,2000,72)
    a=z.reshape(-1,72)
    df=pd.DataFrame(dict(key=keys,mean=a.mean(0),sd=a.std(0,ddof=1),q025=np.quantile(a,.025,axis=0),q975=np.quantile(a,.975,axis=0),
        rhat=[az.rhat(v) for v in z.T.swapaxes(1,2)],bulk=[az.ess(v) for v in z.T.swapaxes(1,2)],
        tail=[az.ess(v,method='tail') for v in z.T.swapaxes(1,2)],mcse=[az.mcse(v).item() for v in z.T.swapaxes(1,2)]))
    df.to_csv(out/'summary.csv',index=False)
    names=[n for n in p.data_vars if n not in ('p_ind','p_both','ilr_fac1','mix_mean','loglik')]
    d=az.summary(fit,var_names=names,kind='diagnostics',round_to='none')
    d.to_csv(out/'diagnoses.csv')
    diag=dict(rhat=float(d.r_hat.max()),bulk=float(d.ess_bulk.min()),tail=float(d.ess_tail.min()),
        BFMI=az.bfmi(fit).tolist(),maxdepth=int(st.tree_depth.max()),divergences=int(st.diverging.sum()))
    (out/'diagnostics.json').write_text(json.dumps(diag,indent=2))
    print(sub,diag)
    print(df[df.key.str.startswith('Wh_s')].round(5))
    if sub=='stock':
        tau=p.src_tau_diag.values.reshape(8000,6)
        logw=(-.0005*np.log(tau)+.001*(tau-np.sqrt(tau))).sum(1)
        w=np.exp(logw-logw.max()); w/=sum(w)
        adj=pd.DataFrame(dict(key=keys,same_prior_mean=w@a,same_prior_sd=np.sqrt(w@((a-w@a)**2))))
        adj.to_csv(out/'prior_check.csv',index=False)
        print('Reweight ESS',1/(w@w),'max change pp',100*np.abs(w@a-a.mean(0)).max())
