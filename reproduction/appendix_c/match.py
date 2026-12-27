"""No plots: paired MixSIAPy fits on the actual R inputs. No package edits."""
from pathlib import Path
import os, sys, json, time
os.environ.update(JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',OPENBLAS_NUM_THREADS='1',
    OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_FLAGS='--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false')
base=Path(__file__).resolve().parent
sys.path.insert(0, str(base.parents[1]))
base=base/'outputs'
import numpy as np, pandas as pd
import mixsiapy as mp
import pymc as pm, pytensor.tensor as pt, arviz as az, numpyro, jax
variant=sys.argv[1]
assert variant in ['stock','matched','both','means','deep75']
out=base/variant
out.mkdir(exist_ok=True)
assert not (out/'posterior.nc').exists()
mode='means' if variant=='means' else 'raw'
process=variant=='both'
rdir=base/'R'/('raw_both_inputs_1' if process else ('deep75' if variant=='deep75' else mode)+'_resid_inputs_1')
mix=mp.load_mix_data(rdir/'consumer.csv',['delta2H','delta18O'],['sp_div','spcomp'],[False,True],[False,False],None)
src=mp.load_source_data(rdir/'sources.csv',None,False,mode,mix)
dis=mp.load_discr_data(rdir/'discr.csv',mix)
assert mix['N']==195 and src['source_names']==['source1','source2','source3']
assert [f['levels'] for f in mix['FAC']]==[24,29] and mix['FAC'][0]['labels'][0]=='Ba_1'
assert np.all(dis['mu'].values==0) and np.all(dis['sig2'].values==0)
for file in ['consumer.csv','discr.csv','sources.csv']:
    if variant=='deep75' and file=='sources.csv':
        assert len(pd.read_csv(rdir/file))==56
        continue
    assert (rdir/file).read_bytes()==(base/'R'/(mode+'_resid_inputs_1')/file).read_bytes()
cfg={'seed':813059,'backend':'numpyro','chains':4,'draws':2000,'tune':3000,'accept':.99,
     'depth':12,'variant':variant,'error':'combined' if process else 'residual','source':mode,
     'version':mp.__version__,'pymc':pm.__version__,'numpyro':numpyro.__version__,'jax':jax.__version__,
     'input':rdir.name,'noncentered':True,'alpha_prior':1,'fac':[(f['name'],f['labels']) for f in mix['FAC']]}
(out/'settings.json').write_text(json.dumps(cfg,indent=2))
print(variant, time.ctime(),cfg,flush=True)
# Stock eta=1 with 2 tracers gives uniform correlation. Only the raw SD prior
# differs. If tau=1/sd^2, JAGS puts Gamma(a,b) on sqrt(tau) rather than tau.
# Adjust log density by log[p(sqrt(tau))/(2 sqrt(tau) p(tau))], up to constants.
if variant=='matched':
    import mixsiapy.model as engine
    build=engine.build_model
    def same_prior(*args,**kw):
        model=build(*args,**kw)
        with model:
            tau=model['src_tau_diag']
            pm.Potential('r_scale_prior_correction',
               pt.sum(-.0005*pt.log(tau)+.001*(tau-pt.sqrt(tau))))
        return model
    engine.build_model=same_prior
if variant=='means':
    # No observed_RVs are present for summary data + a residual-only Potential.
    # PyMC 5.20.1 JAX fails converting this empty likelihood list after sampling.
    original_sample=pm.sample
    def no_empty_likelihood(*args,**kw):
        assert not pm.modelcontext(None).observed_RVs
        kw["idata_kwargs"]={"log_likelihood":False}
        return original_sample(*args,**kw)
    pm.sample=no_empty_likelihood
fit=mp.run_model(dict(chains=4,draws=2000,tune=3000,thin=1),mix,src,dis,
    alpha_prior=1,resid_err=True,process_err=process,random_seed=cfg['seed'],
    backend='numpyro',device='cpu',noncentered=True,target_accept=.99,cores=4,progressbar=True,
    nuts_sampler_kwargs=dict(chain_method='parallel',nuts_kwargs=dict(max_tree_depth=12)))
fit.to_netcdf(out/'posterior.nc')
print('sampling complete',variant,time.ctime())
