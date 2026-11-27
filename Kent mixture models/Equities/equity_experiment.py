"""Original-space equity pilot: four starts, cached individually, no refits."""
from pathlib import Path
import sys,json,time,hashlib,argparse
import numpy as np
import pandas as pd
import joblib
from scipy.special import logsumexp
from scipy.linalg import expm
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import kent_experiment as fx
km,b,kn=fx.km,fx.b,fx.kn
ci=fx.ci
BASE=ci.DEFAULT_COMPONENTS
STARTS=4
FAMILIES=fx.FAMILIES

def optimize_frame_limited_memory(frame,mean,second,kappa,lam):
    """Same Lie-algebra update as FX, without a dense 1225² BFGS matrix."""
    d=len(mean);indices=np.triu_indices(d,1);zero=np.zeros(d*(d-1)//2)
    initial=km.orientation_objective(zero,frame,mean,second,kappa,lam)[0]
    result=minimize(km.orientation_objective,zero,args=(frame,mean,second,kappa,lam),jac=True,
        method='L-BFGS-B',options={'gtol':km.ORIENTATION_GTOL,'ftol':1e-12,
                                   'maxiter':km.INNER_MAXITER,'maxcor':10,'maxls':30})
    improved=np.isfinite(result.fun) and result.fun<=initial+1e-11
    if not improved:
        return frame,dict(nit=result.nit,nfev=result.nfev,success=False,improved=False,
            gradient=float(np.linalg.norm(result.jac)),message=str(result.message))
    skew=np.zeros((d,d));skew[indices]=result.x;skew-=skew.T
    return frame@expm(skew),dict(nit=result.nit,nfev=result.nfev,success=bool(result.success),
        improved=result.fun<initial-1e-12,gradient=float(np.linalg.norm(result.jac)),message=str(result.message))

def specs(d,components=BASE):
    components=ci.component_grid(components)
    rows=[]
    for k in components:
        for cov in ('full','diag'):
            reg=b.VAR_FLOOR
            rows.append(dict(id=b.Spec('GMM',k,cov,reg).key,family='GMM',k=k,covariance=cov,regularization=reg))
    for f in FAMILIES[1:]:
        for k in components:
            rows.append(dict(id=f.lower().replace(' ','_')+f'_k{k:03d}',family=f,k=k,covariance='scalar',regularization=0.))
    for i,s in enumerate(rows):s.update(parameters=km.parameter_count(s['family'],s['k'],d,s['covariance']),configuration_order=i)
    return rows

def folder(data,config,components):
    files=[Path(__file__),ROOT/'test_equity.py',ROOT.parent/'kent_models.py',ROOT.parent/'kent_numerics.py',ROOT.parent/'kent_experiment.py',Path(b.__file__)]
    digest=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
    protocol=dict(engine=digest,data_hash=b.array_digest(data.frame.to_numpy()),starts=STARTS,
        grid=list(components),initialization=ci.protocol(config,components),training_hash=b.array_digest(data.train),
        specs=specs(data.frame.shape[1],components),splits=b.split_table({'equities':data}).to_dict('records'),
        fitting_sample='train only; no development refits',shape_boundary='accept converged feasible fits; report both eigenvalue checks',
        bootstrap_blocks=[5,20,60],bootstrap_repetitions=1500,threads=1,max_iter=b.MAX_ITER,tol=b.TOL,
        numpy=np.__version__,scipy=b.scipy.__version__,sklearn=b.sklearn.__version__)
    ident=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    out=ROOT/'results'/ident;out.mkdir(parents=True,exist_ok=True)
    fx.save_json(out/'protocol.json',protocol);fx.save_json(ROOT/'results'/'latest.json',dict(run=ident))
    return out

def dump(path,obj):
    temp=path.with_suffix('.tmp');joblib.dump(obj,temp,compress=3);temp.replace(path)

def fit_one(x,spec,initial,start):
    family,k=spec['family'],spec['k'];began=time.perf_counter()
    cartesian=family=='GMM'
    diagnostic=dict(start=start,status='error',accepted=False,iterations=0,
                    origin='Cartesian K-means' if cartesian else 'cylindrical K-means')
    if not cartesian:
        diagnostic.update(partition_id=initial['partition_id'],seed=initial['seed'])
        responsibility=np.eye(k)[initial['labels']]
    fit=None;kn.reset_stats()
    try:
        if family.startswith('Kent'):
            last_update=[time.perf_counter()]
            def reporting_frame(*args,**kwargs):
                result=optimize_frame_limited_memory(*args,**kwargs)
                now=time.perf_counter()
                if now-last_update[0]>=30:
                    print(f"{spec['id']} start={start}: Kent frame update in progress; latest inner nit={result[1]['nit']}",flush=True)
                    last_update[0]=now
                return result
            fit=km.fit_kent(x,family=='Kent linked',responsibility=responsibility,frame_optimizer=reporting_frame)
            forbidden=set(fit['boundary_reasons'])-{'unimodality_margin'}
            mass=km.posterior(x,fit).sum(0).min()
            accepted=fit['converged'] and not forbidden and mass>=b.MIN_EFFECTIVE
            diagnostic.update(status='accepted' if accepted else 'posterior_component_collapse'
                              if mass<b.MIN_EFFECTIVE else fit['status'],accepted=bool(accepted),
                converged=fit['converged'],iterations=fit['iterations'],boundary_reasons=fit['boundary_reasons'],
                history=fit['history'],times=fit['times'],inner=fit['inner'],
                min_effective=float(mass),normalizer=dict(kn.STATS))
        else:
            r=fx.fit_baseline(x,spec,([initial],[]) if cartesian else ([],[responsibility]))
            diagnostic.update(r['diagnostics'][0]);diagnostic['start']=start
            fit=r['fit']
        record=dict(fit=fit,pilot_spec=spec,diagnostic=diagnostic)
        if not family.startswith('Kent'):
            record['spec']=dict(family='GMM' if family=='GMM' else ('Linked' if family=='vMF linked' else 'Unlinked'))
        if fit is not None:diagnostic['train_mean_loglik']=float(fx.score_record(x,record).mean())
    except (ValueError,FloatingPointError,AssertionError,np.linalg.LinAlgError) as err:
        error=f'{type(err).__name__}: {err}'
        diagnostic.update(status=ci.fit_error_status(error),error=error,accepted=False)
        record=dict(fit=fit,pilot_spec=spec,diagnostic=diagnostic)
    diagnostic['elapsed_seconds']=time.perf_counter()-began
    return record

def search(out,data,config,components):
    records={};rows=[];cache=out/'fits';cache.mkdir(exist_ok=True)
    y,u=b.polar(data.train)
    geometry=ci.TrainingGeometry(u,y,config)
    pools={}
    for k in components:
        pool=ci.checkpoint(out/f'initializations_{k}.joblib',lambda:geometry.pool(k,STARTS,b.SEED))
        ci.audit(out,k,pool)
        cart=ci.checkpoint(out/f'cartesian_{k}.joblib',lambda:ci.cartesian_labels(data.train,k,STARTS,b.SEED))
        pools[k]=pool,cart
    for spec in specs(data.frame.shape[1],components):
        ident=spec['id'];starts=[]
        pool,cart=pools[spec['k']]
        cartesian=spec['family']=='GMM'
        counts=ci.fit_counts(pool,cartesian,STARTS,len(cart))
        for start,initial in enumerate(cart if cartesian else pool['partitions']):
            path=cache/f'{ident}_start{start}.joblib'
            if path.exists():rec=joblib.load(path)
            else:
                rec=fit_one(data.train,spec,initial,start);dump(path,rec)
            starts.append(rec)
            d=rec['diagnostic'];print(ident,start,d['status'],f"{d['elapsed_seconds']:.1f}s",flush=True)
        acceptable=[r for r in starts if r['diagnostic']['accepted']]
        selected=max(acceptable,key=lambda r:r['diagnostic']['train_mean_loglik']) if acceptable else dict(fit=None,pilot_spec=spec)
        records[ident]=selected;dump(out/f'{ident}.joblib',selected)
        row=dict(spec,status='ok' if acceptable else 'unavailable',accepted_starts=len(acceptable),
            elapsed_seconds=sum(r['diagnostic']['elapsed_seconds'] for r in starts),
            train_mean_loglik=np.nan,validation_mean_loglik=np.nan,**counts)
        if acceptable:
            row['train_mean_loglik']=selected['diagnostic']['train_mean_loglik']
            row['validation_mean_loglik']=float(fx.score_record(data.validation,selected).mean())
        rows.append(row);pd.DataFrame(rows).to_csv(out/'search.csv',index=False)
    ci.nesting_gaps(out,rows,'k')
    return pd.DataFrame(rows),records

def select(trials,d):
    return fx.select(trials)

def evaluate(out,data,trials,records):
    selection=select(trials,data.frame.shape[1]);selection.to_csv(out/'selections.csv',index=False)
    freeze=out/'frozen_selection.json'
    payload=dict(test_used_for_selection=False,selections=json.loads(selection.to_json(orient='records')))
    if freeze.exists():assert json.loads(freeze.read_text())==payload,'Validation selection changed after freezing'
    else:fx.save_json(freeze,payload)
    # Score all admissible configuration winners; test scores never choose candidates.
    good=trials[trials.status=='ok'];rows=[];scores={};constraint=[];direction_scores={};magnitude_scores={}
    for r in good.itertuples():
        rec=records[r.id];fit=rec['fit'];test=fx.score_record(data.test,rec);train=fx.score_record(data.train,rec)
        assert np.isfinite(test).all();scores[r.id]=test
        if r.family!='GMM':
            magnitude,direction=b.polar(data.test)
            if r.family.startswith('Kent'):
                terms=km.directional_terms(direction,fit)
            else:
                terms=b.log_vmf_normalizer(fit['kappa'],direction.shape[1])+fit['kappa']*(direction@fit['mu'].T)
            directional=logsumexp(np.log(fit['weights'])+terms,axis=1)
            conditional=test+direction.shape[1]*magnitude-directional
            direction_scores[r.id]=directional;magnitude_scores[r.id]=conditional
        rows.append(dict(id=r.id,family=r.family,k=r.k,parameters=r.parameters,test_log_score=test.mean(),
            training_aic=2*r.parameters-2*train.sum(),training_bic=r.parameters*np.log(len(train))-2*train.sum()))
        if r.family.startswith('Kent'):
            for j,lam in enumerate(fit['lambda']):
                scale=fit['kappa'] if fit['kappa']>0 else np.nan
                constraint.append(dict(id=r.id,component=j,max_ratio=2*lam.max()/scale,
                    absolute_ratio=2*np.abs(lam).max()/scale,positive_pass=bool(2*lam.max()<fit['kappa']),
                    absolute_pass=bool(2*np.abs(lam).max()<fit['kappa'])))
    result=pd.DataFrame(rows,columns=['id','family','k','parameters','test_log_score','training_aic','training_bic'])
    daily=pd.DataFrame(scores,index=data.frame.index[data.b:]);daily.to_csv(out/'daily_scores.csv')
    pd.DataFrame(direction_scores,index=daily.index).to_csv(out/'daily_direction_scores.csv')
    pd.DataFrame(magnitude_scores,index=daily.index).to_csv(out/'daily_conditional_magnitude_scores.csv')
    result['direction_log_score']=result.id.map({key:float(value.mean()) for key,value in direction_scores.items()})
    result['conditional_magnitude_log_score']=result.id.map({key:float(value.mean()) for key,value in magnitude_scores.items()})
    contrasts=[]
    for block in (5,20,60):
        boot=b.bootstrap_means(daily.to_numpy(),block)
        if block==20:result['lower'],result['upper']=np.quantile(boot,[.025,.975],axis=0)
        for view,g in selection.groupby('view'):
            mapping=dict(zip(g.family,g.id))
            pairs=[('Kent linked','vMF linked'),('Kent unlinked','vMF unlinked'),('Kent linked','Kent unlinked'),('vMF linked','vMF unlinked')]+[(f,'GMM') for f in FAMILIES[1:]]
            for left,right in pairs:
                if left not in mapping or right not in mapping:continue
                a,c=mapping[left],mapping[right];i,j=daily.columns.get_loc(a),daily.columns.get_loc(c)
                lo,hi=np.quantile(boot[:,i]-boot[:,j],[.025,.975])
                contrasts.append(dict(view=view,comparison=f'{left} minus {right}',candidate=a,reference=c,block=block,
                    gain=float((daily[a]-daily[c]).mean()),lower=lo,upper=hi))
    result.to_csv(out/'scores.csv',index=False)
    pd.DataFrame(contrasts,columns=['view','comparison','candidate','reference','block','gain','lower','upper']
                 ).to_csv(out/'contrasts.csv',index=False)
    pd.DataFrame(constraint,columns=['id','component','max_ratio','absolute_ratio','positive_pass','absolute_pass']).to_csv(out/'constraints.csv',index=False)
    fx.save_json(out/'completion.json',dict(configurations=len(trials),admissible=len(good),test_dates=len(data.test)))

def run(*,initialization_settings=None,components=BASE):
    import subprocess
    config=ci.settings(initialization_settings)
    components=ci.component_grid(components)
    data=b.load_data()['equities'];out=folder(data,config,components)
    if (out/'completion.json').exists():return out
    if not (out/'gate_passed.json').exists():
        proc=subprocess.run([sys.executable,'-m','unittest','test_equity','-v'],cwd=ROOT,capture_output=True,text=True)
        (out/'numerical_gate.txt').write_text(proc.stdout+proc.stderr)
        if proc.returncode:raise RuntimeError('Equity numerical gate failed; see numerical_gate.txt')
        fx.save_json(out/'gate_passed.json',dict(passed=True))
    with threadpool_limits(limits=1):
        trials,records=search(out,data,config,components);evaluate(out,data,trials,records)
    return out

if __name__=='__main__':
    import fcntl
    parser=argparse.ArgumentParser(description='Fit original-space equity mixtures.')
    ci.cli_options(parser)
    args=parser.parse_args()
    config=ci.cli_settings(args,parser)
    with (ROOT/'run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(initialization_settings=config,components=args.mixture_components)
