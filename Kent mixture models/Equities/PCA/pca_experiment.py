"""Train-only PCA followed by the existing equity mixture protocol; no automatic execution."""
from pathlib import Path
import hashlib, json, sys
import joblib
import numpy as np
import pandas as pd
from scipy.optimize._numdiff import approx_derivative
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import equity_experiment as equity
from equity_experiment import b, fx, kn


def original_data():
    return b.load_data()['equities']


def pca_preview(data=None):
    """Only the original chronological training sample enters the PCA fit."""
    data=original_data() if data is None else data
    pca=PCA(n_components=data.train.shape[1],svd_solver='full')
    with threadpool_limits(limits=1):pca.fit(data.train)
    variance=pd.DataFrame(dict(k=np.arange(1,len(pca.explained_variance_ratio_)+1),
        eigenvalue=pca.explained_variance_,
        explained_variance=pca.explained_variance_ratio_,
        cumulative_explained_variance=np.cumsum(pca.explained_variance_ratio_)))
    return pca,variance


def transformed_data(original,pca,k):
    if not isinstance(k,(int,np.integer)) or isinstance(k,bool) or not 3<=k<=original.frame.shape[1]:
        raise ValueError('Set PCA_COMPONENTS to an integer from 3 through 50; S² is the minimum Kent space.')
    # sklearn PCA centres using training means and does not whiten.
    coordinates=(original.frame.to_numpy()-pca.mean_)@pca.components_[:k].T
    if not np.isfinite(coordinates).all() or np.linalg.norm(coordinates,axis=1).min()<=0:
        raise ValueError('PCA coordinates contain a zero or nonfinite vector.')
    frame=pd.DataFrame(coordinates,index=original.frame.index,
                       columns=[f'PC {i+1}' for i in range(k)])
    return b.MarketData('equities',frame,original.a,original.b,pca.components_[:k])


def numerical_gate(k):
    """Check the inherited normalizer in the user-selected dimension before fitting."""
    with threadpool_limits(limits=1):
        for concentration in (0.,1.,10.,100.):
            exact=kn.normalizer(concentration,np.zeros(k-1))
            numeric=kn.normalizer(concentration,np.zeros(k-1),force_numeric=True)
            np.testing.assert_allclose([numeric.logz,numeric.dkappa],
                                       [exact.logz,exact.dkappa],atol=2e-8,rtol=0)
        lam=np.linspace(-3.,3.,k-1)
        result=kn.normalizer(10.,lam)
        reference=(kn.direct_sphere_log_normalizer(10.,lam) if k <= 4
                   else kn.reference_normalizer(10.,lam)[0])
        np.testing.assert_allclose(result.logz,reference,atol=2e-8,rtol=0)
        point=np.r_[10.,lam]
        finite=approx_derivative(lambda p:kn.normalizer(p[0],p[1:],constrained=False).logz,point).ravel()
        np.testing.assert_allclose(np.r_[result.dkappa,result.dlambda],finite,atol=2e-7,rtol=2e-6)
    return True


def output_folder(original,transformed,pca,k,config,components):
    sources=[Path(__file__),ROOT.parent/'equity_experiment.py',
             ROOT.parent.parent/'kent_models.py',ROOT.parent.parent/'kent_numerics.py',
             ROOT.parent.parent/'kent_experiment.py',Path(b.__file__)]
    engine=hashlib.sha256(b''.join(path.read_bytes() for path in sources)).hexdigest()
    protocol=dict(engine=engine,components=k,raw_hash=b.array_digest(original.frame.to_numpy()),
        transformed_hash=b.array_digest(transformed.frame.to_numpy()),
        pca_training_hash=b.array_digest(original.train),
        pca_mean_hash=b.array_digest(pca.mean_),pca_basis_hash=b.array_digest(pca.components_),
        pca_method='center training returns; full SVD; top k components; no whitening',
        splits=b.split_table({'equities':transformed}).to_dict('records'),
        starts=equity.STARTS,grid=list(components),specs=equity.specs(k,components),
        initialization=equity.ci.protocol(config,components),training_hash=b.array_digest(transformed.train),
        fitting='training only; validation selects; no development refit',
        test='Cartesian density in selected PCA coordinate space; not original 50D density',
        bootstrap_blocks=[5,20,60],bootstrap_repetitions=1500)
    token=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    folder=ROOT/'results'/token;folder.mkdir(parents=True,exist_ok=True)
    saved=folder/'protocol.json'
    if saved.exists():assert json.loads(saved.read_text())==protocol
    else:fx.save_json(saved,protocol)
    pca_path=folder/'training_pca.joblib'
    if pca_path.exists():
        old=joblib.load(pca_path)
        np.testing.assert_allclose(old.mean_,pca.mean_,atol=0,rtol=0)
        np.testing.assert_allclose(old.components_,pca.components_,atol=0,rtol=0)
    else:joblib.dump(pca,pca_path)
    fx.save_json(ROOT/'results'/'latest.json',dict(run=token,components=k))
    return folder


def run(k,*,initialization_settings=None,components=equity.BASE):
    """Explicit call only, after the user chooses k from training explained variance."""
    import fcntl
    config=equity.ci.settings(initialization_settings)
    components=equity.ci.component_grid(components)
    if isinstance(k,bool) or not isinstance(k,(int,np.integer)) or not 3<=k<=50:
        raise ValueError('Choose an integer PCA_COMPONENTS from 3 through 50.')
    k=int(k)
    original=original_data();pca,variance=pca_preview(original)
    transformed=transformed_data(original,pca,k)
    folder=output_folder(original,transformed,pca,k,config,components)
    variance.to_csv(folder/'training_explained_variance.csv',index=False)
    if (folder/'completion.json').exists():return folder,transformed
    with (ROOT/'run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        numerical_gate(k)
        fx.save_json(folder/'numerical_gate.json',dict(passed=True,dimension=k))
        with threadpool_limits(limits=1):
            trials,records=equity.search(folder,transformed,config,components)
            equity.evaluate(folder,transformed,trials,records)
    return folder,transformed


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Fit ordinary-PCA equity mixtures.')
    parser.add_argument('--pca-components',type=int,required=True)
    equity.ci.cli_options(parser)
    args=parser.parse_args()
    folder,_=run(args.pca_components,initialization_settings=equity.ci.cli_settings(args,parser),
                 components=args.mixture_components)
    print(f'Completed ordinary PCA grid: {folder}',flush=True)
