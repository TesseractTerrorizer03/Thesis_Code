#!/usr/bin/env python3
"""Fit and evaluate Bloomberg Kent-Gaussian mixtures on CPU/HPC.

Boundary hits are retained as fitted candidates and reported in diagnostics.
Only nonconverged/failed or collapsed candidates are excluded from selection.
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BLOOMBERG_DIR = HERE.parent
PROJECT_ROOT = next((p for p in HERE.parents if (p / "Thesis/GMM/size_direction_experiment.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Could not locate project root containing Thesis/GMM/size_direction_experiment.py")
import sys
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT_ROOT / "Thesis/GMM"))
sys.path.insert(0, str(BLOOMBERG_DIR))
import kent_helpers as kent
import size_direction_experiment as baseline
import bloomberg_ingestion

K_GRID = tuple(range(1, 11))
N_STARTS, MAX_ITER, TOL, MIN_EFFECTIVE, SEED = 4, 500, 1e-6, 5.0, 42


def load_returns():
    return bloomberg_ingestion.load_bloomberg_features(BLOOMBERG_DIR)


def atomic_dump(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump(obj, tmp, compress=3)
    os.replace(tmp, path)


def fit_start(xx, vv, responsibility, family, logdet, start):
    """Fit one independent start; workers never write shared checkpoint files."""
    t0 = time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            fit = kent.fit(xx, family, responsibility=responsibility, max_iter=MAX_ITER, tol=TOL)
            mass = kent.posterior(xx, fit).sum(0)
            tr = kent.cartesian_logpdf(xx, fit) - logdet
            va = kent.cartesian_logpdf(vv, fit) - logdet
        conv = bool(fit["converged"])
        collapsed = bool(mass.min() < MIN_EFFECTIVE)
        finite = bool(np.isfinite(tr).all() and np.isfinite(va).all())
        eligible = conv and not collapsed and finite
        boundary = list(fit["boundary_reasons"])
        d = dict(start=start,
            status="converged_boundary" if eligible and boundary else "converged" if eligible else "collapsed" if collapsed else fit["status"],
            converged=conv, eligible=eligible, boundary=bool(fit["boundary"]), boundary_reasons=boundary,
            iterations=int(fit["iterations"]), min_effective=float(mass.min()), variance=float(fit["variance"]),
            kappa=float(fit["kappa"]), train_mean_loglik=float(tr.mean()),
            validation_mean_loglik=float(va.mean()), optimizer=fit["inner"][-1] if fit["inner"] else {},
            elapsed_seconds=time.perf_counter()-t0)
        candidate = (float(va.mean()), float(tr.mean()), fit, start, float(mass.min()), boundary) if eligible else None
        return d, candidate
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, AssertionError) as e:
        return dict(start=start, status=f"{type(e).__name__}: {e}", converged=False, eligible=False,
                    boundary=False, boundary_reasons=[], iterations=0, min_effective=np.nan,
                    elapsed_seconds=time.perf_counter()-t0), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "model_results" / "Kent")
    parser.add_argument("--workers", type=int, default=1, help="parallel starts per configuration; request the same Slurm CPU count")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > N_STARTS: parser.error(f"--workers must be 1..{N_STARTS}")
    out = args.output.resolve(); fits_dir = out / "fits"; fits_dir.mkdir(parents=True, exist_ok=True)
    frame = load_returns(); n = len(frame)
    a, b = int(.60*n), int(.80*n)
    train, valid, test = frame.iloc[:a], frame.iloc[a:b], frame.iloc[b:]
    xtr, xva = train.to_numpy(float), valid.to_numpy(float)
    scales = train.std(axis=0, ddof=1).to_numpy()
    if not np.isfinite(scales).all() or np.any(scales <= 0): raise ValueError("Invalid training scales")
    d_inv = np.diag(1/scales); logdet = float(np.log(scales).sum())
    baseline.STARTS, baseline.SEED, baseline.MAX_ITER, baseline.TOL = N_STARTS, SEED, MAX_ITER, TOL
    baseline.MIN_EFFECTIVE, baseline.VAR_FLOOR = MIN_EFFECTIVE, kent.VAR_FLOOR
    config = dict(family="Kent", K_GRID=list(K_GRID), starts=N_STARTS, max_iter=MAX_ITER,
        tolerance=TOL, min_effective=MIN_EFFECTIVE, seed=SEED, variance_floor=kent.VAR_FLOOR,
        kappa_cap=kent.KAPPA_MAX, unimodality_margin=kent.MARGIN, boundary_policy="report, do not reject",
        selection="highest validation Cartesian log likelihood among converged noncollapsed starts",
        data_rows=n, features=frame.columns.tolist(), start=str(frame.index.min().date()), end=str(frame.index.max().date()),
        split_rows=dict(train=len(train), validation=len(valid), test=len(test)))
    out.mkdir(parents=True, exist_ok=True)
    (out/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    ckpt=out/"kent_records_checkpoint.joblib"
    records=joblib.load(ckpt) if ckpt.exists() else []
    done={r["fit_id"] for r in records}
    jobs=[(v,k,f) for v in ("raw","vol_adjusted") for k in K_GRID for f in ("Kent unlinked","Kent linked")]
    diag_rows=[]
    for rec in records:
        diag_rows.extend(dict(fit_id=rec['fit_id'],**d) for d in rec.get('diagnostics',[]))
    for variant,k,family in tqdm([j for j in jobs if f"{j[0]}|{j[2]}|K={j[1]}" not in done],desc="Kent fits",unit="model"):
        fid=f"{variant}|{family}|K={k}"
        print(f"Starting {fid} ({args.workers} parallel starts)", flush=True)
        scale = variant == "vol_adjusted"
        xx = xtr @ d_inv if scale else xtr
        vv = xva @ d_inv if scale else xva
        ld = logdet if scale else 0.0
        starts = baseline.make_initializations(xx,k)[1]
        results = Parallel(n_jobs=args.workers, backend="loky")(
            delayed(fit_start)(xx, vv, resp, family, ld, si)
            for si, resp in enumerate(starts))
        diagnostics = [item[0] for item in results]
        candidates = [item[1] for item in results if item[1] is not None]
        selected=max(candidates,key=lambda q:q[0]) if candidates else None
        rec=dict(fit_id=fid,kind="Kent",model=family,variant=variant,K=k,
            parameters=kent.parameter_count(family,k,xtr.shape[1]),fit=None if selected is None else selected[2],
            diagnostics=diagnostics,accepted_starts=len(candidates),
            status=("accepted_boundary" if selected and selected[5] else "accepted" if selected else "no converged noncollapsed start"),
            selected_start=None if selected is None else selected[3],
            boundary_reasons=[] if selected is None else selected[5],
            min_effective=np.nan if selected is None else selected[4],scale_logdet=ld)
        records.append(rec); done.add(fid)
        atomic_dump(rec,fits_dir/(fid.replace('|','_').replace(' ','_')+'.joblib'))
        atomic_dump(records,ckpt)
        diag_rows.extend(dict(fit_id=fid,**d) for d in diagnostics)
        pd.DataFrame(diag_rows).to_csv(out/"start_diagnostics.csv",index=False)
        print(f"Saved {fid}: eligible starts={len(candidates)}, selected={selected is not None}", flush=True)
    # Score retained training fits on all splits in original Cartesian coordinates.
    rows=[];daily={}
    for rec in records:
        row={k:rec[k] for k in ("fit_id","model","variant","K","parameters","status","accepted_starts","min_effective","selected_start")}
        row["boundary"] = bool(rec["fit"] is not None and rec["fit"]["boundary"])
        row["boundary_reasons"] = ";".join(rec.get("boundary_reasons", []))
        fit=rec["fit"]
        if fit is None:
            row.update(train_mean_loglik=np.nan,validation_mean_loglik=np.nan,test_mean_loglik=np.nan,train_aic=np.nan,train_bic=np.nan)
        else:
            def score(df):
                xx=df.to_numpy(float); xx=xx@d_inv if rec["variant"]=="vol_adjusted" else xx
                return kent.cartesian_logpdf(xx,fit)-rec["scale_logdet"]
            tr,va,te=score(train),score(valid),score(test)
            p=rec["parameters"]
            row.update(train_mean_loglik=float(tr.mean()),validation_mean_loglik=float(va.mean()),test_mean_loglik=float(te.mean()),
                train_aic=float(2*p-2*tr.sum()),train_bic=float(p*np.log(len(tr))-2*tr.sum()))
            daily[rec["fit_id"]]=te
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/"performance.csv",index=False)
    pd.DataFrame(daily,index=test.index).to_csv(out/"daily_test_scores.csv",index_label="date")
    # Compact test-score plot; boundary status is retained in the CSV.
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    perf=pd.DataFrame(rows); fig,ax=plt.subplots(figsize=(9,5))
    for (variant,model),g in perf[perf.test_mean_loglik.notna()].groupby(["variant","model"]):
        ax.plot(g.K,g.test_mean_loglik,"o-",label=f"{model} · {variant}")
    ax.set(xlabel="K",ylabel="Mean test Cartesian log likelihood",title="Kent test scores; boundary fits retained")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/"test_loglik.png",dpi=160);plt.close(fig)
    print(f"Saved results to {out}; boundary-selected models: {sum(r['status']=='accepted_boundary' for r in records)}")

if __name__ == "__main__":
    main()
