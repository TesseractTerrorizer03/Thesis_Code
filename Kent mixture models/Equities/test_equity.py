import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import equity_experiment as e

class EquityChecks(unittest.TestCase):
    def test_normalization_and_gradient_s49(self):
        with threadpool_limits(limits=1):
            for k in (0.,1.,50.,1000.,10000.):
                a=e.kn.normalizer(k,np.zeros(49),force_numeric=True);b=e.kn.normalizer(k,np.zeros(49))
                np.testing.assert_allclose([a.logz,a.dkappa],[b.logz,b.dkappa],atol=2e-8,rtol=0)
            k=50.;lam=np.linspace(-15,15,49)
            a=e.kn.normalizer(k,lam);ref,_=e.kn.reference_normalizer(k,lam)
            self.assertLess(abs(a.logz-ref),2e-8)
            h=1e-4
            for j in (0,24,48):
                delta=np.eye(49)[j]*h
                derivative=(e.kn.normalizer(k,lam+delta,constrained=False).logz-e.kn.normalizer(k,lam-delta,constrained=False).logz)/(2*h)
                self.assertAlmostEqual(derivative,a.dlambda[j],places=7)

    def test_orientation_and_joint_limit(self):
        with threadpool_limits(limits=1):
            rng=np.random.default_rng(41);x=rng.normal(size=(200,50))*.01;y,u=e.b.polar(x)
            f=e.b.cylinder_m_step(y,u,np.ones((len(x),1)),True);kent=e.km.from_vmf(f)
            np.testing.assert_allclose(e.km.components(y,u,kent),e.b.cylinder_component_logpdf(y,u,f),atol=1e-10)
            np.testing.assert_allclose(np.exp(y[:,None])*u,x,atol=1e-14)
            args=(np.eye(50),u.mean(0),u.T@u/len(u),50.,np.linspace(-15,15,49))
            v=np.zeros(1225);_,gradient=e.km.orientation_objective(v,*args)
            for j in (0,48,500,1224):
                delta=np.eye(1,1225,j)[0]*1e-5
                ref=(e.km.orientation_objective(v+delta,*args)[0]-e.km.orientation_objective(v-delta,*args)[0])/2e-5
                self.assertAlmostEqual(ref,gradient[j],places=7)
            frame,diagnostic=e.optimize_frame_limited_memory(np.eye(50),u.mean(0),u.T@u/len(u),50.,np.linspace(-15,15,49))
            np.testing.assert_allclose(frame.T@frame,np.eye(50),atol=2e-10)
            self.assertTrue(diagnostic['improved'] or diagnostic['gradient']<1e-5)
            self.assertIsNot(e.km.optimize_frame,e.optimize_frame_limited_memory)
            fit=e.km.fit_kent(x,True,responsibility=np.ones((len(x),1)),max_iter=2,
                              frame_optimizer=e.optimize_frame_limited_memory)
            self.assertTrue(np.all(np.diff(fit['history'])>=-1e-8))
            np.testing.assert_allclose(e.km.posterior(x,fit).sum(1),1,atol=1e-12)

    def test_counts_and_budgets(self):
        rows=pd.DataFrame(e.specs(50))
        gmm=rows[rows.family=='GMM']
        self.assertEqual(len(gmm),8)
        self.assertEqual(set(gmm.covariance),{'full','diag'})
        self.assertEqual(set(gmm.regularization),{e.b.VAR_FLOOR})
        for _,group in rows.groupby('family'):
            self.assertEqual(set(group.k),{1,3,5,10})
        for family,slope in [('vMF unlinked',51),('vMF linked',101),('Kent unlinked',1275),('Kent linked',1325)]:
            self.assertEqual(e.km.parameter_count(family,5,50),5*slope+1)
        self.assertEqual({s['k'] for s in e.specs(50,[2,17])},{2,17})
        self.assertEqual(e.STARTS,4)

    def test_shortfall_keeps_cartesian_starts(self):
        rng = np.random.default_rng(64)
        x = rng.normal(.002,.01,(74,9))
        data = e.b.MarketData("equities",pd.DataFrame(
            x,index=pd.bdate_range("2000-01-01",periods=len(x))),44,59)
        config = e.ci.Settings("absolute",1e-8,"kmeans++",50,4,0.,"reject")
        with TemporaryDirectory() as location, threadpool_limits(limits=1):
            out = Path(location)
            trials,records = e.search(out,data,config,(1,5))
            unavailable = trials[(trials.k == 5) & trials.family.ne("GMM")]
            self.assertTrue((unavailable.actual_starts == 0).all())
            self.assertTrue((unavailable.initialization_status == "insufficient_training_support").all())
            self.assertTrue((trials[(trials.k == 5) & trials.family.eq("GMM")].actual_starts == 4).all())
            ids = [joblib.load(out/"fits"/f"{row.id}_start0.joblib")["diagnostic"]["partition_id"]
                   for row in trials[(trials.k == 1) & trials.family.ne("GMM")].itertuples()]
            self.assertEqual(len(set(ids)),1)
            e.evaluate(out,data,trials,records)
            scores = pd.read_csv(out/"daily_scores.csv",index_col=0)
            for ident in scores:
                np.testing.assert_allclose(scores[ident],e.fx.score_record(data.test,records[ident]),atol=1e-10)

if __name__=='__main__':unittest.main()
