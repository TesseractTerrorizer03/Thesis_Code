from pathlib import Path
import nbformat as nb
ROOT=Path(__file__).resolve().parent
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s))
md(r'''# Original-space equities: generalized Kent versus vMF and GMM

This notebook is the equity equivalent of the **boundary-inclusive, training-only FX comparison**. Each observation is the original vector of 50 stock log returns. Direction $u=x/\|x\|$ lies on $S^{49}$; magnitude $m=\log\|x\|$. The frozen data, chronological 60/20/20 splits and baseline fitting conventions are reused. No UMAP, scaling, context variable or hierarchy is introduced.

The five families are Cartesian GMM, unlinked vMF–Gaussian, linked vMF–Gaussian, unlinked generalized Kent–Gaussian and linked generalized Kent–Gaussian. The linked conditional magnitude mean is $a_k+b_k^Tu$. The unlinked model sets $b_k=0$. Concentration and magnitude variance are shared across components. Each configuration receives up to four starts. Validation selects configurations and test scores use saved training fits.
''')
code('''from pathlib import Path
import sys
cwd=Path.cwd()
root=next(p for p in [cwd,cwd/'Equities',cwd/'Kent mixture models'/'Equities',cwd/'Thesis'/'Kent mixture models'/'Equities'] if (p/'equity_experiment.py').exists())
sys.path.insert(0,str(root))
import equity_experiment as experiment
import equity_report as report
import pandas as pd
from IPython.display import display, Markdown
data=experiment.b.load_data()['equities']
MIXTURE_COMPONENTS = [1, 3, 5, 10]
INITIALIZATION_SETTINGS = None  # Enter the seven settings in the Kent mixture models README.
display(experiment.b.split_table({'equities':data}))
display(pd.DataFrame(experiment.specs(50,MIXTURE_COMPONENTS)).groupby('family').agg(K=('k',lambda s:sorted(set(s))),configurations=('id','size')))
''')
md(r'''## Model definitions and budgets

$$p(u,m)=\sum_k\pi_k f_k(u)\mathcal N(m;a_k+b_k^Tu,\sigma^2).$$

The directional Kent extension uses $f_k(u)\propto\exp[\kappa\mu_k^Tu+\sum_{j=1}^{49}\lambda_{kj}(\gamma_{kj}^Tu)^2]$, an orthonormal frame and trace-zero tangent spectrum. It retains the FX **one-sided** restriction $2\lambda_{\max}\le(1-10^{-6})\kappa$. Converged, feasible shape-boundary fits are accepted. Variance-floor, concentration-cap, collapsed and nonconverged fits are rejected. The stronger $2|\lambda_j|<\kappa$ restriction is **diagnosed, not imposed**; these are the same generalized Fisher–Bingham models as the evaluated FX pilot, not a new strict-Kent experiment.

Nominal parameter counts at dimension 50 are:

| Family | Parameters |
|---|---:|
| vMF unlinked | $51K+1$ |
| vMF linked | $101K+1$ |
| Kent unlinked | $1275K+1$ |
| Kent linked | $1325K+1$ |
| GMM diagonal | $101K-1$ |
| GMM full | $1326K-1$ |

All families use the declared K list, which defaults to **{1,3,5,10}**. GMM uses full and diagonal covariance with one fixed additive regularization of $10^{-6}$. The directional models use the same numerical value as a lower bound on scalar log-magnitude variance. The units and regularization operations differ.

Same-K views use validation-selected GMM covariance and regularization. Parameter-budget views use admissible candidates in the requested grid with exact matches or counts within 10%. Each family is selected by validation within each comparison.
''')
md(r'''## Numerical gate and execution

The gate verifies normalization on $S^{49}$ against the analytic vMF limit and independent contour integration, checks derivatives and orientation updates, verifies zero-anisotropy joint densities, polar reconstruction and nondecreasing synthetic GEM likelihood. It must pass before market fitting.

The inherited fitting limits are 500 outer iterations, mean log-likelihood tolerance $10^{-6}$, minimum effective membership 5, variance floor $10^{-6}$ and concentration cap $10^4$. Kent alternates limited-memory frame BFGS and constrained shared-shape SLSQP updates. All four directional families start from the same accepted cylindrical partitions for a given K. Each initial cluster needs at least 52 dates and a full-rank linked design. Rejected seeds and completed fits are checkpointed. K=1 has one distinct directional partition.

Full S⁴⁹ Kent frames have 1,225 orientation coordinates per component versus 36 in FX. Dense BFGS proved impractical because its inverse-Hessian approximation is quadratic in these coordinates. The equity implementation therefore uses limited-memory BFGS for the identical Lie-algebra objective and analytic gradient, with the same iteration and gradient limits; this changes the numerical optimizer, not the statistical model. It also emits periodic frame-update progress. The full grid may still take hours. Expanded linked vMF mixtures may have too few effective observations for stable 51-coefficient regressions. Failures are retained, without adding regularization or widening acceptance rules.
''')
code('''out=experiment.run(initialization_settings=INITIALIZATION_SETTINGS,components=MIXTURE_COMPONENTS)
display(Markdown(f"Results: `{out}`"))
report.show(out)
''')
md(r'''## Scores, uncertainty and interpretation

All models use Cartesian return-density scores. Directional scores include the Jacobian **$-50m$**. Training AIC/BIC use the training likelihood and training observation count; they must not be confused with development-sample criteria from the original FX notebook. Mean test log likelihood is reported separately.

Paired circular block bootstrap uses 1,500 resamples of existing per-date scores, with block lengths 5,20,60 (20 primary). **It fits no models.** Intervals condition on the selected fitted models and do not capture uncertainty over initialization or model selection. Four starts reduce optimization coverage relative to the ten-start FX run; confidence intervals cannot compensate for missed local optima.

For directional families, the score table also separates the marginal direction log score from the conditional log-magnitude score. Their sum is the joint sphere/log-magnitude score; the Cartesian Jacobian applies to the joint return density. These descriptive parts help identify whether an apparent Kent gain comes from improved directional fit or a changed conditional magnitude fit. They do not directly decompose a Cartesian GMM.

Equal parameter counts allow different flexibility and compute. GMM searches additional covariance and regularization choices. Boundary fits, mixture singularity and serial dependence complicate AIC/BIC interpretation. Larger K can yield fewer eligible initial partitions. This evaluates retrospective density fit.

The start ledger gives the available partition count. A negative training likelihood gap between nested families can reflect limited search or optimizer convergence.

*Family qualification:* the fitted directional family has a generalized Fisher–Bingham density with a one-sided Kent-like shape constraint. The classical stronger all-axis condition $2|\lambda_j|<\kappa$ is checked in the results. Failure of that condition does not make the density invalid, but it weakens the interpretation of each component as one elliptical Kent cluster. It must be disclosed when claiming an anisotropic advantage over vMF.

*No development refit:* retaining the training-only parameters makes validation a pure model-selection sample and leaves the test evaluation easy to audit. A common production workflow refits a chosen specification on training plus validation before a single final test, gaining data for parameter estimation. Neither choice is universally required. Here, no-refit is defensible and matches the boundary-inclusive FX comparison, provided its smaller training sample and potentially weaker fitted performance are stated clearly.
''')
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (GMM environment)','language':'python','name':'python3'}})
nb.validate(book);nb.write(book,ROOT/'Kent_Equities_Anisotropy_Pilot.ipynb')
