"""Build the unexecuted joint spherical/Euclidean PCA mixture notebook."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parent
cells = []
def md(value): cells.append(nb.v4.new_markdown_cell(value))
def code(value): cells.append(nb.v4.new_code_cell(value))

md(r'''# Equity mixtures: spherical PCA directions and Euclidean PCA scores

For each date, the original 50-stock log-return vector is transformed twice using **training-fitted** maps. Geomstats tangent PCA gives a direction $q_t\in S^k$ after retaining $k$ angular eigenvectors and applying the exponential map on a reduced sphere. Ordinary centered PCA gives a score vector $z_t\in\mathbb R^p$ after retaining $p$ Euclidean eigenvectors. No whitening is applied. You choose **both dimensions separately** and explicitly supply the mixture counts $K$.

The four families are **vMF unlinked, vMF linked, generalized Kent unlinked, generalized Kent linked**. For mixture component $j$:

$$p(q,z)=\sum_{j=1}^K\pi_j f_j(q)\,\mathcal N_p(z;a_j+B_jq,\Sigma),$$

where $f_j$ is vMF or generalized Kent, $\Sigma$ is a regularized full covariance shared across components, and unlinked means $B_j=0$. All four families use the **same $(q,z)$ data**, up to four accepted cylindrical starts, and the same declared $K$ values. The Kent fit enforces the prior one-sided shape constraint and reports the stronger $2|\lambda|<\kappa$ check separately.

These are joint densities on $S^k\times\mathbb R^p$ with surface-area and Lebesgue reference measures. Because both features derive from the same 50-stock return vector, this is **not a density for original returns**. There is no original-space polar Jacobian and no ordinary GMM or scalar log-magnitude model in this notebook. Training fits alone are scored on validation; validation selects configurations; saved fits are tested without refitting. Existing proxy-space results remain in their separate folder.
''')

code('''from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

cwd = Path.cwd().resolve()
choices = [cwd, cwd/'Spherical PCA', cwd/'Equities'/'Spherical PCA',
           cwd/'Kent mixture models'/'Equities'/'Spherical PCA',
           cwd/'Thesis'/'Kent mixture models'/'Equities'/'Spherical PCA']
root = next((path for path in choices if (path/'joint_pca_experiment.py').is_file()), None)
if root is None: raise FileNotFoundError('Open from the Spherical PCA folder or a parent folder.')
sys.path.insert(0, str(root))
import joint_pca_experiment as experiment
import joint_pca_report as report
import joint_pca_models as models

prepared = experiment.preview()
raw, sphere, tpca, angular_variance, ordinary_pca, euclidean_variance, angular_diagnostics = prepared
euclidean_diagnostics = experiment.euclidean_reconstruction(raw, ordinary_pca)
display(models.b.split_table({'equities': raw}))
print('Preview contains training and validation diagnostics only. Test remains sealed.')
''')

md(r'''## 1. Choose angular and Euclidean dimensions from training and validation diagnostics

The angular spectrum describes variance of spherical log-map coordinates, not raw returns. Its geodesic reconstruction error is measured against the original direction; the large-move and down-market subsets are defined by training thresholds. The Euclidean spectrum describes variance of centered return coordinates. Euclidean reconstruction RMSE is in daily log-return units per stock. Low-variance axes may still contain regime information, so variance thresholds are descriptive rather than automatic selectors. These plots do not use test observations.
''')

code('''fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout='constrained')
axes[0,0].bar(angular_variance.tangent_components,
              angular_variance.explained_angular_variance, color='#2878a9')
axes[0,0].set(xlabel='Angular eigenvalue index', ylabel='Share of training angular variance',
              title='Spherical tangent PCA eigenvalues')
axes[0,1].plot(angular_variance.tangent_components,
               angular_variance.cumulative_angular_variance, color='#2878a9')
axes[0,1].set(xlabel='Retained angular components k', ylabel='Cumulative training variance',
              title='Spherical direction: retained angular variance')
axes[1,0].bar(euclidean_variance.k, euclidean_variance.explained_variance,
              color='#c47b4a')
axes[1,0].set(xlabel='Euclidean eigenvalue index', ylabel='Share of training return variance',
              title='Ordinary PCA eigenvalues')
axes[1,1].plot(euclidean_variance.k,
               euclidean_variance.cumulative_explained_variance, color='#c47b4a')
axes[1,1].set(xlabel='Retained Euclidean components p', ylabel='Cumulative training variance',
              title='PCA scores: retained return variance')
plt.show()
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), layout='constrained')
for split_name, color in [('train','#2878a9'), ('validation','#c47b4a')]:
    a = angular_diagnostics[angular_diagnostics.split == split_name]
    e = euclidean_diagnostics[euclidean_diagnostics.split == split_name]
    axes[0].plot(a.tangent_components, a.p90_angle_degrees, color=color,
                 label=f'{split_name} overall')
    axes[0].plot(a.tangent_components, a.down_market_p90_degrees, color=color,
                 ls='--', label=f'{split_name} down-market')
    axes[1].plot(e.euclidean_components, e.reconstruction_rmse,
                 color=color, label=split_name)
axes[0].set(xlabel='Angular components k', ylabel='90th percentile error (degrees)',
            title='Direction reconstruction')
axes[1].set(xlabel='Euclidean components p', ylabel='Per-stock return RMSE',
            title='Return reconstruction')
for ax in axes: ax.legend(fontsize=8)
plt.show()
display(angular_diagnostics.round(4))
display(euclidean_diagnostics.round(6))
''')

md(r'''## 2. Set the two dimensions and the mixture count grid

Set both PCA dimensions and supply the initialization settings documented in the [Kent README](../../README.md). `TANGENT_COMPONENTS` ranges from 2 to 49 and produces a direction on $S^k$ with $k+1$ coordinates. `EUCLIDEAN_COMPONENTS` ranges from 1 to 50. Their sum cannot exceed 50. `MIXTURE_COMPONENTS` defaults to `[1, 3, 5, 10]` and accepts any nonempty list of distinct positive integers.

The preview reports empirical dependence between the selected tangent and Euclidean PCA coordinates. Large correlations can make the Gaussian conditional covariance small; the fit uses a fixed eigenvalue floor equal to the greater of $10^{-12}$ and $10^{-6}$ times the smallest retained *training* PCA variance. Covariance-floor hits are recorded. Inspect the parameter counts and compute budget before starting a long Kent search. Set these choices using training and validation diagnostics; test scores are not a basis for changing them.
''')

code('''TANGENT_COMPONENTS = None     # Your angular eigenvalue count k, e.g. 2.
EUCLIDEAN_COMPONENTS = None   # Your ordinary PCA eigenvalue count p, e.g. 3.
MIXTURE_COMPONENTS = [1, 3, 5, 10]
INITIALIZATION_SETTINGS = None  # Enter the seven settings in the Kent mixture models README.

if None in (TANGENT_COMPONENTS, EUCLIDEAN_COMPONENTS):
    display(Markdown('**Set both PCA dimensions above.**'))
else:
    k, p, component_grid = experiment.validate_choices(
        TANGENT_COMPONENTS, EUCLIDEAN_COMPONENTS, MIXTURE_COMPONENTS)
    joint_features = experiment.features(raw, sphere, tpca, ordinary_pca, k, p)
    planned = pd.DataFrame(experiment.specifications(k, p, component_grid))
    display(planned)
    print(f'Features: direction S^{k}, Euclidean PCA scores R^{p}; {len(component_grid)} K values.')
    for split_name in ('train', 'validation'):
        correlation, strongest = experiment.dependence(joint_features, split_name)
        print(f'{split_name} maximum absolute tangent/PCA correlation: {strongest:.3f}')
        if strongest >= .95:
            print('Strong cross-view dependence: inspect Gaussian covariance floor hits after fitting.')
    fig, ax = plt.subplots(figsize=(min(12, 3 + p), min(10, 3 + k)), layout='constrained')
    image = ax.imshow(correlation, vmin=-1, vmax=1, cmap='coolwarm', aspect='auto')
    ax.set(xlabel='Euclidean PCA component', ylabel='Tangent PCA component',
           xticks=range(p), xticklabels=range(1,p+1),
           yticks=range(k), yticklabels=range(1,k+1),
           title='Validation cross-view linear correlations')
    fig.colorbar(image, ax=ax, label='Pearson correlation')
    plt.show()
''')

md(r'''## 3. Fit, validate, and evaluate the four directional families

**The next cell triggers market-mixture fitting.** The normalizer gate runs first. All families at the same K use the same cylindrical partitions. Each cluster needs at least $\max(5,k+3)$ assigned training dates and a full-rank linked design. The ledgers record rejected seeds, available starts, and completed fits. The CPU fitting code records Gaussian, directional, and normalizer time separately.

Validation selects the best model within each family; the frozen saved fits are evaluated on the 1,350 test dates without refitting. The report includes same-$K$ and available within-10%-parameter-budget Kent/vMF comparisons, paired block-bootstrap intervals, runtime, and constraint diagnostics. A budget match is shown only when the declared $K$ list contains one. All log scores use the *same* $S^k\times\mathbb R^p$ feature space at the selected $(k,p)$. Raw scores and AIC/BIC do not compare across different feature dimensions or to the original-return models.
''')

code('''if None in (TANGENT_COMPONENTS, EUCLIDEAN_COMPONENTS):
    raise ValueError('Set k and p in Section 2 before running fits.')
output_folder, joint_features = experiment.run(
    TANGENT_COMPONENTS, EUCLIDEAN_COMPONENTS, MIXTURE_COMPONENTS, prepared=prepared,
    initialization_settings=INITIALIZATION_SETTINGS)
print('Completed isolated run:', output_folder)
scores, selections, contrasts = report.show(output_folder, raw, joint_features)
''')

md(r'''## 4. Interpret states and representation error

The next profiles use original 50-stock returns only to **describe same-date test states**; they are not next-day predictions. Component labels cannot be aligned across independent fits without an explicit matching analysis. Small effective test mass weakens a profile. Test reconstruction errors are revealed only after the fit and frozen test scoring.
''')

code('''if 'output_folder' not in globals():
    raise RuntimeError('Complete Section 3 first.')
profiles = report.state_profiles(output_folder, raw, joint_features)
_, test_tangent, test_angles = experiment.spca.tangent_coordinates(raw.test, sphere, tpca)
direction_errors = experiment.spca.angular_reconstruction(test_tangent, test_angles)
test_scores = ordinary_pca.transform(raw.test)
discarded = test_scores[:, EUCLIDEAN_COMPONENTS:]
display(pd.DataFrame([dict(
    angular_components=TANGENT_COMPONENTS,
    euclidean_components=EUCLIDEAN_COMPONENTS,
    test_median_direction_error_degrees=np.degrees(np.median(direction_errors[:, TANGENT_COMPONENTS-1])),
    test_p90_direction_error_degrees=np.degrees(np.quantile(direction_errors[:, TANGENT_COMPONENTS-1], .9)),
    test_per_stock_return_reconstruction_rmse=np.sqrt(np.mean(discarded**2)*discarded.shape[1]/raw.test.shape[1]) if discarded.size else 0.
)]).round(5))
''')

md(r'''## Interpretation boundaries

The fitted generalized Kent family enforces only the inherited one-sided shape constraint. Its stronger all-axis condition is diagnosed and may fail; a failure does not invalidate the normalized generalized Fisher–Bingham density but limits the elliptical Kent interpretation. Neither PCA step guarantees thin return tails or economically identified regimes. Since the two transformed views derive from one return vector, conditional Gaussian fits can become close to deterministic; inspect covariance-floor hits, accepted starts, and held-out scores. Do not compare these joint-feature log densities directly with the older proxy-vector, ordinary PCA, or raw-return density scores.
''')

book = nb.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name':'Thesis Kent SPCA (Python 3.11)',
                   'language':'python','name':'thesis-kent-spca'},
    'language_info':{'name':'python','version':'3.11'}})
nb.validate(book)
target = ROOT/'Kent_Equities_Spherical_PCA_Pilot.ipynb'
nb.write(book, target)
print('Built unexecuted notebook:', target)
