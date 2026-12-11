"""Generate both unexecuted vMF/GMM marginal comparison notebooks."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parent


def build(kind, folder, filename, *, update_reports=False):
    spherical = kind == "spherical"
    variable = "TANGENT_COMPONENTS" if spherical else "PCA_COMPONENTS"
    geometry = (
        "Training-fitted Geomstats tangent PCA compresses the normalized return direction to "
        r"$q\in S^k$. The Gaussian feature $z$ is the complete 50-stock log-return vector."
        if spherical else
        r"Direction $q=x/\lVert x\rVert_2$ stays on $S^{49}$. The Gaussian feature $z$ is the first $p$ "
        "ordinary PCA scores, centered on the training mean and unwhitened."
    )
    reconstruction = "median_angle_degrees" if spherical else "rmse"
    units = "Median geodesic error (degrees)" if spherical else "Return reconstruction RMSE"
    cells = [
        nb.v4.new_markdown_cell(
            f"# {folder} equity features · vMF–Gaussian versus GMM\n\n{geometry}\n\n"
            "Both GMM variants and both vMF variants are evaluated on the **same Euclidean marginal** "
            "$p(z)$. Validation chooses configurations and test uses the saved training fits. "
            "The original chronological splits are retained.\n"),
        nb.v4.new_code_cell(f"""from pathlib import Path
import json
import sys
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

here = Path.cwd().resolve()
anchors = (here, *here.parents)
paths = [p for a in anchors for p in (a, a/'Equities', a/'Kent mixture models'/'Equities')]
root = next(p for p in paths if (p/'marginal_equity_experiment.py').is_file())
sys.path.insert(0, str(root))
import marginal_equity_experiment as experiment

prepared = experiment.preview({kind!r})
display(experiment.b.split_table({{'equities': prepared.raw}}))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), layout='constrained')
axes[0].plot(prepared.spectrum.components, prepared.spectrum.cumulative_variance, marker='.')
axes[0].set(xlabel='Retained projection components', ylabel='Cumulative training explained variance')
for split, rows in prepared.reconstruction.groupby('split'):
    axes[1].plot(rows.components, rows[{reconstruction!r}], label=split)
axes[1].set(xlabel='Retained projection components', ylabel={units!r})
axes[1].legend()
plt.show()
display(prepared.reconstruction)
"""),
        nb.v4.new_markdown_cell(
            "## Choose projection and mixture sizes\n\n"
            "Choose the projection from the diagnostics above and provide a list of mixture counts. "
            "Each directional fit uses up to four valid, shared cylindrical K-means++ partitions. "
            "The two GMMs use Euclidean Lloyd K-means on the same Gaussian features. "
            "Initializer eigenvalue scaling is separate from the Gaussian fitting regularization."),
        nb.v4.new_code_cell(f"""{variable} = None  # Set the number of projection components.
MIXTURE_COMPONENTS = None  # Set an explicit list of K values.
INITIALIZATION_SETTINGS = {{
    'covariance_floor': 'absolute',
    'cancellation_threshold': 1e-6,
    'seed_strategy': 'kmeans++',
    'max_iterations': 100,
    'max_attempts': 40,
    'duplicate_tolerance': 1e-10,
    'iteration_limit': 'reject',
}}

if {variable} is not None and MIXTURE_COMPONENTS is not None:
    dimension = experiment.check_dimension(prepared, {variable})
    components = experiment.ci.component_grid(MIXTURE_COMPONENTS)
    q, z = experiment.features(prepared, dimension, 'train')
    display(pd.DataFrame(experiment.specifications(components, q.shape[1], z.shape[1])))
"""),
        nb.v4.new_markdown_cell(r"""## Fit and score the Euclidean marginal

The unlinked Gaussian mean is $a_j$. The linked Gaussian mean is $a_j+B_jq$. Both vMF variants fit a joint working model with shared full Gaussian covariance. GMM uses full or diagonal component-specific covariance. GMM adds $10^{-6}$ to its covariance diagonal, while vMF–Gaussian floors Gaussian covariance eigenvalues at $10^{-6}$.

The GMM and unlinked marginals are exact. The linked marginal averages the Gaussian density over vMF draws and pools the averages before taking logs. Validation decides the integration budget and selects fits. Test integration error and paired block intervals measure different sources of uncertainty. The block intervals hold the fitted models and numerical integration fixed.

The marginal AIC/BIC use training $p(z)$ and count every fitted parameter. For vMF this includes the $K-1$ weights, $K(d-1)$ mean-direction parameters and one shared concentration in addition to Gaussian parameters, where $d$ is the ambient direction dimension. These are plug-in comparisons because EM fits the directional families jointly.
"""),
        nb.v4.new_code_cell(f"""if {variable} is None or MIXTURE_COMPONENTS is None:
    raise ValueError('Set the projection dimension and MIXTURE_COMPONENTS above.')
output = experiment.run(prepared, {variable}, MIXTURE_COMPONENTS, INITIALIZATION_SETTINGS)
print('Saved run:', output)
"""),
        nb.v4.new_markdown_cell(
            "## Fit diagnostics\n\nRun this cell to review initialization, convergence, and numerical integration."),
        nb.v4.new_code_cell("""output = Path(output)
starts = pd.read_csv(output/'starts.csv')
frozen = json.loads((output/'frozen_selection.json').read_text())
display(pd.DataFrame(frozen['history']))
display(pd.read_csv(output/'search.csv'))
display(starts)
for audit in sorted((output/'fits').glob('initialization_K*.json')):
    info = json.loads(audit.read_text())
    attempts = pd.DataFrame(info['attempts'])
    if not attempts.empty:
        print(audit.stem)
        display(attempts[['seed', 'rejection_reason', 'cluster_counts', 'design_condition_numbers']])
"""),
        nb.v4.new_markdown_cell(
            "## Marginal scores and comparison line plots\n\n"
            "The gain plots always subtract unlinked from linked vMF, or GMM from vMF. "
            "Bars are paired 95% intervals from 20-session blocks. Circles mark equal parameter counts "
            "in the budget panels, and diamonds mark matches within 10%. Orange outlines flag "
            "unresolved numerical integration."),
        nb.v4.new_code_cell("""output = Path(output)
scores = pd.read_csv(output/'scores.csv')
selected = pd.read_csv(output/'selections.csv')
comparisons = pd.read_csv(output/'comparisons.csv')
ranking = selected[selected.view == 'best_in_grid'].merge(
    scores, on=['id', 'family', 'checkpoint']).sort_values('test_marginal_log_score', ascending=False)
display(ranking)
display(scores)

if not scores.empty:
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    for family, rows in scores.sort_values('K').groupby('family'):
        ax.plot(rows.K, rows.test_marginal_log_score, marker='o', label=family)
    ax.set(xlabel='Mixture components K', ylabel='Test marginal log score (nats/date)',
           title='Marginal likelihood by mixture size', xticks=sorted(scores.K.unique()))
    ax.legend()
    plt.show()

pairs = [
    ('vMF linked', 'vMF unlinked'),
    ('vMF linked', 'GMM full'), ('vMF unlinked', 'GMM full'),
    ('vMF linked', 'GMM diagonal'), ('vMF unlinked', 'GMM diagonal'),
]
by_fit = scores.set_index('checkpoint')
plot_rows = []
for row in comparisons[comparisons.block.eq(20)].itertuples():
    if row.view.startswith('same_K_'):
        match = 'Same K'
    elif row.view.startswith('budget_'):
        match = 'Matched parameter budget'
    else:
        continue
    left, right = by_fit.loc[row.candidate], by_fit.loc[row.reference]
    low, high, gain = row.lower, row.upper, row.gain
    if (right.family, left.family) in pairs:
        left, right = right, left
        low, high, gain = -high, -low, -gain
    if (left.family, right.family) not in pairs:
        continue
    if match == 'Matched parameter budget' and max(left.parameters, right.parameters) > 1.1*min(left.parameters, right.parameters):
        continue
    plot_rows.append(dict(match=match, comparison=f'{left.family} − {right.family}',
                          candidate=left.name, reference=right.name,
                          candidate_K=left.K, reference_K=right.K,
                          candidate_parameters=left.parameters, reference_parameters=right.parameters,
                          x=left.K if match == 'Same K' else (left.parameters+right.parameters)/2,
                          exact_budget=left.parameters == right.parameters,
                          gain=gain, lower=low, upper=high, integration_se=row.integration_se,
                          unresolved=row.test_integration_unresolved or row.validation_integration_unresolved))

plot_data = pd.DataFrame(plot_rows, columns=[
    'match', 'comparison', 'candidate', 'reference', 'candidate_K', 'reference_K',
    'candidate_parameters', 'reference_parameters', 'x', 'exact_budget', 'gain',
    'lower', 'upper', 'integration_se', 'unresolved']).drop_duplicates(['match', 'candidate', 'reference'])
display(plot_data.drop(columns='x').sort_values(['match', 'comparison', 'candidate_K']))

fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
for (row, col), ax in zip(((0, 0), (0, 1), (1, 0), (1, 1)), axes.flat):
    match = ('Same K', 'Matched parameter budget')[col]
    title = ('Linked vs unlinked vMF', 'vMF vs GMM')[row]
    contrasts = pairs[:1] if row == 0 else pairs[1:]
    for i, (left, right) in enumerate(contrasts):
        label = f'{left} − {right}'
        data = plot_data[(plot_data.match == match) & (plot_data.comparison == label)].sort_values('x')
        if data.empty:
            continue
        color = f'C{i}'
        ax.plot(data.x, data.gain, color=color, label=label)
        for point in data.itertuples():
            ax.vlines(point.x, point.lower, point.upper, color=color, alpha=.65)
            marker = 'o' if match == 'Same K' or point.exact_budget else 'D'
            ax.scatter(point.x, point.gain, marker=marker, color=color,
                       edgecolors='darkorange' if point.unresolved else color,
                       linewidths=1.6 if point.unresolved else .5, zorder=3)
    ax.set(title=f'{title} · {match}',
           xlabel='Mixture components K' if col == 0 else 'Mean parameter count of the pair',
           ylabel='Paired test gain (nats/date)')
    ax.axhline(0, color='gray', linewidth=1)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
        if col == 0:
            ax.set_xticks(sorted(plot_data.loc[plot_data.match.eq('Same K'), 'x'].unique()))
    else:
        ax.text(.5, .5, 'No eligible comparison in saved results', ha='center', transform=ax.transAxes)
plt.show()
"""),
        nb.v4.new_markdown_cell(
            "## Interpretation\n\n" + (
                "The projected direction is a deterministic function of the raw return vector used as the Gaussian feature. "
                if spherical else
                "Given the full return direction, PCA scores vary along the projected radial line. "
            ) + "This shared source can produce nearly singular conditional covariance and a difficult linked marginal integral. "
            "Inspect covariance-floor hits, linked design conditioning, and the integration diagnostics. "
            "The numerical uncertainty estimate can itself miss a narrow region of high density. "
            "Compare marginal log scores within one notebook and projection dimension. Raw-return and PCA-score "
            "densities are on different spaces.")
    ]
    notebook = nb.v4.new_notebook(cells=cells,metadata={
        "kernelspec": {"display_name": "Thesis Kent SPCA (Python 3.11)",
                       "language": "python", "name": "thesis-kent-spca"}})
    nb.validate(notebook)
    target = ROOT / folder / filename
    if update_reports:
        previous = nb.read(target, as_version=4)
        start = next(i for i, cell in enumerate(previous.cells)
                     if cell.source.startswith(("scores = pd.read_csv", "## Fit diagnostics")))
        end = next(i for i, cell in enumerate(previous.cells) if cell.source.startswith("## Interpretation"))
        previous.cells[start:end] = cells[6:10]
        nb.validate(previous)
        notebook = previous
    nb.write(notebook,target)
    return target


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-reports", action="store_true")
    update = parser.parse_args().update_reports
    print(build("spherical", "Spherical PCA", "Equities_SPCA_Direction_Raw_Returns_vMF_GMM.ipynb",
                update_reports=update))
    print(build("pca", "PCA", "Equities_Raw_Direction_PCA_Scores_vMF_GMM.ipynb", update_reports=update))
