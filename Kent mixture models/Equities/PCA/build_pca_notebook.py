"""Build an unexecuted PCA equity notebook; no market model is fitted."""
from pathlib import Path
import nbformat as nb

ROOT=Path(__file__).resolve().parent
cells=[]
def md(value):cells.append(nb.v4.new_markdown_cell(value))
def code(value):cells.append(nb.v4.new_code_cell(value))

md(r'''# PCA equities: generalized Kent, vMF and GMM

This independent notebook projects the original 50-stock daily log-return vectors onto the top $k$ principal components. The first plot uses **training observations only**, so choose $k$ before fitting mixtures. The original chronological 60/20/20 split is retained. PCA is centered on the training mean, fitted on training, and applied unchanged to validation and test. There is no whitening.

The five families are Cartesian GMM, unlinked vMF–Gaussian, linked vMF–Gaussian, unlinked generalized Kent–Gaussian and linked generalized Kent–Gaussian. Linked means the component's log-magnitude mean depends linearly on direction. Each configuration uses up to four starts. The four directional families share the accepted cylindrical partitions at each K. Validation chooses configurations and test scores use saved training fits.
''')
code('''from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display,Markdown
cwd=Path.cwd().resolve()
choices=[cwd,cwd/'PCA',cwd/'Equities'/'PCA',cwd/'Kent mixture models'/'Equities'/'PCA',cwd/'Thesis'/'Kent mixture models'/'Equities'/'PCA']
root=next((p for p in choices if (p/'pca_experiment.py').is_file()),None)
if root is None:raise FileNotFoundError('Open from the PCA folder or a parent project folder.')
sys.path.insert(0,str(root));sys.path.insert(0,str(root.parent))
import pca_experiment as pilot
import equity_experiment as equity
import equity_report as report
raw=pilot.original_data()
display(equity.b.split_table({'equities':raw}))
print('Original dimension:',raw.train.shape[1])
''')
md(r'''## 1. Training explained variance

Bars show each principal component's fraction of **training** variance. The line shows cumulative variance. The 80%, 90% and 95% guides are descriptive, not automatic choices. High variance retention need not preserve regime information or optimize held-out density fit.
''')
code('''pca,variance=pilot.pca_preview(raw)
fig,axes=plt.subplots(1,2,figsize=(13,4.3),layout='constrained')
axes[0].bar(variance.k,variance.explained_variance,color='#2477a4')
axes[0].set(xlabel='Principal component',ylabel='Share of training variance',title='Individual explained variance')
axes[1].plot(variance.k,variance.cumulative_explained_variance,color='#187e65',marker='.',markersize=4)
for level in (.80,.90,.95):
    needed=int(variance.loc[variance.cumulative_explained_variance>=level,'k'].iloc[0])
    axes[1].axhline(level,color='gray',lw=.8,ls=':')
    axes[1].annotate(f'{int(level*100)}% at k={needed}',(needed,level),xytext=(5,4),textcoords='offset points',fontsize=8)
axes[1].set(xlabel='Retained components k',ylabel='Cumulative training variance',ylim=(0,1.03),title='Choose k before fitting')
plt.show()
display(variance.round(5))
''')
md(r'''## 2. Choose k and inspect the exact grid

Set `PCA_COMPONENTS` to an integer from **3 to 50** after reviewing the chart. Three dimensions ($S^2$ after normalization) are the minimum supported by the Kent normalizer. The following cell previews the transformed splits and grid; it does not fit mixture models.

With PCA dimension $d=k$, nominal parameter counts are vMF unlinked $(d+1)K+1$, vMF linked $(2d+1)K+1$, Kent unlinked $[d(d-1)/2+d]K+1$, Kent linked $[d(d-1)/2+2d]K+1$, and full GMM $[d+d(d+1)/2+1]K-1$. All families use the declared $K$ list. GMM uses full and diagonal covariance with fixed additive regularization $10^{-6}$, matching the numerical value of the directional models' scalar log-magnitude variance floor.
''')
code('''PCA_COMPONENTS = None  # Replace None with your selected integer, e.g. 5.
MIXTURE_COMPONENTS = [1, 3, 5, 10]
INITIALIZATION_SETTINGS = None  # Enter the seven settings in the Kent mixture models README.
if PCA_COMPONENTS is None:
    display(Markdown('**Choose PCA_COMPONENTS above before fitting.**'))
else:
    reduced=pilot.transformed_data(raw,pca,PCA_COMPONENTS)
    display(equity.b.split_table({'equities':reduced}))
    planned=pd.DataFrame(equity.specs(PCA_COMPONENTS,MIXTURE_COMPONENTS))
    display(planned.groupby('family').agg(K=('k',lambda s:sorted(set(s))),configurations=('id','size')))
    display(planned[['family','k','covariance','regularization','parameters']])
    print('Training variance retained:',variance.loc[PCA_COMPONENTS-1,'cumulative_explained_variance'])
''')
md(r'''## 3. Fit, select, test and visualize

The next cell is the **only mixture-fitting trigger**. It refuses to run until you set `PCA_COMPONENTS`. Before market fitting, a dimension-specific numerical gate checks the Kent normalizer against the analytic vMF limit, an independent contour calculation and finite-difference derivatives. Completed starts are cached individually and reused if interrupted.

The same-K, approximately matched parameter-budget and validation-winner views compare all five families where fits are admissible. Held-out scores are Cartesian densities of the **PCA coordinates**: if $z\in\mathbb R^k$, $u=z/\|z\|$ and $m=\log\|z\|$, then $\log p_Z(z)=\log p_{U,M}(u,m)-km$. The original 50-stock norm is not retained. Scores and AIC/BIC are comparable among models at the **same chosen k**, but cannot be compared directly with original-space 50-dimensional densities or across different PCA dimensions.

Training AIC/BIC use the training likelihood and training N. Test intervals use 1,500 paired circular block bootstrap draws with lengths 5, 20 and 60; resampling does not refit models. The report separates directional and conditional-magnitude scores and checks both the imposed one-sided $2\lambda_{\max}<\kappa$ relation and the stronger all-axis $2|\lambda_j|<\kappa$ condition. The fitted family is generalized Fisher–Bingham when the stronger condition fails.
''')
code('''if PCA_COMPONENTS is None:
    raise ValueError('Choose PCA_COMPONENTS in Section 2 before running this cell.')
output_folder,reduced=pilot.run(PCA_COMPONENTS,initialization_settings=INITIALIZATION_SETTINGS,
                                components=MIXTURE_COMPONENTS)
print('Completed run:',output_folder)
report.show(output_folder,data=reduced)
''')
md(r'''## Interpretation

Same-K comparisons hold the component count fixed; matched-budget comparisons hold nominal parameter count within 10%. These answer different questions. Kent's extra shape parameters can help directional fit or overfit. Four starts may miss local optima, especially at high K, and components need not be economic regimes. PCA can discard low-variance regime signals. Choosing k after seeing test scores would contaminate the test comparison.

This notebook keeps training-only fitted parameters, following the prior boundary-inclusive equity protocol. A production refit on training plus validation after configuration choice is a reasonable alternative, but would define a different fitted estimator and cannot be silently mixed into these results.
''')

book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (GMM environment)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}})
nb.validate(book)
nb.write(book,ROOT/'Kent_Equities_PCA_Pilot.ipynb')
print('Built unexecuted notebook:',ROOT/'Kent_Equities_PCA_Pilot.ipynb')
