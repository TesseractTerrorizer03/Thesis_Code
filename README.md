# Financial Regime Modeling with Gaussian and Directional Mixtures

This thesis project studies whether representing the macroeconomic backdrop on a sphere improves how financial regimes describe cross-asset returns. The Bloomberg panel combines nine daily return series with the latest available vintages of U.S. growth (CFNAI) and three-month annualized core PCE inflation. It contains 5,218 trading dates, split chronologically into 3,130 training, 1,044 validation, and 1,044 test dates.

## Modeling approaches

| Model | Regime component |
| --- | --- |
| Gaussian mixture (GMM) | A multivariate Gaussian over all 11 features, with full covariance allowing dependence between macro readings and returns. |
| Gaussian–von Mises–Fisher (vMF) | A Gaussian return block and a rotationally symmetric distribution for the macroeconomic direction. |
| Gaussian–Kent | The same Gaussian return block with a directional distribution that can stretch along one tangent axis and narrow along the other. |

The directional models use inverse stereographic projection to map the two scaled macroeconomic gaps onto the unit sphere. CFNAI of zero and core PCE inflation of 2% map to the north pole. The resulting cylindrical representation is **ℝ⁹ × S²**. In the **unlinked** fits, macro readings change the conditional probabilities of the regimes. In the **linked** fits, the same readings also enter a regression for the expected returns within each regime. Both model families and the GMM are fitted to raw returns and to returns divided by their training-period standard deviations.

The **Eleven_Features** experiment provides a same-panel comparison with an earlier directional approach. It models the unit direction of the entire 11-feature vector and its log magnitude. [Eco-vMF implementation](Bloomberg%20Data/Eco-vMF/) · [Eleven_Features implementation](Bloomberg%20Data/Eleven_Features/)

## Main results

The report compares three-regime fits with four starts per specification. Three regimes capture the initial improvement in training AIC and BIC and give a common basis for interpreting the fitted regimes. Validation selects the covariance specification and test likelihood measures held-out performance. Density corrections put the joint and conditional log scores in the original feature units.

- **Unlinked Gaussian–vMF had the highest test likelihood** with either return treatment. At three regimes with volatility-adjusted returns, it gained **0.972 nats per date** jointly and **0.520 nats per date** on returns given macro relative to the three-regime GMM. [Held-out model comparison](Bloomberg%20Data/Eco-vMF/Compare_Trained_Models.ipynb)
- **Within-regime linkage improved training likelihood and lowered test likelihood.** The unlinked advantage was about **0.03–0.04 nats per date** on test, driven mainly by the conditional return score. The gap was largest in the least frequent regime. The same analysis covers event windows and verifies the Kent constraints for the retained spherical fits. [Training criteria, linkage, and Kent diagnostics](Bloomberg%20Data/Trained_Model_Analysis.ipynb)
- The cluster notebook visualizes the macroeconomic sphere and reports fitted annualized means and volatilities alongside summaries of the test dates assigned to each regime. [Cluster visualization and return profiles](Bloomberg%20Data/Eco-vMF/Visualize_Clusters.ipynb)

## Reproducing the Bloomberg experiments

Run these commands from `Bloomberg Data/Eco-vMF` with Python 3.9–3.12 and Slurm access.

```bash
python3 -m venv .venv
export ECO_PYTHON="$PWD/.venv/bin/python"
"$ECO_PYTHON" -m pip install -r requirements.txt
"$ECO_PYTHON" dataset.py \
  --bloomberg "../Project_Data.xlsx - Daily_Raw_Data.csv" \
  --vintages "../economic_indicators_vintages.csv"

training_job=$(sbatch --parsable train.sbatch)
sbatch --dependency="afterok:${training_job%%;*}" evaluate.sbatch
```

Evaluation writes the reports used by the notebooks to `results/full/report/` and training writes checkpoints to `results/full/shards/`. Run the same workflow from `Bloomberg Data/Eleven_Features` to generate its comparison inputs, then run `"$ECO_PYTHON" compare.py --eco ../Eco-vMF` from that directory. The analysis notebooks also use Jupyter and Matplotlib.
