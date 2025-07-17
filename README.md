# HDTMM (Heterogeneous Data Type Mixture Model)

**Version:** 0.2.0

A flexible Python toolkit for mixture‐modeling heterogeneous multivariate data with missingness.  
HDTMM lets you define custom per‐variable component distributions, fit a latent‐mixture model via EM, sample synthetic data, compute KL‐based variable importance, and perform conditional prediction/sampling.
It also includes an interactive Streamlit dashboard for exploratory analysis.

---

## Table of Contents

- [Features](#features)  
- [Installation](#installation)  
- [Quickstart](#quickstart)  
- [Command‐Line Scripts](#command‐line-scripts)  
- [Interactive Dashboard](#interactive-dashboard)
- [API Reference](#api-reference)  
  - [Model Definition](#model-definition)  
  - [HDTMM Class](#hdtmm-class)  
  - [Distributions](#distributions)  
- [Examples](#examples)  
- [Development & Testing](#development--testing)  
- [License](#license)  

---

## Features

- ✔️ Arbitrary per‐variable component distributions  
- ✔️ Built‐in support for missingness
- ✔️ EM‐based parameter estimation with BIC calculation  
- ✔️ Synthetic data sampling  
- ✔️ KL‐divergence based variable importance  
- ✔️ Conditional prediction & sampling  
- ✔️ Simple CLI (`example.py`) for demonstration  
- ✔️ Interactive Streamlit dashboard for:
  - Mixture‐weight overview (pie chart)  
  - Data preview & per‐cluster distributions  
  - Variable‐wise KL‐divergence visualizations  
  - Conditional prediction UI

---

## Installation

1. Clone the repository
```bash
   git clone https://github.com/your-org/hdtmm.git
   cd hdtmm
```
2. Install dependencies
```bash
   pip install numpy pandas scipy
```
3. (Optional) Install as a package
```bash
   pip install -e .
```
4. If you want to use the dashboard, also install:
```bash
   pip install streamlit plotly scikit-learn
```
---

## Quickstart
```python
from pathlib import Path
import pandas as pd

from hdtmm.model import HDTMM
from example import get_model_def, build_ground_truth, sample_and_save, fit_model

# 1) Define model schema
model_def = get_model_def()

# 2) Build a ground-truth HDTMM and sample synthetic data
true_model = build_ground_truth(model_def)
df = sample_and_save(true_model, n_samples=5000, seed=42, output_csv=Path("data.csv"))

# 3) Fit a fresh HDTMM via EM
est_model = fit_model(
    model_def,
    data=df,
    n_components=true_model.M,
    tol=1e-6,
    max_iter=200,
    seed=42,
    verbose=True
)

# 4) Inspect results
print("Estimated mixing weights:", est_model.initial_pi)
print("Final log‐likelihood:", est_model.ll_)
print("BIC:", est_model.bic_)
```
---

## Command‐Line Scripts

The `example.py` script bundles a complete workflow:
```bash
usage: example.py [-h] [--n_samples N_SAMPLES] [--seed SEED]
                  [--tol TOL] [--max_iter MAX_ITER] [--csv CSV]
                  [--verbose]

Example HDTMM workflow

optional arguments:
  -h, --help           show this help message and exit
  --n_samples N_SAMPLES
                       Number of data points to sample (default: 10000)
  --seed SEED          Random seed for reproducibility (default: 1)
  --tol TOL            EM convergence tolerance on π (default: 1e-6)
  --max_iter MAX_ITER  Max EM iterations (default: 500)
  --csv CSV            Path to write sampled data CSV (default: ex_data.csv)
  --verbose            Show EM log-likelihood per iteration
```
**Example run:**
```bash
python example.py --n_samples 2000 --seed 123 --verbose
```
---

## Interactive Dashboard

HDTMM includes a Streamlit‐based dashboard (`dashboard.py`) for interactive exploration of your fitted model and data.

### Features

- **Mixture Weights Pie Chart**  
  Visualize estimated π across clusters.  
- **Model Summary**  
  Display final log-likelihood & BIC.  
- **Data Preview**  
  Show first 10 rows of your CSV.  
- **Per‐Cluster Distributions**  
  - Categorical: bar charts of probabilities  
  - Ordered: pmf histograms  
  - Continuous/Inflated: histograms or density overlays  
- **KL Posterior Split**  
  Compute and plot average KL divergence for each variable (compared to full‐data posterior).  
- **Conditional Prediction UI**  
  Select a subset of variables and view conditional expectations of the remaining variables.

### Usage

1. Ensure your model is pickled (e.g. `my_hdtmm.pkl`) and your data CSV is available (e.g. `data.csv`).  
2. Launch the dashboard:
```bash
   streamlit run dashboard.py
```
3. In the sidebar:
   - Enter the path to your pickled model.  
   - Enter the path to your data CSV.  
   - Click **Load model & data**.  
4. Explore:
   - Select a variable to see per‐cluster distributions.  
   - Click **Run KL Split** for variable importance.  
   - Use **Given variables** multiselect to perform conditional predictions.

---

## API Reference

### Model Definition

Each variable is specified as:
```python
var_name: (DistributionClass, min_value, max_value, direction_flag)
```
- `DistributionClass`: one of the built-in classes (see [Distributions](#distributions))  
- `min_value`, `max_value`: for discretized/ordered dists (or `None`)  
- `direction_flag`: reserved for future extensions  

You can also load from a semicolon‐separated text file:
```python
from hdtmm.model import HDTMM
model = HDTMM.from_file("schema.def", M=3)
```
---

### HDTMM Class
```python
class HDTMM:
    def __init__(self, model_def: Dict[str, tuple], M: int)
    @classmethod
    from_file(path: str, M: int)
    init_params(data: pd.DataFrame, seed: int = None)
    fit(
        data: pd.DataFrame,
        tol: float = 1e-4,
        max_iter: int = 500,
        verbose: bool = False,
        seed: int = None
    )
    sample(N: int, seed: int = None) -> pd.DataFrame
    e_step(data: pd.DataFrame) -> np.ndarray
    m_step(data: pd.DataFrame, R: np.ndarray)
    log_likelihood(data: pd.DataFrame) -> float
    conditional_posterior(data: pd.DataFrame, given: list) -> np.ndarray
    conditional_predict(data: pd.DataFrame, given: list) -> pd.DataFrame
    conditional_sample(data: pd.DataFrame, given: list, seed: int = None) -> pd.DataFrame
    kl_posterior_split(data: pd.DataFrame) -> Tuple[float, Dict[str, float]]
    save(path: str)
    load(path: str)
```
| Method                       | Description                                                                 |
|------------------------------|-----------------------------------------------------------------------------|
| `init_params`                | Randomly initialize π and component parameters                              |
| `fit`                        | EM algorithm to estimate π and component parameters                         |
| `sample`                     | Draw synthetic samples from the fitted mixture                              |
| `conditional_predict`        | Compute E[x_rem \| x_given] for remaining variables                         |
| `conditional_sample`         | Sample from p(x_rem \| x_given)                                              |
| `kl_posterior_split`         | Compute per‐variable KL divergences and full‐data entropy                   |
| `save` / `load`              | Pickle‐based model persistence                                              |

---

### Distributions

HDTMM ships with these `Distribution` subclasses:

| Class                      | Support                  | Parameters                                    |
|----------------------------|--------------------------|-----------------------------------------------|
| `CategoricalDist`          | finite categories        | missp, probs (category→p)                     |
| `OrderedDist`              | integers in [minv,maxv]  | missp, μ, var                                 |
| `RealDist`                 | ℝ                        | missp, μ, var                                 |
| `ZeroInflatedGammaDist`    | {0} ∪ (0,∞)              | missp, p_zero, shape (k), scale (θ)           |
| `InflatedLogisticDist`     | {1} ∪ (0,1)              | missp, p_one, μ (logit mean), var (logit var) |

Each distribution implements:
- `initialize_components(data, M, rng)`  
- `loglike(data, miss_inform=True)`  
- `m_step(data, resp)`  
- `sample(rng, size)`  
- `mean()`

---

## Examples

1. **Variable Importance**
```python
   kl_full, kl_each = est_model.kl_posterior_split(df)
   print("Full data KL:", kl_full)
   for var, kl in kl_each.items():
       print(f"{var}: {kl:.4f}")
```
2. **Conditional Sampling**
```python
   # Given var1 & var2, sample var3 & var4
   cond_df = pd.DataFrame({
       "var1": ["A", "B", "A"],
       "var2": [0.0, 3.2, 1.1]
   })
   sampled = est_model.conditional_sample(cond_df, given=["var1", "var2"], seed=0)
   print(sampled)
```
---

## Development & Testing

- Ensure Python ≥ 3.7  
- Dependencies: `numpy`, `pandas`, `scipy`  
- Run existing examples under `example.py`  
- To add unit tests, consider `pytest` or `unittest` frameworks  

---

## Citation

The following publication contains additional details about this modeling approach:

Kaplan, Alan D., Qi Cheng, Kadri Aditya Mohan, Lindsay D. Nelson, Sonia Jain, Harvey Levin, Abel Torres-Espin, et al. 2021. “Mixture Model Framework for Traumatic Brain Injury Prognosis Using Heterogeneous Clinical and Outcome Data.” IEEE Journal of Biomedical and Health Informatics (July). https://doi.org/10.1109/JBHI.2021.3099745.


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details

LLNL-CODE-861864

