# Ionic Liquids Property Prediction — Machine Learning Models

Two QSPR/QSAR models that predict properties of ionic liquids (ILs) directly from their SMILES strings,
using RDKit molecular descriptors and polynomial ElasticNet regression tuned with Bayesian optimization (Optuna).

| Model | Notebook | Training database | Target | Trained model |
|---|---|---|---|---|
| Li extraction efficiency (QSPR) | `QSPR_Li.ipynb` | `Li_data.xlsx` (191 rows, sheet `Sheet1`) | Li extraction efficiency, % (`ExtraPer`) | `Li-best_model.joblib` |
| IPC-81 cytotoxicity (QSAR) | `QSAR_IPC81.ipynb` | `Eco1-mid.xlsx` (237 rows, sheet `learn_regression`) | IPC-81 cytotoxicity, EC50-based value (`ExtraPer`; the notebook prints the equation as pEC50) | `Eco-best_model.joblib` |

## Repository contents

```
ionic-liquids-ml/
├── QSPR_Li.ipynb            # Li extraction efficiency model
├── QSAR_IPC81.ipynb         # IPC-81 cytotoxicity model
├── Li_data.xlsx             # Training database for the Li model
├── Eco1-mid.xlsx            # Training database for the IPC-81 model
├── Li-best_model.joblib     # Saved Li model (model + preprocessors + train/val/test split)
├── Eco-best_model.joblib    # Saved IPC-81 model (model + preprocessors + train/val/test split)
├── requirements.txt         # Exact environment used (Python 3.6.13, Windows)
├── license_file.txt         # MIT License
└── readme.md
```

The notebooks read the databases and models by relative path, so keep all files in the same folder.

## Databases

Both Excel files share the same three columns:

| Column | Content |
|---|---|
| `chemical_name` | IL name (label only, not used by the models) |
| `smiles` | SMILES of the IL (cation and anion) |
| `ExtraPer` | Target value (Li extraction efficiency, or IPC-81 toxicity) |

## Method

1. **Descriptors** — 67 RDKit descriptors per IL (Kappa shape indices, Chi connectivity, PEOE_VSA, EState_VSA, TPSA, Crippen logP/MR, atom and bond counts, etc.).
2. **Preprocessing** — 3σ outlier filter on the target, median imputation, standardisation, quantile transformation of the target.
3. **Feature selection** — mutual information and Pearson correlation combined with a decision-tree complexity score; the most important, least complex descriptors are kept (5 for each model).
4. **Model** — ElasticNet on polynomial terms of the selected descriptors; `alpha`, `l1_ratio` and polynomial degree are tuned with Optuna and checked with nested cross-validation.
5. **Validation** — train/validation/test split saved with the model, learning curve, extrapolation test, Williams plot (applicability domain).

## Results (from the saved notebook runs)

| | Li extraction (QSPR) | IPC-81 toxicity (QSAR) |
|---|---|---|
| Selected descriptors | EState_VSA8, Chi1v, heavy_atom_count, PEOE_VSA14, heteroatom_count | PEOE_VSA6, rotatable_bonds, EState_VSA8, EState_VSA9, heavy_atom_count |
| Polynomial degree | 3 | 2 |
| Training R² / RMSE | 0.811 / 0.123 | 0.838 / 0.118 |
| Validation R² / RMSE | 0.775 / 0.142 | 0.752 / 0.142 |
| Test R² / RMSE | 0.773 / 0.145 | 0.784 / 0.134 |
| Extrapolation test R² / RMSE | 0.792 / 0.145 (19 ILs) | 0.875 / 0.106 (24 ILs) |

## Quick start

```bash
conda create -n ilml python=3.6.13
conda activate ilml
pip install -r requirements.txt
jupyter notebook
```

Open either notebook and run the cell. The program is interactive:

- `Do you want to manually specify features for training? (y/n)` — `n` uses automatic feature selection.
- `Found a previously saved model. Do you want to load it? (y/n)` — `y` loads the `.joblib` model and reproduces the results above; `n` retrains from scratch (Optuna, can take up to about an hour).
- `Do you want to predict ... using the trained model? (y/n)` — `y` predicts new ILs from an Excel file with a `smiles` column (default names: `new IL data.xlsx` for the Li model, `amino IL solubility.xlsx` for the IPC-81 model).

Figures (parity plots, learning curve, feature importance vs. complexity, Williams plot) are written as PNG files next to the notebook.

`requirements.txt` lists every pip package of the conda environment the models were trained in (Python 3.6.13 on Windows 64-bit; key packages: scikit-learn 0.24.2, numpy 1.19.5, pandas 1.1.5, scipy 1.5.4, rdkit-pypi 2021.9.4, Optuna 3.0.6, joblib 1.1.1, matplotlib 3.3.4, seaborn 0.11.2, openpyxl 3.1.3). The base tools came from conda: pip 21.2.2, setuptools 58.0.4, wheel 0.37.1. Both `.joblib` files were saved with scikit-learn 0.24.2; loading them with another scikit-learn version may fail or give different results. The list was exported on Windows, so `pywin32`, `pywinpty` and `wincertstore` only install on Windows; remove those three lines on Linux or macOS. `adjustText` and `SQLAlchemy` are installed from source packages.

## Citation

```bibtex
@software{ionic_liquids_ml,
  author = {Kuo, Jui-An},
  title  = {Ionic Liquids Property Prediction Machine Learning Models},
  year   = {2026},
  url    = {https://github.com/lulala0208/ionic-liquids-ml}
}
```

## License

MIT License — see [license_file.txt](license_file.txt).

## Contact

Kuo, Jui-An — lulala0208@gmail.com

This model is intended for academic research. Validate it independently before any industrial use.
