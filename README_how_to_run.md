## 12. How to Run the Project

### Requirements
Python 3.10+ and the packages in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
python -m pip install python-docx        # only for build_paper.py
```

### Dataset setup
`train.csv` is not in the repository. Download it from Kaggle
(https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction; check the licence on that
page) and place it next to `run_experiments.py`.

### Run (end to end, from a fresh clone)
```bash
python run_experiments.py            # tuning, test evaluation, fairness audit -> outputs/   (slow: about 15-40 min)
python make_workflow_figure.py       # Fig. 2 -> outputs/fig2_workflow.png
python build_paper.py                # -> Vehicle_Loan_Default_Paper_Revised.docx (edit the TODO fields first)
```
`python run_experiments.py --quick` is a 20k-row smoke test and must not be used for the paper.

### What is saved in `outputs/`
`table2_cv_tuning.csv`, `table3_test_metrics.csv`, `table4_fairness.csv`, `table5_fairness_ablation.csv`,
`lr_coefficients.csv`, `eda_*.csv`, `missingness.csv`, `predictions_test.csv.gz` (test scores of every
model), `paper_numbers.json`, and figures `fig1`-`fig5`.

All results use a fixed seed (42). Every figure and number in the paper comes from these files.
