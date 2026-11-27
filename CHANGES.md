# CHANGES.md: response to instructor feedback (Problem P42)

All numbers, tables and figures in the revised paper are now produced by `run_experiments.py`
(and `make_workflow_figure.py` for the workflow diagram) and assembled by `build_paper.py`.
Nothing is typed in by hand.

## Required revisions

1. **Synthetic ROC figure replaced.**
   `generate_all_plots.py` (which drew ROC curves from target AUC values and hard-coded the fairness
   bars) was deleted. Fig. 3 is now drawn from `predict_proba` / `decision_function` scores on the test
   set; Figs. 1, 4 and 5 are also computed from the data. Fig. 2 contains no numbers.
2. **Methods now match the code.** `run_experiments.py` implements 5-fold stratified CV
   (`GridSearchCV`) over the Table 2 grids, 1st/99th-percentile winsorisation and z-score scaling, all
   inside a scikit-learn `Pipeline`. Table 2 is written from the CV results.
3. **Leakage fixed.** The split is made first. Median imputation, winsorisation and scaling are
   fitted on training folds only. The test set is used once, after tuning.
4. **Contradictory / overstated claims corrected.** Direction statements (e.g. thin-file vs scored
   default rate) are generated from the computed values and include a confidence interval. "Proves
   unlawful" and "unwarranted" were removed. The four-fifths rule is described as a US screening
   heuristic, and thin-file status as a proxy, not a protected attribute. "High discriminative power"
   was replaced with "modest".
5. **Uncertainty added.** Table 2 reports CV mean ± sd (AUC, recall, F1 in the CSV). Tables 3 and 4
   report 95% bootstrap CIs for test metrics, subgroup rates and DIR, plus a paired bootstrap test of
   logistic regression vs MLP.
6. **Missing analysis added.** Fig. 4 shows feature-target correlations and default rate by LTV decile; Section 6.2
   reports logistic-regression coefficients; a Limitations section was added; missing Employment.Type is
   its own category (explicit indicator) with the reason stated; Section 6.4 adds an ablation without the
   bureau score and thin-file flag.
7. **Outputs provided.** `outputs/` holds the metric tables (CSV), `paper_numbers.json`,
   `predictions_test.csv.gz` (test-set scores for every model) and all figures. The success criterion is
   stated in Section 4.

## Minor revisions

- Abstract shortened (under 250 words); "seven classifiers" corrected to six classifiers plus two baselines.
- Kaggle link, licence and access date are in the text (Section 3 and Declarations).
- Equations for class weights, metrics and DIR are given in Section 4; the prediction moment (loan
  sanction) is stated in Section 3.
- Tables and figures are numbered, captioned and cited in the text (note: sections now numbered 6.1-6.4).
- Stray "L&T;" typo fixed; template wording removed.

## Integrity and reproducibility checklist

- **Real outputs only:** done (see items 1-3).
- **Template placeholders:** removed; `build_paper.py` refuses to build until licence, access date and
  AI statement are filled in.
- **References:** 24 entries (was 6), 8 published 2020 or later, with DOIs where they exist. TO DO before submitting: verify each one on Google Scholar and
  fix any detail that differs.
- **Data:** licence and download instructions are in the paper and README (`train.csv` is not redistributed).
- **Code:** README run steps, `requirements.txt`, saved outputs; run end to end from a fresh clone.
- **AI-use statement:** rewritten to say specifically which tools were used and for what.
- **Originality:** similarity checked with Turnitin/DrillBit: ___ % (fill in).
