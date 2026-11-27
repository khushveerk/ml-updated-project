"""
Builds the revised paper (Word .docx) from the outputs of run_experiments.py.

Every number, table and figure in the paper is read from ./outputs/, so the
text can never drift from the code. Run order:
    python run_experiments.py
    python make_workflow_figure.py
    python build_paper.py            # -> Vehicle_Loan_Default_Paper_Revised.docx
Then open the .docx, check it, and export to PDF (paper.pdf).

Needs: pip install python-docx
"""
import json
import os
import sys

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


AUTHOR = "Khushveer Kaur"
ROLL_NO = "24020570052"
SUPERVISOR = "prof. Nikhil Kumar"
GITHUB_URL = "https://github.com/khushveerk/Vehicle-Loan-Default-Prediction"
KAGGLE_URL = "https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction"
DATASET_LICENCE = "Other (specified in description)"
ACCESS_DATE = "26 November 2026"
AI_STATEMENT = "OpenAI was used for programming assistance, debugging, code explanation, and improving the clarity and grammar of the project documentation. All experiments, results, analysis, and final interpretations were reviewed and verified by the author."

# =============================================================================

OUT = "outputs"
DOC_NAME = "Vehicle_Loan_Default_Paper_Revised.docx"

for name, val in (("DATASET_LICENCE", DATASET_LICENCE), ("ACCESS_DATE", ACCESS_DATE), ("AI_STATEMENT", AI_STATEMENT)):
    if val.startswith("TODO"):
        sys.exit(f"Edit build_paper.py and set {name} first (it still says TODO).")
need = ["paper_numbers.json", "table2_cv_tuning.csv", "table3_test_metrics.csv", "table4_fairness.csv",
        "table5_fairness_ablation.csv", "lr_coefficients.csv", "fig1_missingness.png", "fig2_workflow.png",
        "fig3_roc_curves.png", "fig4_fairness.png", "fig5_relationships.png"]
missing = [f for f in need if not os.path.exists(f"{OUT}/{f}")]
if missing:
    sys.exit(f"Missing outputs {missing}. Run run_experiments.py and make_workflow_figure.py first.")

pn = json.load(open(f"{OUT}/paper_numbers.json"))
if pn.get("quick_mode"):
    sys.exit("outputs/ came from a --quick smoke test. Re-run run_experiments.py without --quick.")
t2 = pd.read_csv(f"{OUT}/table2_cv_tuning.csv")
t3 = pd.read_csv(f"{OUT}/table3_test_metrics.csv")
t4 = pd.read_csv(f"{OUT}/table4_fairness.csv")
t5 = pd.read_csv(f"{OUT}/table5_fairness_ablation.csv")
coef = pd.read_csv(f"{OUT}/lr_coefficients.csv", index_col=0).iloc[:, 0]


# ----------------------------------------------------------------------------- numbers
def first(s):
    return float(str(s).split()[0])


def ci_of(s):
    a = str(s).split("[")[1].rstrip("]").split(",")
    return float(a[0]), float(a[1])


def pc(x, d=1):
    return f"{x*100:.{d}f}"


g, gt, gs = pn["fairness"], pn["fairness"]["thin"], pn["fairness"]["scored"]
N, NTR, NTE = pn["n_total"], pn["n_train"], pn["n_test"]
rate = pn["default_rate"]
models6 = t3[~t3["Model"].str.contains("baseline")].reset_index(drop=True)
auc_vals = {r["Model"]: first(r["ROC-AUC (95% CI)"]) for _, r in models6.iterrows()}
best_name = max(auc_vals, key=auc_vals.get)
best_row = models6[models6["Model"] == best_name].iloc[0]
LR = "Logistic Regression (balanced)"
lr_row = models6[models6["Model"] == LR].iloc[0]
dt_row = models6[models6["Model"] == "Decision Tree (balanced)"].iloc[0]
mlp_row = models6[models6["Model"] == "MLP"].iloc[0]
prior_row = t3[t3["Model"].str.startswith("Prior")].iloc[0]
maj_row = t3[t3["Model"].str.startswith("Majority")].iloc[0]
lr_auc, lr_auc_ci = first(lr_row["ROC-AUC (95% CI)"]), ci_of(lr_row["ROC-AUC (95% CI)"])
lr_rec, lr_f1 = first(lr_row["Recall (95% CI)"]), first(lr_row["F1 (95% CI)"])
lr_prec = float(lr_row["Precision"])
best_auc, best_auc_ci = auc_vals[best_name], ci_of(best_row["ROC-AUC (95% CI)"])
pair = pn["paired_auc_lr_vs_mlp"]
pair_zero = pair["ci"][0] <= 0 <= pair["ci"][1]
dir_v, dir_ci = g["dir"], pn["fairness_dir_ci"]
gap, gap_ci = pn["default_rate_gap_thin_minus_scored"], pn["default_rate_gap_ci"]
gap_zero = gap_ci[0] <= 0 <= gap_ci[1]
abl = pn["ablation"]
low_recall = [r["Model"] for _, r in models6.iterrows() if first(r["Recall (95% CI)"]) < 0.10]
low_abs = (f"{len(low_recall)} unweighted models detect almost no defaulters" if low_recall
           else "the unweighted models reach much lower recall")
top = coef.head(5)
coef_txt = ", ".join(f"{k} ({v:+.3f})" for k, v in top.items())

if gap_zero:
    gap_sentence = (f"Thin-file borrowers have an observed default rate of {pc(gt['default_rate'])}% versus "
                    f"{pc(gs['default_rate'])}% for scored borrowers; the difference ({pc(gap)} percentage points, "
                    f"95% CI [{pc(gap_ci[0])}, {pc(gap_ci[1])}]) is not distinguishable from zero")
else:
    word = "higher" if gap > 0 else "lower"
    gap_sentence = (f"Thin-file borrowers have an observed default rate of {pc(gt['default_rate'])}% versus "
                    f"{pc(gs['default_rate'])}% for scored borrowers, a {word} rate by {abs(gap)*100:.1f} percentage points "
                    f"(95% CI [{pc(gap_ci[0])}, {pc(gap_ci[1])}])")
dir_flag = "below" if dir_v < 0.8 else "not below"
dir_sentence = (f"{dir_v:.3f} (95% CI [{dir_ci[0]:.3f}, {dir_ci[1]:.3f}]), which is {dir_flag} the conventional "
                f"four-fifths (0.80) screening threshold")

# ----------------------------------------------------------------------------- text blocks
ABSTRACT = (
    f"Vehicle financing is a gateway to formal credit for many low-income Indian households, yet first-time "
    f"(\u2018thin-file\u2019) borrowers lack the bureau histories that lenders rely on. Using the public L&T Financial "
    f"Services dataset ({N:,} loans), we benchmark six classical classifiers against two trivial baselines for "
    f"predicting first-instalment default, and audit one model for differences in outcomes between thin-file and "
    f"bureau-scored borrowers. All preprocessing is fitted on training data only, hyperparameters are tuned by 5-fold "
    f"stratified cross-validation, and the {NTE:,}-loan test set is used once, with bootstrap 95% confidence intervals. "
    f"Discrimination is modest: the best model, {best_name}, reaches a test ROC-AUC of {best_auc:.3f} "
    f"[{best_auc_ci[0]:.3f}, {best_auc_ci[1]:.3f}], and class-weighted logistic regression attains a recall of "
    f"{lr_rec:.3f}, whereas {low_abs}. In the audit, thin-file "
    f"borrowers are approved at {pc(gt['approval_rate'])}% versus {pc(gs['approval_rate'])}% for scored borrowers "
    f"(disparate impact ratio {dir_v:.3f}), while their observed default rates are {pc(gt['default_rate'])}% and "
    f"{pc(gs['default_rate'])}%. Removing the bureau score and thin-file flag changes the ratio to {abl['dir']:.3f}. "
    f"These values describe a single decision threshold (0.5); we recommend reporting subgroup error rates and "
    f"disparate impact with confidence intervals, and considering tiered, cash-flow-based underwriting for thin-file "
    f"applicants, before any deployment."
)
KEYWORDS = ("vehicle loan default; credit risk; thin-file borrowers; financial inclusion; algorithmic fairness; "
            "disparate impact; logistic regression; SDG 1; SDG 8")

REFS = [
    "E. I. Altman, \u201cFinancial ratios, discriminant analysis and the prediction of corporate bankruptcy,\u201d J. Finance, vol. 23, no. 4, pp. 589\u2013609, 1968, doi:10.1111/j.1540-6261.1968.tb00843.x.",
    "D. J. Hand and W. E. Henley, \u201cStatistical classification methods in consumer credit scoring: a review,\u201d J. R. Stat. Soc. A, vol. 160, no. 3, pp. 523\u2013541, 1997, doi:10.2307/2983268.",
    "B. Baesens, T. Van Gestel, S. Viaene, M. Stepanova, J. Suykens and J. Vanthienen, \u201cBenchmarking state-of-the-art classification algorithms for credit scoring,\u201d J. Oper. Res. Soc., vol. 54, no. 6, pp. 627\u2013635, 2003, doi:10.1057/palgrave.jors.2601545.",
    "S. Lessmann, B. Baesens, H.-V. Seow and L. C. Thomas, \u201cBenchmarking state-of-the-art classification algorithms for credit scoring: an update of research,\u201d Eur. J. Oper. Res., vol. 247, no. 1, pp. 124\u2013136, 2015, doi:10.1016/j.ejor.2015.05.030.",
    "G. Dastile, T. Celik and M. Potsane, \u201cStatistical and machine learning models in credit scoring: a systematic literature survey,\u201d Appl. Soft Comput., vol. 91, art. 106263, 2020, doi:10.1016/j.asoc.2020.106263.",
    "T. Berg, V. Burg, A. Gombovi\u0107 and M. Puri, \u201cOn the rise of FinTechs: credit scoring using digital footprints,\u201d Rev. Financ. Stud., vol. 33, no. 7, pp. 2845\u20132897, 2020, doi:10.1093/rfs/hhz099.",
    "D. Bj\u00f6rkegren and D. Grissen, \u201cBehavior revealed in mobile phone usage predicts credit repayment,\u201d World Bank Econ. Rev., vol. 34, no. 3, pp. 618\u2013634, 2020, doi:10.1093/wber/lhz006.",
    "A. Demirg\u00fc\u00e7-Kunt, L. Klapper, D. Singer and S. Ansar, The Global Findex Database 2021. Washington, DC: World Bank, 2022, doi:10.1596/978-1-4648-1897-4.",
    "Reserve Bank of India, \u201cReport of the Working Group on Digital Lending including Lending through Online Platforms and Mobile Apps,\u201d Nov. 2021. [Online]. Available: https://www.rbi.org.in",
    "M. Hardt, E. Price and N. Srebro, \u201cEquality of opportunity in supervised learning,\u201d in Adv. Neural Inf. Process. Syst. 29, 2016, arXiv:1610.02413.",
    "A. Chouldechova, \u201cFair prediction with disparate impact: a study of bias in recidivism prediction instruments,\u201d Big Data, vol. 5, no. 2, pp. 153\u2013163, 2017, doi:10.1089/big.2016.0047.",
    "M. Feldman, S. A. Friedler, J. Moeller, C. Scheidegger and S. Venkatasubramanian, \u201cCertifying and removing disparate impact,\u201d in Proc. 21st ACM SIGKDD, 2015, pp. 259\u2013268, doi:10.1145/2783258.2783311.",
    "Equal Employment Opportunity Commission et al., \u201cUniform Guidelines on Employee Selection Procedures,\u201d 29 C.F.R. \u00a7 1607, 1978.",
    "N. Mehrabi, F. Morstatter, N. Saxena, K. Lerman and A. Galstyan, \u201cA survey on bias and fairness in machine learning,\u201d ACM Comput. Surv., vol. 54, no. 6, art. 115, 2021, doi:10.1145/3457607.",
    "A. Fuster, P. Goldsmith-Pinkham, T. Ramadorai and A. Walther, \u201cPredictably unequal? The effects of machine learning on credit markets,\u201d J. Finance, vol. 77, no. 1, pp. 5\u201347, 2022, doi:10.1111/jofi.13090.",
    "R. Bartlett, A. Morse, R. Stanton and N. Wallace, \u201cConsumer-lending discrimination in the FinTech era,\u201d J. Financ. Econ., vol. 143, no. 1, pp. 30\u201356, 2022, doi:10.1016/j.jfineco.2021.05.047.",
    "N. Kozodoi, J. Jacob and S. Lessmann, \u201cFairness in credit scoring: assessment, implementation and profit implications,\u201d Eur. J. Oper. Res., vol. 297, no. 3, pp. 1083\u20131094, 2022, doi:10.1016/j.ejor.2021.06.023.",
    "H. He and E. A. Garcia, \u201cLearning from imbalanced data,\u201d IEEE Trans. Knowl. Data Eng., vol. 21, no. 9, pp. 1263\u20131284, 2009, doi:10.1109/TKDE.2008.239.",
    "S. Kaufman, S. Rosset, C. Perlich and O. Stitelman, \u201cLeakage in data mining: formulation, detection, and avoidance,\u201d ACM Trans. Knowl. Discov. Data, vol. 6, no. 4, art. 15, 2012, doi:10.1145/2382577.2382579.",
    "S. Varma and R. Simon, \u201cBias in error estimation when using cross-validation for model selection,\u201d BMC Bioinformatics, vol. 7, art. 91, 2006, doi:10.1186/1471-2105-7-91.",
    "T. Saito and M. Rehmsmeier, \u201cThe precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,\u201d PLoS ONE, vol. 10, no. 3, art. e0118432, 2015, doi:10.1371/journal.pone.0118432.",
    "B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York: Chapman & Hall, 1993.",
    "F. Pedregosa et al., \u201cScikit-learn: machine learning in Python,\u201d J. Mach. Learn. Res., vol. 12, pp. 2825\u20132830, 2011, arXiv:1201.0490.",
    f"mamtadhaker, \u201cL&T Vehicle Loan Default Prediction,\u201d Kaggle dataset (L&T Financial Services data), [Online]. Available: {KAGGLE_URL} (accessed {ACCESS_DATE}).",
]

# ----------------------------------------------------------------------------- docx helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)      # A4
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(0.9))

FONT = "Times New Roman"
st = doc.styles["Normal"]
st.font.name, st.font.size = FONT, Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.08
for lvl, size in ((1, 13), (2, 11)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.bold = FONT, Pt(size), True
    h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(12 if lvl == 1 else 8), Pt(4)
    h.paragraph_format.keep_with_next = True


def para(text, bold=False, italic=False, size=None, align=None, after=None, keep=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if keep:
        p.paragraph_format.keep_with_next = True
    return p


def body(text):
    p = para(text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def bullets(items):
    for t in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(t)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2)


def caption(text):
    p = para(text, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
    return p


def figure(path, width, cap):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Inches(width))
    caption(cap)


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(df, cap, widths=None, size=8.5):
    para(cap, bold=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=3, keep=True)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(c))
        r.bold, r.font.size = True, Pt(size)
        r.font.color.rgb = RGBColor(255, 255, 255)
        shade(cell, "1F3A5F")
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(size)
            cells[i].paragraphs[0].paragraph_format.space_after = Pt(0)
    for row in t.rows[:-1]:                       # keep each table on one page
        for cell in row.cells:
            for pp in cell.paragraphs:
                pp.paragraph_format.keep_with_next = True
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_page_number(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run()
        if tag:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
        r._r.append(el)


add_page_number(sec)
sec.header.paragraphs[0].text = f"{AUTHOR} | Machine Learning Application Assignment | Problem No. 42"
sec.header.paragraphs[0].runs[0].font.size = Pt(8.5)

# ----------------------------------------------------------------------------- title block
para("MACHINE LEARNING APPLICATION ASSIGNMENT | B.Sc. (H) COMPUTER SCIENCE, SEM VI", bold=True, size=8.5,
     align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
para("Vehicle-Loan Default Prediction for First-Time Borrowers: A Credit-Risk Benchmark and Financial "
     "Inclusion Audit Using Classical Machine Learning", bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
para(f"{AUTHOR} | Roll No. {ROLL_NO} | Department of Computer Science, University of Delhi",
     size=10, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
line2 = "Machine Learning, B.Sc. (H) Computer Science, Sem VI | Problem No. 42 | Article type: Applied / Application Paper | SDG 1 and SDG 8"
if SUPERVISOR:
    line2 = f"Supervisor: {SUPERVISOR} | " + line2
para(line2, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
para(f"Code and outputs: {GITHUB_URL}", size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
r = p.add_run("Abstract\u2014"); r.bold = True; r.italic = True
r = p.add_run(ABSTRACT); r.italic = True
abstract_words = len(ABSTRACT.split())
p = doc.add_paragraph()
r = p.add_run("Keywords: "); r.bold = True
p.add_run(KEYWORDS)

# ----------------------------------------------------------------------------- 1 Intro
doc.add_heading("1. Introduction", 1)
body("Vehicle finance, especially for two-wheelers, light commercial vehicles and auto-rickshaws, is one of the main "
     "routes into formal credit for informal-sector workers in India, for whom a vehicle is an income-generating asset. "
     "Access to formal financial services remains uneven worldwide [8], and first-time borrowers pose a particular "
     "challenge for non-banking financial companies (NBFCs): they have no bureau record, so the credit scores that "
     "normally anchor underwriting are unavailable, and lenders may respond by rationing credit. Digital and "
     "thin-file lending practices in India are the subject of regulatory review [9].")
body("This paper asks four research questions: (RQ1) can classical machine-learning classifiers predict first-instalment "
     f"default on vehicle loans with useful discrimination? (RQ2) how does cost-sensitive class weighting change recall "
     f"on defaulters when the base rate is only {pc(rate)}%? (RQ3) which features are associated with default? and "
     "(RQ4) do the resulting decisions differ systematically between thin-file and bureau-scored borrowers? The work "
     "relates to SDG 1 (Target 1.4, equal access to financial services) and SDG 8 (Target 8.10, expanding access to "
     "banking and financial services).")
body("Contributions: (i) a leakage-free, fully reproducible benchmark of six classical classifiers against two "
     "trivial baselines, with cross-validated tuning and bootstrap confidence intervals; (ii) a subgroup fairness audit "
     "of thin-file versus bureau-scored borrowers that reports error rates, approval rates and the disparate impact "
     "ratio with uncertainty; and (iii) an ablation that tests whether the disparity is tied to the bureau score.")

# ----------------------------------------------------------------------------- 2 Related work
doc.add_heading("2. Related Work", 1)
body("Statistical credit scoring dates to discriminant-analysis models of failure risk [1] and is surveyed for consumer "
     "lending in [2]. Large benchmarks have found that well-tuned linear models such as logistic regression are "
     "competitive with many more complex learners [3], while ensembles of classifiers tend to perform best [4]. A "
     "systematic review notes the tension between the accuracy of newer machine-learning models and the interpretability "
     "that lenders and regulators need [5]; this motivates our focus on interpretable classical models.")
body("For applicants without bureau histories, alternative data have been shown to carry predictive signal: digital "
     "footprints can complement or substitute for bureau scores [6], and mobile-phone usage has been used to predict "
     "repayment for people with little formal credit history [7]. Our dataset contains no such alternative data, so we "
     "study how conventional bureau-centred features treat thin-file applicants.")
body("On fairness, equalised-odds and equality-of-opportunity criteria compare error rates across groups [10], while "
     "[11] shows that when base rates differ, calibration and equal error rates cannot generally be satisfied together. "
     "Disparate impact was operationalised in machine learning through the four-fifths rule of US employment "
     "guidelines [12], [13]; surveys of bias and fairness are given in [14]. In lending, flexible machine-learning "
     "models have been found to change outcomes unequally across groups [15], and algorithmic lenders can still price "
     "differently across groups [16]; fairness-aware methods can improve fairness at limited profit cost [17]. To the "
     "best of our knowledge, little published work audits thin-file outcomes on Indian vehicle-finance data, which our "
     "study addresses at the level of a classroom-scale benchmark.")

# ----------------------------------------------------------------------------- 3 Data
doc.add_heading("3. Dataset and Preprocessing", 1)
body(f"We use the L&T Financial Services Vehicle Loan Default Prediction data [24] ({N:,} disbursed loans, 41 raw "
     f"attributes; accessed {ACCESS_DATE}; licence: {DATASET_LICENCE}). The target loan_default equals 1 if the borrower "
     f"missed the first scheduled EMI and 0 otherwise; {pn['n_defaults']:,} loans ({pc(rate, 2)}%) are defaults. The "
     "prediction moment is loan sanction: features are information available when the loan is approved, so the model "
     "predicts early default for a loan not yet repaid. Because the file contains only disbursed loans, results describe "
     "applicants who were already approved (see Limitations).")
body("Row-wise transformations, which learn nothing from the data, are applied before splitting: (i) Age is computed "
     "from Date.of.Birth in dd-mm-yy format, mapping two-digit years later than 2018 to the previous century; "
     "(ii) AVERAGE.ACCT.AGE and CREDIT.HISTORY.LENGTH strings such as \u20182yrs 5mon\u2019 are parsed into months; "
     "(iii) Is_Thin_File is 1 when PERFORM_CNS.SCORE.DESCRIPTION is \u2018No Bureau History Available\u2019 or "
     f"\u2018Not Scored\u2019 ({pc(pn['thin_file_share_all'])}% of loans); (iv) missing Employment.Type (Fig. 1) is kept as its "
     "own category through an explicit Employment_Missing indicator, because missing employment information may itself "
     "be informative and we avoid assuming a value. All remaining imputation, outlier clipping and scaling are fitted "
     "inside the training folds (Section 5).")
t1 = pd.DataFrame([
    ["disbursed_amount, asset_cost", "Continuous (INR)", "Loan principal disbursed; ex-showroom asset cost"],
    ["ltv", "Continuous (%)", "Loan-to-value ratio (leverage)"],
    ["Age", "Integer (years)", "Age derived from Date.of.Birth"],
    ["PERFORM_CNS.SCORE", "Integer", "Bureau score (0 for unscored applicants)"],
    ["PRI.* account variables", "Counts / INR", "Primary-account counts, balances, sanctioned and disbursed amounts"],
    ["NEW.ACCTS, DELINQUENT.ACCTS (6 months)", "Counts", "Recent new and delinquent accounts"],
    ["NO.OF_INQUIRIES", "Count", "Recent bureau enquiries"],
    ["Avg_Loan_Tenure_Months, Credit_History_Months", "Integer (months)", "Parsed from duration strings"],
    ["Employment_Salaried / _SelfEmployed / _Missing", "Binary", "Employment-type indicators"],
    ["Is_Thin_File", "Binary", "1 if no bureau history / not scored"],
    ["loan_default", "Binary (target)", "1 if first EMI was missed"],
], columns=["Variable", "Type", "Definition"])
table(t1, "Table 1. Features used in the models.", widths=[2.4, 1.2, 3.0])
figure(f"{OUT}/fig1_missingness.png", 5.2, "Fig. 1. Percentage of missing values per variable in the raw training file.")

# ----------------------------------------------------------------------------- 4 Method
doc.add_heading("4. Methodology", 1)
body("Six supervised classifiers from the undergraduate syllabus are compared with two baselines. (1) Logistic regression "
     "with L1/L2 penalty and class weights w_c = N / (2 N_c), where N is the number of training samples and N_c the "
     "number in class c (scikit-learn\u2019s \u2018balanced\u2019 option; see [18]). (2) Gaussian naive "
     "Bayes. (3) Decision tree with Gini impurity and depth/leaf-size limits (class-weighted). (4) k-nearest neighbours "
     f"(tuned and trained on a {30000:,}-loan random subsample of the training set for tractability). (5) Perceptron "
     "(class-weighted), whose ROC curve uses its decision-function scores. (6) Multilayer perceptron with ReLU units and "
     "Adam, with early stopping. Only logistic regression, the tree and the perceptron are class-weighted; naive Bayes, "
     "k-NN and the MLP are not, which lets RQ2 compare weighted and unweighted learners. The two baselines are a "
     "stratified prior-probability classifier and a majority-class classifier.")
body("Metrics (default threshold 0.5) are, with TP, FP, TN, FN the confusion-matrix counts on the test set: "
     "precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2\u00b7precision\u00b7recall/(precision+recall); accuracy = "
     "(TP+TN)/n; and ROC-AUC computed from predicted scores. Accuracy is reported for completeness but is misleading "
     "at a 21.7% base rate, and ROC-AUC is the main ranking metric [21]. Uncertainty is quantified by "
     f"{pn['bootstrap_resamples']} non-parametric bootstrap resamples of the test set [22].")
body("For the fairness audit, let \u0176 = 1 denote a model-flagged default (rejection) and \u0176 = 0 an approval. For each "
     "group we report the observed default rate P(Y=1), the rejection rate P(\u0176=1), the false-positive rate "
     "P(\u0176=1 | Y=0), the true-positive rate P(\u0176=1 | Y=1) and the approval (selection) rate P(\u0176=0). The disparate "
     "impact ratio is DIR = P(\u0176=0 | thin-file) / P(\u0176=0 | bureau-scored). The ratio is compared with the 0.80 "
     "four-fifths screening threshold, a rule originating in US employment guidelines [13], which we use only as a "
     "familiar benchmark and not as an Indian legal standard.")
body("Success criteria, fixed in advance: a model is operationally useful if its test ROC-AUC confidence interval lies above "
     "0.5 and above the prior baseline, and its recall on defaulters is at least 0.50 at the default threshold; a model "
     "is considered acceptable on the four-fifths screen if DIR \u2265 0.80.")
figure(f"{OUT}/fig2_workflow.png", 5.6, "Fig. 2. Leakage-free workflow and fairness-audit pipeline.")

# ----------------------------------------------------------------------------- 5 Setup
doc.add_heading("5. Experimental Setup", 1)
body(f"The data are split 80:20 with stratification on the target (training n = {NTR:,}, containing "
     f"{pn['train_positives']:,} defaults; test n = {NTE:,}, containing {pn['test_positives']:,} defaults) with a "
     "fixed random seed. The split is made before any statistic is computed. Each classifier is wrapped in a scikit-learn "
     "Pipeline [23] that performs median imputation, winsorisation at the 1st and 99th percentiles and z-score scaling, "
     "all fitted on the training folds only, which avoids leakage [19] and selection bias in the error estimate [20]. "
     "Hyperparameters are chosen by 5-fold stratified cross-validation on the training set using ROC-AUC; the grids and "
     "selected values are in Table 2. The test set is used once, after tuning. Software: Python "
     f"{pn['versions']['python']}, scikit-learn {pn['versions']['sklearn']}, pandas {pn['versions']['pandas']}. "
     "All tables and figures are generated by run_experiments.py.")
t2v = t2[["Model", "Grid", "Best parameters", "CV ROC-AUC (mean ± sd)", "CV Recall (mean ± sd)"]]
table(t2v, "Table 2. Hyperparameter grids, selected values and 5-fold CV scores on the training set.",
      widths=[1.3, 2.0, 1.5, 0.9, 0.9], size=7.5)

# ----------------------------------------------------------------------------- 6 Results
doc.add_heading("6. Results", 1)
doc.add_heading("6.1 Benchmark", 2)
t3v = t3.rename(columns={"Recall (95% CI)": "Recall [95% CI]", "F1 (95% CI)": "F1 [95% CI]", "ROC-AUC (95% CI)": "ROC-AUC [95% CI]"})
table(t3v, f"Table 3. Holdout test performance (n = {NTE:,}); 95% bootstrap confidence intervals.",
      widths=[1.6, 0.6, 0.65, 1.15, 1.15, 1.25], size=7.5)
res = (f"Discrimination is modest. The best test ROC-AUC is {best_auc:.3f} ({best_name}); class-weighted logistic "
       f"regression reaches {lr_auc:.3f} [{lr_auc_ci[0]:.3f}, {lr_auc_ci[1]:.3f}] with recall {lr_rec:.3f}, precision "
       f"{lr_prec:.3f} and F1 {lr_f1:.3f}, against a prior-baseline AUC of {first(prior_row['ROC-AUC (95% CI)']):.3f}. ")
if best_name != LR:
    res += (f"The paired bootstrap difference in AUC between logistic regression and the MLP is {pair['diff_lr_minus_mlp']:+.3f} "
            f"(95% CI [{pair['ci'][0]:+.3f}, {pair['ci'][1]:+.3f}]), which "
            f"{'includes zero, so the two are not distinguishable' if pair_zero else 'excludes zero'}. ")
res += (f"{', '.join(low_recall) if low_recall else 'The unweighted models'} "
        f"{'detect almost no defaulters (recall below 0.10)' if low_recall else 'reach much lower recall'}, with accuracy "
        f"near the majority-class rate of {pn['majority_baseline_accuracy']:.3f}, which shows that unweighted "
        f"empirical-risk minimisation is ineffective for this imbalanced target at the default threshold (RQ2). Because "
        f"the weighted models achieve their recall by flagging many borrowers, only {lr_prec*100:.0f}% of flagged loans "
        f"actually default.")
body(res)
figure(f"{OUT}/fig3_roc_curves.png", 4.8, "Fig. 3. ROC curves computed from test-set model scores.")

doc.add_heading("6.2 Feature relationships", 2)
body(f"Fig. 4 shows rank correlations between each feature and default on the training data and the default rate by "
     f"loan-to-value decile. The largest standardised coefficients of the logistic regression are {coef_txt}. These "
     "are associations in a predictive model, not causal effects, and correlated features share weight.")
figure(f"{OUT}/fig5_relationships.png", 6.3, "Fig. 4. (a) Spearman correlation of features with default; (b) default rate by LTV decile (training set).")

doc.add_heading("6.3 Subgroup audit", 2)
body(f"Test loans are split into thin-file (n = {gt['n']:,}) and bureau-scored (n = {gs['n']:,}) borrowers; the audit uses the "
     f"tuned logistic regression, chosen in advance for its interpretability. {gap_sentence}. Yet the model flags "
     f"{pc(gt['flag_rate'])}% of thin-file borrowers versus {pc(gs['flag_rate'])}% of scored borrowers, with false-positive "
     f"rates of {pc(gt['fpr'])}% and {pc(gs['fpr'])}%. The approval rates are {pc(gt['approval_rate'])}% and "
     f"{pc(gs['approval_rate'])}%, giving DIR = {dir_sentence}.")
table(t4, "Table 4. Subgroup audit of the tuned logistic regression; 95% bootstrap CIs in brackets.", widths=[2.4, 2.0, 2.0], size=8)
figure(f"{OUT}/fig4_fairness.png", 4.6, "Fig. 5. Error and approval rates by borrower group.")

doc.add_heading("6.4 Does the bureau score drive the disparity?", 2)
t5v = pd.DataFrame([
    ["Full model (with bureau score and thin-file flag)", f"{lr_auc:.3f}", f"{pc(gt['approval_rate'])}%", f"{pc(gs['approval_rate'])}%",
     f"{pc(gt['fpr'])}% / {pc(gs['fpr'])}%", f"{dir_v:.3f}"],
    ["Without bureau score and thin-file flag", f"{pn['ablation_auc']:.3f}", f"{pc(abl['thin']['approval_rate'])}%",
     f"{pc(abl['scored']['approval_rate'])}%", f"{pc(abl['thin']['fpr'])}% / {pc(abl['scored']['fpr'])}%", f"{abl['dir']:.3f}"],
], columns=["Model", "Test AUC", "Thin-file approval", "Scored approval", "FPR thin / scored", "DIR"])
table(t5v, "Table 5. Ablation: logistic regression with and without the bureau score and thin-file flag.",
      widths=[2.3, 0.7, 0.9, 0.9, 1.1, 0.5], size=8)
body("The ablation re-fits logistic regression with the same hyperparameters but without PERFORM_CNS.SCORE (which is 0 for "
     "unscored applicants) and Is_Thin_File, and repeats the audit. A change in DIR indicates how much of the outcome "
     "gap is tied to those two features; remaining differences come from correlated variables such as account counts and "
     "credit-history length. Because rejection depends on the 0.5 threshold, which with class weighting flags many "
     "borrowers, the DIR values describe this operating point and would shift at other thresholds.")

# ----------------------------------------------------------------------------- 7 Discussion
doc.add_heading("7. Discussion", 1)
if dir_v < 0.8:
    disc_open = (f"The audit is consistent with the concern that bureau-centred scoring disadvantages first-time borrowers: "
                 f"thin-file applicants are approved at {pc(gt['approval_rate'])}% versus {pc(gs['approval_rate'])}% although their "
                 f"observed default rate is {pc(gt['default_rate'])}% compared with {pc(gs['default_rate'])}% for scored borrowers. ")
else:
    disc_open = (f"In this audit thin-file applicants are approved at {pc(gt['approval_rate'])}% versus {pc(gs['approval_rate'])}% "
                 f"(DIR {dir_v:.3f}), so the four-fifths screen is not failed at this threshold; their observed default rate is "
                 f"{pc(gt['default_rate'])}% versus {pc(gs['default_rate'])}%. ")
body(disc_open + "Any disparity should be read as an association between the model\u2019s decisions and "
     "thin-file status, not as proof of unlawful discrimination: thin-file status is a proxy, not a protected attribute, "
     "and the dataset has no protected attributes.")
fpr_note = (" meaning that a majority of non-defaulting first-time applicants would be rejected at this threshold"
            if gt["fpr"] > 0.5 else "")
body(f"Error analysis. Precision is low ({lr_prec:.2f}), so most flagged loans do not default. The false-positive rate is "
     f"{pc(gt['fpr'])}% among thin-file and {pc(gs['fpr'])}% among scored borrowers{fpr_note}. This is the cost of using "
     f"class weighting to recover recall when the signal is weak (AUC \u2248 {lr_auc:.2f}).")
body("Practical implications. Lenders could (i) use tiered first-loan sanctions, for example a lower maximum loan-to-value "
     "ratio, so that rejection is not the only response to uncertainty; (ii) evaluate cash-flow signals available through "
     "consented data sharing, which the literature suggests can be predictive for thin-file applicants [6], [7]; and "
     "(iii) report subgroup error rates and DIR with confidence intervals alongside AUC [17].")
doc.add_heading("Limitations", 2)
bullets([
    "Selection bias: only disbursed loans are observed, so outcomes for rejected applicants are unknown and the audit applies to approved borrowers.",
    "Modest discrimination (AUC around 0.6) and an uncalibrated 0.5 threshold; DIR and error rates are threshold-dependent and were not tuned for fairness.",
    "Thin-file status is a proxy; no protected attributes are available. The four-fifths rule is a US screening heuristic.",
    "Only classical models were studied; gradient-boosted ensembles may discriminate better [4]. k-NN used a 30,000-loan subsample.",
    "Single train/test split with bootstrap intervals; no external validation. The target is first-EMI default, not ultimate loss.",
    "The bureau score is mechanically related to thin-file status (score 0), so part of the disparity is built into the feature.",
])

# ----------------------------------------------------------------------------- 8 Conclusion
doc.add_heading("8. Conclusion", 1)
body(f"On {N:,} loans, class-weighted logistic regression gives test ROC-AUC {lr_auc:.3f} with recall {lr_rec:.3f}, "
     f"comparable to the best classical model ({best_name}, {best_auc:.3f}). In the subgroup audit, thin-file borrowers have "
     f"DIR {dir_v:.3f} ({dir_flag} the 0.80 screen) with observed default rates of {pc(gt['default_rate'])}% versus "
     f"{pc(gs['default_rate'])}%; the ablation (DIR {abl['dir']:.3f}) indicates how much this is tied to the bureau score. Future work should add "
     "threshold and calibration analysis, fairness-constrained learning, stronger ensembles and reject inference.")

# ----------------------------------------------------------------------------- declarations
doc.add_heading("Declarations", 1)
body(f"Data availability: the dataset is public on Kaggle [23] (licence: {DATASET_LICENCE}). The file train.csv is not "
     f"redistributed; download instructions are in the repository README. Code availability: {GITHUB_URL} (run "
     "run_experiments.py, make_workflow_figure.py, build_paper.py). Saved metrics and test-set predictions are in the outputs folder.")
body("Conflict of interest: the author declares no competing interests. Funding: no external funding.")
body(f"AI assistance: {AI_STATEMENT}")

doc.add_heading("References", 1)
for i, ref in enumerate(REFS, 1):
    p = doc.add_paragraph()
    r = p.add_run(f"[{i}] {ref}")
    r.font.size = Pt(9)
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    p.paragraph_format.space_after = Pt(2)

doc.save(DOC_NAME)
print(f"Saved {DOC_NAME}. Abstract length: {abstract_words} words.")
if abstract_words > 250:
    print("WARNING: abstract exceeds 250 words; shorten ABSTRACT in build_paper.py.")
