"""Fig. 2 (workflow diagram). Contains no experimental numbers.
All data-driven figures (1, 3, 4, 5) are produced by run_experiments.py."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------------
# Global plotting style
# ---------------------------------------------------------------------
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['savefig.facecolor'] = 'white'


import os
os.makedirs('outputs', exist_ok=True)


def save_figure(fig, filename):
    """Save a high-resolution figure without clipping titles or labels."""
    fig.tight_layout()
    fig.savefig(
        filename,
        dpi=400,
        bbox_inches='tight',
        pad_inches=0.25,
        facecolor='white'
    )
    plt.close(fig)
    print(f"Saved '{filename}'")


fig, ax = plt.subplots(figsize=(12, 7.5))
ax.axis('off')
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

boxes = [
    (
        "Stage 1: Raw Dataset",
        "• L&T Vehicle Loan Challenge\n• 233,154 loan records\n• 41 raw operational attributes",
        0.04, 0.54
    ),
    (
        "Stage 2: Feature Engineering",
        "• Row-wise features (Age, durations)\n• Missing Employment.Type = own class\n• Create Is_Thin_File indicator",
        0.37, 0.54
    ),
    (
        "Stage 3: Stratified Partition",
        "• Split BEFORE any fitting\n• 80% train / 20% test\n• Stratified on default",
        0.70, 0.54
    ),
    (
        "Stage 4: Leakage-Free Pipeline",
        "• Impute, winsorise, scale: train only\n• 5-fold stratified CV grid search\n• Test set used once",
        0.04, 0.06
    ),
    (
        "Stage 5: Model Benchmark",
        "• 6 classifiers + 2 baselines\n• ROC-AUC, recall, F1 + 95% CI\n• Bootstrap on test set",
        0.37, 0.06
    ),
    (
        "Stage 6: Fairness Audit",
        "• Thin-file vs. scored cohorts\n• Selection & error disparities\n• Disparate impact ratio + CI",
        0.70, 0.06
    )
]

for title, desc, x, y in boxes:
    box = FancyBboxPatch(
        (x, y), 0.26, 0.38,
        boxstyle="round,pad=0.015,rounding_size=0.04",
        ec="#1f497d",
        fc="#f8fafc",
        lw=2.0
    )
    ax.add_patch(box)

    hdr_box = FancyBboxPatch(
        (x, y + 0.28), 0.26, 0.10,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        ec="#1f497d",
        fc="#1f497d",
        lw=1.5
    )
    ax.add_patch(hdr_box)

    ax.text(
        x + 0.13, y + 0.33, title,
        ha='center', va='center',
        fontsize=9.2,
        fontweight='bold',
        color='white',
        wrap=True
    )
    ax.text(
        x + 0.02, y + 0.15, desc,
        ha='left', va='center',
        fontsize=8.8,
        color='#1e293b',
        linespacing=1.45
    )

arrow_props = dict(
    arrowstyle="-|>",
    color="#1f497d",
    lw=2.5,
    mutation_scale=18
)
ax.annotate('', xy=(0.365, 0.73), xytext=(0.305, 0.73), arrowprops=arrow_props)
ax.annotate('', xy=(0.695, 0.73), xytext=(0.635, 0.73), arrowprops=arrow_props)
ax.plot([0.83, 0.83, 0.17], [0.535, 0.495, 0.495], color='#1f497d', lw=2.5, solid_capstyle='round')
ax.annotate('', xy=(0.17, 0.445), xytext=(0.17, 0.495), arrowprops=arrow_props)
ax.annotate('', xy=(0.365, 0.25), xytext=(0.305, 0.25), arrowprops=arrow_props)
ax.annotate('', xy=(0.695, 0.25), xytext=(0.635, 0.25), arrowprops=arrow_props)

fig.suptitle(
    'Fig. 2. End-to-End Leakage-Free Machine Learning Workflow\n'
    '& Fairness Audit Pipeline',
    fontweight='bold',
    fontsize=13,
    y=0.98,
    color='#112233'
)
save_figure(fig, 'outputs/fig2_workflow.png')



print("Done.")
