# Figures

Figures of the manuscript *Biomarker or not? Automated biomarker detection in Alzheimer's
interventional clinical trial text* (December 2026 version), each as PDF with a 300 dpi PNG.

| File | In the paper | Made by |
|---|---|---|
| `process.pdf` | Figure 1: how the triage step fits into the BMO workflow | `process.tex` (TikZ) |
| `workbook.pdf` | Figure 2: a few rows of the BMO annotation workbook, as the experts see it | picture of the workbook |
| `confusion_matrices.pdf` | Figure 3: BiomedBERT-large's confusion matrix in each of the four experiments; the counts are in `confusion_matrices.csv` | `analysis/confusion_matrices.py` |
| `corpus_overview.pdf` | Supplementary Figure S1: the 1,900 annotated outcome measures | `analysis/make_figures.py` |
| `data_flow.pdf` | Supplementary Figure S2: the data used in each experiment and for the released model | `data_flow.tex` (TikZ) |

The two TikZ figures compile on their own with `pdflatex process.tex` and
`pdflatex data_flow.tex`; they contain only counts reported in the paper.

To regenerate the plotted figures:

```bash
BMO_RERUN_DIR=/path/to/rerun_results BMO_NEW_TRIALS_DIR=/path/to/new_trials_test \
    python3 analysis/confusion_matrices.py
BMO_RERUN_DIR=/path/to/rerun_results python3 analysis/make_figures.py
```

Both need the annotated data, which is not released (see the main README), so
without it the committed PDFs and `confusion_matrices.csv` are the record.

## Older figures

The remaining files belong to earlier versions of the manuscript and are kept for
reference: `ranking`, `modality_recall`, `significance`, `confusion` and `claude_confusion`
(25 September 2026 version, also produced by `analysis/make_figures.py`),
`misses_false_alarms` (an early December draft of Figure 3, from
`analysis/scatter_50_systems.py`), and `superseded_2026-08-28/` (the poster-era figures).
