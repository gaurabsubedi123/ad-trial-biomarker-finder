"""False negatives of BiomedBERT-large (trained on outcomes) by biomarker type on the newer trials
(Supplementary Table S5, part b).

Types come from the BMO annotation codes in the `labels` column (one line can carry several codes);
a line whose codes span two or more types is counted once, under 'More than one type'. Drug-level
lines are set aside first (drug_level.py), as in the paper, and the script stops unless it reproduces
the paper's 780 biomarker outcomes and 43 false negatives.

    python fn_by_type.py NEW_TRIALS_DIR/outcomes_all_scored.csv OUT_DIR

Writes OUT_DIR/fn_by_biomarker_type.csv (the table) and OUT_DIR/biomarker_lines_with_type.csv
(every biomarker line with its type; contains annotation text, so it is not in this repository).
"""
import sys, re, collections, pathlib
import pandas as pd
from scipy.stats import beta

scored, out = sys.argv[1], pathlib.Path(sys.argv[2])
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drug_level import drug

FLUID = ("CSF", "PLASMA", "PLASM", "PLSAMA", "BLOOD", "SERUM", "URINE", "STOOL", "SALIVA", "PLATELET", "N/A")
MRI = {"HV", "VMRI", "MRI", "ARIAE", "ARIAH", "ARIA", "ARIA-E", "ARIA-H", "VENTRIV", "WHOLEBRAINV", "CBF", "MRS1H",
       "FNC", "WMT", "CTH", "RSFMRI", "TFMRI", "SMRI", "DTI", "DMN", "QSM", "GMV", "WMV", "ASL", "WMH", "FW",
       "ATROPHYG", "HIPPONET", "CVR", "FMRI", "ERCV"}
PET = {"SUVR", "18F-AV45", "PET-AΒ", "PET-CENTILOID"}
OTHER_IMG = {"RAI", "CT", "TCD"}  # retinal amyloid imaging, CT, transcranial Doppler
NEURO = ("EEG", "TEEG", "RSEEG", "MEG", "TMS")
DIGITAL = ("COGSTATE", "CANTAB", "NIH EXAMINER", "C3 FACE-NAME", "COMPUTERIZED COGNITIVE", "VIRTUAL ROUTE",
           "NIH MOBILE TOOLBOX", "INSTRUMENTED", "WINTERLIGHT", "ACTIGRAPHY")


def ttype(code):
    c = code.strip().upper()
    if c.startswith("PET") or c in PET:
        return "PET"
    if c in MRI:
        return "MRI"
    if c in OTHER_IMG:
        return "Other imaging"
    if c.startswith(NEURO):
        return "Neurophysiology (EEG, MEG, TMS)"
    if c.startswith(DIGITAL):
        return "Digital"
    if c.split("_")[0] in FLUID or c in {"BLOOD", "B-CELL"}:
        return "Fluid"
    return "Unspecified"


d = pd.read_csv(scored)
d = d[~drug(d.model_input)].copy()
d["fn"] = (d.label == 1) & (d["BiomedBERT-large"] < 0.5)
b = d[d.label == 1].copy()
assert len(d) == 2361 and len(b) == 780 and b.fn.sum() == 43, (len(d), len(b), b.fn.sum())


def line_type(s):
    ts = {ttype(x) for x in str(s).split(",") if x.strip()}
    if len(ts) > 1 and "Unspecified" in ts:
        ts.discard("Unspecified")
    return ts.pop() if len(ts) == 1 else "More than one type"


b["type"] = b["labels"].map(line_type)
order = ["Fluid", "PET", "MRI", "Other imaging", "Neurophysiology (EEG, MEG, TMS)", "Digital",
         "More than one type", "Unspecified"]


def ci(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return 100 * lo, 100 * hi


rows = []
for t in order + ["Total"]:
    g = b if t == "Total" else b[b.type == t]
    if len(g) == 0:
        continue
    n, k = len(g), int(g.fn.sum())
    lo, hi = ci(k, n)
    rows.append(dict(type=t, biomarker_outcomes=n, false_negatives=k, pct_fn=round(100 * k / n, 1),
                     ci_lo=round(lo, 1), ci_hi=round(hi, 1), share_of_all_fn=round(100 * k / 43, 1)))
tab = pd.DataFrame(rows)
out.mkdir(parents=True, exist_ok=True)
tab.to_csv(out / "fn_by_biomarker_type.csv", index=False)
b[["nct", "section", "line_no", "labels", "type", "fn", "BiomedBERT-large", "line_text"]].to_csv(
    out / "biomarker_lines_with_type.csv", index=False)
print(tab.to_string(index=False))
print("\nUnspecified codes:", collections.Counter(b[b.type == "Unspecified"]["labels"]).most_common())
print("\nMixed:", collections.Counter(
    tuple(sorted({ttype(x) for x in str(s).split(",")})) for s in b[b.type == "More than one type"]["labels"]).most_common())
print("\nFN lines by type:")
for _, r in b[b.fn].sort_values("type").iterrows():
    print(f"  [{r.type}] {r['labels']} | {r.line_text[:110]}")
