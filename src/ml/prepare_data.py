"""
Unification des datasets publics d'exigences logicielles.

Sources parsées :
  1. PROMISE NFR (original, Cleland-Huang 2007)  -> nfr.tar / nfr.arff      (625 exigences, 12 classes)
  2. Promise+    (extension expert-labelisée 2024) -> Promise+.arff         (3677 exigences, 12 classes)
  3. NICE multi-label (ICSE 2025)                 -> PROMISE-relabeled-NICE.csv (623 lignes)
  4. DCAI24 (fusion PROMISE+PURE+SecReq… 2025)    -> dcai24_src_dataset.xlsx (3682 lignes brutes)

Sorties (data/processed/) :
  - promise_nfr.csv, promise_plus.csv, dcai24.csv, nice_single.csv
  - requirements_all.csv (fusion + déduplication par texte normalisé)

Les jeux français (exigences_fr_sample.csv, exigences_fr_traduites.csv) sont
écrits à la main / traduits : ce script ne les modifie pas.

Usage :  python -m src.ml.prepare_data

Format normalisé : id, text, label, source, fr_nfr
label ∈ {F, A, FT, L, LF, MN, O, PE, PO, SC, SE, US}  (+ OTHER pour NICE "Other")
"""
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

from src.ml.paths import PROCESSED_DIR as OUT, RAW_DIR as RAW

NFR_CODES = ["A", "FT", "L", "LF", "MN", "O", "PE", "PO", "SC", "SE", "US"]
ALL_CODES = ["F"] + NFR_CODES
LABEL_NAMES = {
    "F": "Functional (Fonctionnelle)", "A": "Availability", "FT": "Fault Tolerance",
    "L": "Legal/Regulatory", "LF": "Look & Feel", "MN": "Maintainability",
    "O": "Operational", "PE": "Performance", "PO": "Portability", "SC": "Scalability",
    "SE": "Security", "US": "Usability",
}

ARFF_RE = re.compile(r"^(\d+),'(.*)',?(F|A|L|LF|MN|O|PE|SC|SE|US|FT|PO)\s*$")


def parse_arff(path: Path, source_name: str) -> pd.DataFrame:
    rows, bad = [], 0
    for raw in open(path, encoding="utf-8", errors="replace"):
        line = raw.rstrip("\r\n")
        if not line or line.startswith(("@", "%")):
            continue
        m = ARFF_RE.match(line)
        if not m:
            bad += 1
            continue
        pid, text, label = m.groups()
        text = re.sub(r"\s+", " ", text).strip(" '")
        if text:
            rows.append((int(pid), text, label))
    df = pd.DataFrame(rows, columns=["project_id", "text", "label"])
    df["source"] = source_name
    print(f"[{source_name:10}] lignes parsées : {len(df):4d}   non parsées : {bad}")
    return df


def parse_dcai24(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Sheet1")
    df = df.rename(columns={c: str(c).strip() for c in df.columns})
    df = df[["Requirement", "Type", "Specific_Type", "Dataset_Name"]].dropna(how="all")
    df = df[df["Requirement"].notna()]
    df["text"] = df["Requirement"].astype(str).str.strip()
    df = df[df["text"] != ""]

    def to_label(row):
        t = str(row["Type"]).strip().upper() if pd.notna(row["Type"]) else ""
        s = str(row["Specific_Type"]).strip().upper() if pd.notna(row["Specific_Type"]) else ""
        if s == "L":
            s = "L"
        if s == "l".upper():
            s = "L"
        if s in NFR_CODES:
            return s
        if t == "FR" or s == "F":
            return "F"
        if s == "NONSE":  # exigence non-sécurité (SecReq) : type indiscernable -> on écarte
            return None
        return None

    df["label"] = df.apply(to_label, axis=1)
    df = df.dropna(subset=["label"])[["text", "label"]]
    df["source"] = "dcai24"
    df["project_id"] = -1
    print(f"[dcai24     ] lignes retenues : {len(df):4d}")
    return df


def parse_nice(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    nfr_cols = {  # nom de colonne -> code
        "Availability (A)": "A", "Fault Tolerance (FT)": "FT", "Legal (L)": "L",
        "Look & Feel (LF)": "LF", "Maintainability (MN)": "MN", "Operability (O)": "O",
        "Performance (PE)": "PE", "Portability (PO)": "PO", "Scalability (SC)": "SC",
        "Security (SE)": "SE", "Usability (US)": "US", "Other (OT)": "OTHER",
    }
    rows = []
    for _, r in df.iterrows():
        text = str(r["RequirementText"]).strip(" '")
        if not text:
            continue
        if str(r["IsFunctional"]).strip() in ("1", "True", "true"):
            label = "F"
        else:
            label = next((code for col, code in nfr_cols.items() if str(r.get(col, 0)).strip() in ("1", "True", "true")), None)
        if label:
            rows.append((int(r["ProjectID"]), text, label))
    out = pd.DataFrame(rows, columns=["project_id", "text", "label"])
    out["source"] = "nice_single"
    print(f"[nice_single] lignes retenues : {len(out):4d}")
    return out


def normalize_text(t: str) -> str:
    t = unicodedata.normalize("NFKD", t).lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fr_nfr"] = df["label"].map(lambda l: "FR" if l == "F" else "NFR")
    df["norm"] = df["text"].map(normalize_text)
    return df[["project_id", "text", "label", "fr_nfr", "source", "norm"]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = [
        parse_arff(RAW / "promise_nfr" / "nfr" / "nfr.arff", "promise_nfr"),
        parse_arff(RAW / "Promise+.arff", "promise_plus"),
        parse_nice(RAW / "PROMISE-relabeled-NICE.csv"),
        parse_dcai24(RAW / "dcai24_src_dataset.xlsx"),
    ]
    processed = [finalize(p) for p in parts]

    for p in processed:
        p.drop(columns="norm").to_csv(OUT / f"{p['source'].iloc[0]}.csv", index=False, encoding="utf-8")

    all_df = pd.concat(processed, ignore_index=True)
    before = len(all_df)
    all_df = all_df.drop_duplicates(subset="norm").reset_index(drop=True)
    all_df.drop(columns="norm").to_csv(OUT / "requirements_all.csv", index=False, encoding="utf-8")

    print(f"\nTotal fusionné (dédupliqué) : {len(all_df)} / {before} lignes -> requirements_all.csv")
    for name, p in [(x['source'].iloc[0], x) for x in processed] + [("requirements_all", all_df)]:
        print(f"\n=== {name} ({len(p)} exigences) ===")
        counts = p["label"].value_counts()
        for code, n in counts.items():
            print(f"  {code:3s} {LABEL_NAMES.get(code, code):35s} {n:5d}")
        print(f"  FR: {(p['fr_nfr'] == 'FR').sum()}  |  NFR: {(p['fr_nfr'] == 'NFR').sum()}")


if __name__ == "__main__":
    sys.exit(main())
