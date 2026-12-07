"""Tests des jeux de données et de la taxonomie (module ML). Membre 2."""
import pandas as pd
import pytest

from src.core.enums import NonFunctionalCategory
from src.core.schemas import ProjectRequirements, RequirementClassification
from src.ml.paths import PROCESSED_DIR, RAW_DIR
from src.ml.taxonomy import ALL_CODES, LABEL_FR, TO_NFR_CATEGORY, nfr_category, project_category

DATASETS = {  # nom -> nombre d'exigences attendu
    "promise_nfr": 625,
    "promise_plus": 3677,
    "requirements_all": 5162,
    "exigences_fr_sample": 122,
    "exigences_fr_traduites": 359,
}


@pytest.mark.parametrize("name,size", DATASETS.items())
def test_dataset_present_and_complete(name, size):
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv")
    assert len(df) == size
    assert {"text", "label", "fr_nfr"} <= set(df.columns)
    assert df.text.notna().all() and (df.text.str.strip() != "").all()


@pytest.mark.parametrize("name", DATASETS)
def test_labels_are_known(name):
    labels = set(pd.read_csv(PROCESSED_DIR / f"{name}.csv").label)
    assert labels <= set(ALL_CODES)


@pytest.mark.parametrize("name", DATASETS)
def test_fr_nfr_column_consistent(name):
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv")
    assert ((df.label == "F") == (df.fr_nfr == "FR")).all()


def test_merged_dataset_has_no_duplicates():
    df = pd.read_csv(PROCESSED_DIR / "requirements_all.csv")
    assert not df.text.str.lower().str.strip().duplicated().any()


def test_translated_french_is_balanced_and_traceable():
    df = pd.read_csv(PROCESSED_DIR / "exigences_fr_traduites.csv")
    counts = df.label.value_counts()
    assert set(counts.index) == set(ALL_CODES) and counts.min() >= 29
    assert df.text_en.notna().all()  # chaque traduction garde le texte anglais d'origine


def test_raw_sources_present():
    for name in ("Promise+.arff", "PROMISE-relabeled-NICE.csv", "dcai24_src_dataset.xlsx"):
        assert (RAW_DIR / name).exists(), name
    assert (RAW_DIR / "promise_nfr" / "nfr" / "nfr.arff").exists()


def test_taxonomy_covers_all_classes():
    assert set(LABEL_FR) == set(ALL_CODES)
    assert set(TO_NFR_CATEGORY) == set(ALL_CODES) - {"F"}
    assert nfr_category("PE") is NonFunctionalCategory.PERFORMANCE
    assert nfr_category("SE") is NonFunctionalCategory.SECURITY
    assert project_category("F") == "Fonctionnelle" and project_category("US") == "Autre non fonctionnelle"


def test_contract_ml_field_is_optional():
    req = ProjectRequirements(project_name="X", summary="Y")
    assert req.ml_classification == []
    item = RequirementClassification(requirement_id="NFR-01", text="t", ml_label="PE", ml_label_name="Performance",
                                     ml_functional=False, confidence=0.9)
    assert ProjectRequirements(project_name="X", summary="Y", ml_classification=[item]).ml_classification[0].ml_label == "PE"
