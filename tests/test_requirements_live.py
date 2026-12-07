"""Évaluation RÉELLE sur le modèle local. Lancer : RUN_LIVE_LLM=1 pytest tests/test_requirements_live.py -s
(nécessite le serveur LM Studio / llama.cpp démarré)."""
import json
import os
from pathlib import Path

import pytest

from config import settings
from src.services import grounding as g
from src.services.requirements_analyzer import analyze_with_report

pytestmark = pytest.mark.skipif(os.getenv("RUN_LIVE_LLM") != "1", reason="RUN_LIVE_LLM=1 requis")

FIXTURES = Path(__file__).parent / "fixtures"
CASES = json.loads((FIXTURES / "analysis_cases.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _no_cache(monkeypatch):
    monkeypatch.setattr(settings, "LLM_CACHE", False)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_live_analysis(case):
    source = (FIXTURES / case["file"]).read_text(encoding="utf-8")
    req, dropped = analyze_with_report(source)

    print(f"\n[{case['id']}] {len(req.functional)} FR, {len(req.non_functional)} NFR, "
          f"{len(req.constraints)} C, {len(dropped)} rejetés")
    for d in dropped:
        print("   -", d)

    assert len(req.functional) >= case["min_functional"]
    text = " ".join(f.description for f in req.functional).lower()
    found = [k for k in case["keywords"] if k.lower() in text]
    assert len(found) >= max(1, len(case["keywords"]) // 2), f"mots-clés trouvés : {found}"
    assert g.numbers_grounded(" ".join(r.description for r in req.functional + req.constraints), source)
