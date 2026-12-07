"""Contrat de données central (ArchitectureModel).

Propriétaire : Membre 2.  Toute modification passe par une pull request
validée par les 3 membres : ce fichier est le contrat entre les modules.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from src.core.enums import (
    ArchitectureStyleName,
    ComponentType,
    ConstraintType,
    NonFunctionalCategory,
    Priority,
    RelationType,
    Severity,
)


# ----------------------------- Étape 2 : besoins ---------------------------- #
class FunctionalRequirement(BaseModel):
    id: str = Field(..., examples=["FR-01"])
    description: str
    priority: Priority = Priority.MUST


class NonFunctionalRequirement(BaseModel):
    id: str = Field(..., examples=["NFR-01"])
    category: NonFunctionalCategory
    description: str
    priority: Priority = Priority.SHOULD


class Constraint(BaseModel):
    id: str = Field(..., examples=["C-01"])
    type: ConstraintType
    description: str


class ClarificationQuestion(BaseModel):
    question: str
    reason: str = ""
    answer: Optional[str] = None


class RequirementClassification(BaseModel):
    """Résultat du classifieur ML pour un besoin (src/ml/classifier.py)."""

    requirement_id: str = Field(..., examples=["NFR-01"])
    text: str
    ml_label: str = Field(..., description="Classe PROMISE prédite (F, PE, SE, SC, US…)")
    ml_label_name: str = Field(..., examples=["Performance"])
    ml_functional: bool = Field(..., description="Le modèle ML voit-il un besoin fonctionnel ?")
    confidence: float = Field(..., ge=0, le=1)
    top3: list[str] = []
    agrees_with_llm: bool = True
    alert: str = ""


class ProjectRequirements(BaseModel):
    project_name: str
    summary: str
    functional: list[FunctionalRequirement] = []
    non_functional: list[NonFunctionalRequirement] = []
    constraints: list[Constraint] = []
    missing_info: list[str] = []
    questions: list[ClarificationQuestion] = []
    ml_classification: list[RequirementClassification] = []


# ------------------------- Étapes 3-4 : architecture ------------------------ #
class ArchitectureStyle(BaseModel):
    name: ArchitectureStyleName
    justification: str
    alternatives_considered: list[ArchitectureStyleName] = []


class ArchitectureComponent(BaseModel):
    id: str = Field(..., examples=["auth"])
    name: str
    type: ComponentType
    responsibility: str
    technologies: list[str] = []
    satisfies: list[str] = Field(
        default_factory=list, description="IDs des besoins couverts (FR-xx / NFR-xx)"
    )


class TechnologyRecommendation(BaseModel):
    component_id: str
    technology: str
    justification: str
    alternatives: list[str] = []


class ComponentRelationship(BaseModel):
    source: str = Field(..., description="id du composant source")
    target: str = Field(..., description="id du composant cible")
    type: RelationType = RelationType.CALLS
    description: str = ""
    protocol: str = ""


class ArchitectureDecision(BaseModel):
    id: str = Field(..., examples=["AD-01"])
    title: str
    choice: str
    justification: str
    alternatives: list[str] = []
    related_requirements: list[str] = []


# --------------------------- Étape 5 : comparaison -------------------------- #
class CriterionScore(BaseModel):
    criterion: str = Field(..., examples=["Scalabilité"])
    score: int = Field(..., ge=1, le=5)
    comment: str = ""


class OptionEvaluation(BaseModel):
    option: str
    scores: list[CriterionScore]
    total: float = 0.0


class SolutionComparison(BaseModel):
    subject: str = Field(..., examples=["Style architectural"])
    options: list[OptionEvaluation]
    recommended: str
    rationale: str


# ---------------------------- Étape 6 : validation -------------------------- #
class ValidationIssue(BaseModel):
    severity: Severity
    message: str
    component_id: Optional[str] = None


class ValidationReport(BaseModel):
    is_valid: bool = True
    issues: list[ValidationIssue] = []


# --------------------------- Étape 7 : diagrammes --------------------------- #
class ArchitectureDiagrams(BaseModel):
    c4_container: Optional[str] = None   # code Mermaid
    component: Optional[str] = None      # code Mermaid
    sequence: Optional[str] = None       # code Mermaid


# ------------------------------- Modèle central ----------------------------- #
class ArchitectureModel(BaseModel):
    requirements: ProjectRequirements
    style: Optional[ArchitectureStyle] = None
    components: list[ArchitectureComponent] = []
    technologies: list[TechnologyRecommendation] = []
    relationships: list[ComponentRelationship] = []
    decisions: list[ArchitectureDecision] = []
    comparisons: list[SolutionComparison] = []
    validation: Optional[ValidationReport] = None
    diagrams: ArchitectureDiagrams = ArchitectureDiagrams()
