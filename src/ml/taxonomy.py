"""Taxonomie des exigences (classes PROMISE) et correspondance avec le contrat du projet.

Les 12 classes PROMISE sont reliées :
  - aux catégories non fonctionnelles du contrat (NonFunctionalCategory, utilisées par le moteur d'architecture) ;
  - à 5 catégories « projet » utiles pour orienter l'architecture.
"""
from typing import Optional

from src.core.enums import NonFunctionalCategory as NFC

FUNCTIONAL = "F"
NFR_CODES = ("A", "FT", "L", "LF", "MN", "O", "PE", "PO", "SC", "SE", "US")
ALL_CODES = (FUNCTIONAL, *NFR_CODES)

LABEL_FR = {
    "F": "Fonctionnelle",
    "A": "Disponibilité",
    "FT": "Tolérance aux pannes",
    "L": "Légale / réglementaire",
    "LF": "Apparence (look & feel)",
    "MN": "Maintenabilité",
    "O": "Opérationnelle",
    "PE": "Performance",
    "PO": "Portabilité",
    "SC": "Scalabilité",
    "SE": "Sécurité",
    "US": "Utilisabilité",
}

# Classe PROMISE -> catégorie non fonctionnelle du contrat (None : pas d'équivalent direct)
TO_NFR_CATEGORY: dict[str, Optional[NFC]] = {
    "A": NFC.AVAILABILITY,
    "FT": NFC.AVAILABILITY,
    "L": NFC.COMPLIANCE,
    "LF": NFC.USABILITY,
    "MN": NFC.MAINTAINABILITY,
    "O": None,
    "PE": NFC.PERFORMANCE,
    "PO": NFC.MAINTAINABILITY,
    "SC": NFC.SCALABILITY,
    "SE": NFC.SECURITY,
    "US": NFC.USABILITY,
}

# 5 catégories « projet » : celles qui changent les choix d'architecture
PROJECT_CATEGORY = {"F": "Fonctionnelle", "PE": "Performance", "SE": "Sécurité", "SC": "Scalabilité"}
OTHER_NFR = "Autre non fonctionnelle"


def is_functional(code: str) -> bool:
    return code == FUNCTIONAL


def project_category(code: str) -> str:
    return PROJECT_CATEGORY.get(code, OTHER_NFR)


def nfr_category(code: str) -> Optional[NFC]:
    return TO_NFR_CATEGORY.get(code)
