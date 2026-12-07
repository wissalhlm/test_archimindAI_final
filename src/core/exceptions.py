"""Exceptions du projet. Propriétaire : Membre 2."""


class ArchMindError(Exception):
    """Erreur de base."""


class LLMError(ArchMindError):
    """Échec d'appel au LLM (réseau, quota, indisponibilité)."""


class LLMOutputError(ArchMindError):
    """Sortie du LLM invalide (JSON incorrect après les tentatives)."""


class ValidationFailed(ArchMindError):
    """Le modèle d'architecture est incohérent."""


class CatalogError(ArchMindError):
    """Catalogue introuvable ou mal formé."""
