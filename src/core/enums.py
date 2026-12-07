"""Énumérations du contrat de données. Propriétaire : Membre 2.

Valeurs alignées sur tests/fixtures/sample_model.json.
Règle d'équipe : on peut AJOUTER des valeurs, jamais en supprimer ou en renommer.
"""
from enum import Enum


class Priority(str, Enum):
    """Priorité MoSCoW."""

    MUST = "must"
    SHOULD = "should"
    COULD = "could"
    WONT = "wont"


class NonFunctionalCategory(str, Enum):
    SECURITY = "security"
    PERFORMANCE = "performance"
    SCALABILITY = "scalability"
    AVAILABILITY = "availability"
    MAINTAINABILITY = "maintainability"
    USABILITY = "usability"
    COST = "cost"
    COMPLIANCE = "compliance"


class ConstraintType(str, Enum):
    TEAM = "team"
    DEADLINE = "deadline"
    BUDGET = "budget"
    VOLUME = "volume"            # nombre d'utilisateurs, volumétrie
    TECHNICAL = "technical"
    REGULATORY = "regulatory"
    OTHER = "other"


class ArchitectureStyleName(str, Enum):
    MONOLITH = "monolith"
    MODULAR_MONOLITH = "modular_monolith"
    MICROSERVICES = "microservices"


class ComponentType(str, Enum):
    FRONTEND = "frontend"
    BACKEND = "backend"
    AUTH = "auth"
    DATABASE = "database"
    STORAGE = "storage"
    MODULE = "module"              # module métier dans le backend (monolithes)
    SERVICE = "service"            # service indépendant (microservices)
    GATEWAY = "gateway"
    CACHE = "cache"
    MESSAGE_BROKER = "message_broker"
    EXTERNAL = "external"


class RelationType(str, Enum):
    CALLS = "calls"
    READS = "reads"
    WRITES = "writes"
    PUBLISHES = "publishes"        # asynchrone
    SUBSCRIBES = "subscribes"      # asynchrone
    DEPENDS_ON = "depends_on"


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"