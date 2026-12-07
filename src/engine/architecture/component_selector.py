"""Catalogue + sélection des composants, relations et technologies. Propriétaire : Membre 2.

Entrée  : ProjectRequirements + style retenu
Sortie  : SelectionResult (composants, relations, technologies)

* Seuls des éléments du catalogue (src/catalog/*.json) sont proposés (anti-hallucination).
* Chaque besoin fonctionnel est rattaché à au moins un composant (champ `satisfies`).
* Structure selon le style :
    - monolith          : modules (type « module ») dans le backend, accès BD par le backend ;
    - modular_monolith  : modules dans le backend, chacun avec son schéma BD ;
    - microservices     : services autonomes + API Gateway + Message Broker.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ValidationError

from config import settings
from src.core.enums import (
    ArchitectureStyleName as S,
    ComponentType,
    NonFunctionalCategory as NFC,
    Priority,
    RelationType as R,
)
from src.core.exceptions import CatalogError
from src.core.schemas import (
    ArchitectureComponent,
    ComponentRelationship,
    ProjectRequirements,
    TechnologyRecommendation,
)
from src.engine.architecture.architecture_rules import ProjectContext, extract_context

CATALOG_DIR = settings.CATALOG_DIR
CORE_IDS = ("frontend", "backend", "db")
ASYNC_TYPES = (R.PUBLISHES, R.SUBSCRIBES)


# =========================================================================== #
# 1. Catalogue
# =========================================================================== #
class CatalogArchitecture(BaseModel):
    style: S
    name: str
    description: str
    base_score: float
    pros: list[str]
    cons: list[str]
    best_for: list[str] = []


class CatalogRelation(BaseModel):
    target: str
    type: R
    description: str = ""
    protocol: str = ""


class CatalogComponent(BaseModel):
    id: str
    name: str
    type: ComponentType
    description: str
    responsibilities: list[str]
    category: str
    core: bool = False
    domain_module: bool = False
    keywords: list[str] = []
    relations: list[CatalogRelation] = []


class CatalogTechnology(BaseModel):
    id: str
    name: str
    category: str
    description: str
    styles: list[S]
    scales: list[str]
    cost: str          # low | medium | high
    complexity: str    # low | medium | high
    strengths: list[str] = []
    default: bool = False


@dataclass(frozen=True)
class Catalog:
    architectures: tuple[CatalogArchitecture, ...]
    components: tuple[CatalogComponent, ...]
    technologies: tuple[CatalogTechnology, ...]

    def architecture(self, style: S) -> CatalogArchitecture:
        for a in self.architectures:
            if a.style == style:
                return a
        raise CatalogError(f"Style absent du catalogue : {style}")

    def component(self, component_id: str) -> CatalogComponent:
        for c in self.components:
            if c.id == component_id:
                return c
        raise CatalogError(f"Composant absent du catalogue : {component_id}")

    def technologies_for(self, category: str) -> list[CatalogTechnology]:
        return [t for t in self.technologies if t.category == category]


def _read(path: Path, model: type[BaseModel]) -> tuple:
    if not path.exists():
        raise CatalogError(f"Fichier de catalogue introuvable : {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return tuple(model.model_validate(item) for item in data)
    except json.JSONDecodeError as exc:
        raise CatalogError(f"JSON invalide dans {path.name} : {exc}") from exc
    except ValidationError as exc:
        raise CatalogError(f"{path.name} non conforme : {exc}") from exc


def load_catalog(directory: Path | str | None = None) -> Catalog:
    """Charge et vérifie le catalogue (schéma + références internes)."""
    d = Path(directory) if directory else CATALOG_DIR
    catalog = Catalog(
        architectures=_read(d / "architectures.json", CatalogArchitecture),
        components=_read(d / "components.json", CatalogComponent),
        technologies=_read(d / "technologies.json", CatalogTechnology),
    )
    ids = [c.id for c in catalog.components]
    if len(ids) != len(set(ids)):
        raise CatalogError("Composants dupliqués dans le catalogue")
    for c in catalog.components:
        for rel in c.relations:
            if rel.target not in ids:
                raise CatalogError(f"Relation '{c.id}' -> '{rel.target}' : cible inconnue")
    if {a.style for a in catalog.architectures} != set(S):
        raise CatalogError("architectures.json doit décrire les 3 styles")
    return catalog


@lru_cache(maxsize=1)
def get_default_catalog() -> Catalog:
    return load_catalog()


# =========================================================================== #
# 2. Détection par mots-clés
# =========================================================================== #
def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def keyword_match(keyword: str, text: str) -> bool:
    """Mot entier, sans accents ni casse, pluriels s/x/es tolérés."""
    kw = re.escape(_normalize(keyword))
    return re.search(rf"(?<![a-z0-9]){kw}(s|x|es)?(?![a-z0-9])", _normalize(text)) is not None


def matches_any(keywords: list[str], text: str) -> bool:
    return any(keyword_match(k, text) for k in keywords)


# =========================================================================== #
# 3. Sélection
# =========================================================================== #
@dataclass
class SelectionResult:
    components: list[ArchitectureComponent]
    relationships: list[ComponentRelationship]
    technologies: list[TechnologyRecommendation]
    notes: list[str] = field(default_factory=list)


class ComponentSelector:
    def __init__(self, catalog: Optional[Catalog] = None) -> None:
        self.catalog = catalog or get_default_catalog()

    def select(self, req: ProjectRequirements, style: S) -> SelectionResult:
        ctx = extract_context(req)
        notes: list[str] = []
        req_map = self._map_requirements(req)
        ids = self._resolve_ids(req, ctx, req_map, style, notes)

        satisfies = {cid: list(req_map.get(cid, [])) for cid in ids}
        self._map_nfr(req, ids, satisfies)
        self._attach_uncovered(req, satisfies, notes)

        technologies = self._select_technologies(ctx, ids, style)
        tech_names = {t.component_id: [t.technology] for t in technologies}
        components = [self._build_component(cid, satisfies[cid], tech_names.get(cid, []), style)
                      for cid in ids]
        relationships = self._build_relationships(ids, style)
        return SelectionResult(components, relationships, technologies, notes)

    # ----- besoins -> composants -------------------------------------------
    def _map_requirements(self, req: ProjectRequirements) -> dict[str, list[str]]:
        mapping: dict[str, list[str]] = {}
        for fr in req.functional:
            for comp in self.catalog.components:
                if comp.keywords and matches_any(comp.keywords, fr.description):
                    mapping.setdefault(comp.id, []).append(fr.id)
        return mapping

    def _resolve_ids(self, req: ProjectRequirements, ctx: ProjectContext,
                     req_map: dict[str, list[str]], style: S, notes: list[str]) -> list[str]:
        # Recherche dans le résumé et les besoins fonctionnels uniquement
        # (pas dans les contraintes : « livraison en 6 semaines » n'est pas un module Commandes).
        scope = " ".join([req.summary] + [f.description for f in req.functional])
        ids = list(CORE_IDS)
        for comp in self.catalog.components:
            if comp.id in ids or comp.core:
                continue
            if comp.id in req_map or (comp.keywords and matches_any(comp.keywords, scope)):
                ids.append(comp.id)

        if "auth" not in ids and (req.functional or any(n.category == NFC.SECURITY for n in req.non_functional)):
            ids.append("auth")
            notes.append("Authentication ajouté : tout système multi-utilisateurs doit contrôler les accès.")

        perf = any(n.category == NFC.PERFORMANCE and n.priority == Priority.MUST for n in req.non_functional)
        if "cache" not in ids and (perf or ctx.scale == "large"):
            ids.append("cache")
            notes.append("Cache ajouté : exigence de performance ou forte volumétrie.")

        changed = True
        while changed:  # dépendances déclarées (payment -> payment_provider, … -> notification)
            changed = False
            for cid in list(ids):
                for rel in self.catalog.component(cid).relations:
                    target = self.catalog.component(rel.target)
                    if rel.target not in ids and (
                        target.type in (ComponentType.EXTERNAL, ComponentType.STORAGE)
                        or rel.target == "notification"
                    ):
                        ids.append(rel.target)
                        notes.append(f"{target.name} ajouté car requis par {self.catalog.component(cid).name}.")
                        changed = True

        if style == S.MICROSERVICES:
            ids.append("api_gateway")
            if any(r.type in ASYNC_TYPES and r.target in ids
                   for cid in ids for r in self.catalog.component(cid).relations):
                ids.append("message_broker")
        return list(dict.fromkeys(ids))

    @staticmethod
    def _map_nfr(req: ProjectRequirements, ids: list[str], satisfies: dict[str, list[str]]) -> None:
        targets = {NFC.SECURITY: "auth", NFC.PERFORMANCE: "cache" if "cache" in ids else "backend",
                   NFC.SCALABILITY: "api_gateway" if "api_gateway" in ids else "backend",
                   NFC.AVAILABILITY: "api_gateway" if "api_gateway" in ids else "backend",
                   NFC.COMPLIANCE: "db",              # hébergement et conservation des données
                   NFC.USABILITY: "frontend",
                   NFC.MAINTAINABILITY: "backend",
                   NFC.COST: "backend"}
        for n in req.non_functional:
            cid = targets.get(n.category)
            if cid in satisfies:
                satisfies[cid].append(n.id)

    @staticmethod
    def _attach_uncovered(req: ProjectRequirements, satisfies: dict[str, list[str]], notes: list[str]) -> None:
        covered = {rid for v in satisfies.values() for rid in v}
        missing = [f.id for f in req.functional if f.id not in covered]
        if missing:
            satisfies["backend"].extend(missing)
            notes.append("Besoins sans module dédié rattachés au backend : " + ", ".join(missing))

    def _build_component(self, cid: str, satisfies: list[str], techs: list[str], style: S) -> ArchitectureComponent:
        entry = self.catalog.component(cid)
        ctype, name = entry.type, entry.name
        if entry.domain_module and style == S.MICROSERVICES:
            ctype = ComponentType.SERVICE
            name = name if "Service" in name else f"{name} Service"
        return ArchitectureComponent(
            id=cid, name=name, type=ctype, responsibility=" ; ".join(entry.responsibilities),
            technologies=techs, satisfies=list(dict.fromkeys(satisfies)),
        )

    # ----- relations ---------------------------------------------------------
    def _build_relationships(self, ids: list[str], style: S) -> list[ComponentRelationship]:
        present = set(ids)
        rels: dict[tuple, ComponentRelationship] = {}

        def add(src: str, tgt: str, rtype: R, desc: str = "", protocol: str = "") -> None:
            if src in present and tgt in present and src != tgt:
                rels.setdefault((src, tgt, rtype), ComponentRelationship(
                    source=src, target=tgt, type=rtype, description=desc, protocol=protocol))

        domain = [cid for cid in ids if self.catalog.component(cid).domain_module]

        if style == S.MICROSERVICES:
            add("frontend", "api_gateway", R.CALLS, "Requêtes API", "HTTPS/REST")
            add("api_gateway", "auth", R.CALLS, "Validation des jetons", "OIDC/JWT")
            add("api_gateway", "backend", R.CALLS, "Requêtes génériques", "HTTP/REST")
            add("backend", "db", R.WRITES, "Persistance (lecture/écriture)", "SQL")
            add("auth", "db", R.WRITES, "Comptes et rôles", "SQL")
            add("api_gateway", "cache", R.READS, "Cache des réponses", "RESP")
            for sid in domain:
                add("api_gateway", sid, R.CALLS, "Routage des requêtes", "HTTP/REST")
                add(sid, "db", R.WRITES, "Schéma dédié au service", "SQL")
        else:
            add("frontend", "backend", R.CALLS, "Requêtes API", "HTTPS/REST")
            add("backend", "auth", R.CALLS, "Vérification des accès", "JWT")
            add("auth", "db", R.WRITES, "Comptes et rôles", "SQL")
            add("backend", "cache", R.READS, "Cache et sessions", "RESP")
            if style == S.MONOLITH:
                add("backend", "db", R.WRITES, "Persistance (ORM partagé)", "SQL")
                for mid in domain:
                    add("backend", mid, R.CALLS, "Logique métier", "Appel de fonction")
            else:
                for mid in domain:
                    add("backend", mid, R.CALLS, "Routage vers le module", "API du module")
                    add(mid, "db", R.WRITES, "Schéma dédié au module", "SQL")

        for cid in ids:  # relations métier du catalogue
            if cid in CORE_IDS or cid == "auth":
                continue
            for rel in self.catalog.component(cid).relations:
                if rel.target not in present:
                    continue
                rtype, protocol = rel.type, rel.protocol
                if style == S.MICROSERVICES:
                    if rtype in ASYNC_TYPES:
                        publisher, subscriber = (cid, rel.target) if rtype == R.PUBLISHES else (rel.target, cid)
                        add(publisher, "message_broker", R.PUBLISHES, rel.description, "AMQP")
                        add(subscriber, "message_broker", R.SUBSCRIBES, rel.description, "AMQP")
                        continue
                    if rtype == R.DEPENDS_ON or protocol == "Interface interne":
                        rtype, protocol = R.CALLS, "HTTP/REST"
                elif style == S.MONOLITH:
                    if rel.target == "db":
                        continue
                    if rtype in ASYNC_TYPES:  # pas de bus d'événements dans un monolithe simple
                        rtype, protocol = R.CALLS, "Appel de fonction"
                elif rtype in ASYNC_TYPES:
                    protocol = "Événement interne"
                add(cid, rel.target, rtype, rel.description, protocol)

        for cid in ids:  # stockage non relié -> backend
            if self.catalog.component(cid).type == ComponentType.STORAGE and not any(k[1] == cid for k in rels):
                add("backend", cid, R.READS, "Accès aux fichiers", "HTTPS/S3")
        return list(rels.values())

    # ----- technologies ------------------------------------------------------
    def _select_technologies(self, ctx: ProjectContext, ids: list[str], style: S) -> list[TechnologyRecommendation]:
        out = []
        for cid in ids:
            entry = self.catalog.component(cid)
            if entry.domain_module and style != S.MICROSERVICES:
                continue  # un module utilise la technologie du backend
            category = "backend" if entry.domain_module else entry.category
            candidates = self.catalog.technologies_for(category)
            if not candidates:
                continue
            ranked = sorted(candidates, key=lambda t: self._score(t, ctx, style), reverse=True)
            best = ranked[0]
            out.append(TechnologyRecommendation(
                component_id=cid, technology=best.name,
                justification=self._justify(best, style),
                alternatives=[t.name for t in ranked[1:3]],
            ))
        return out

    @staticmethod
    def _score(t: CatalogTechnology, ctx: ProjectContext, style: S) -> float:
        rank = {"low": 0, "medium": 1, "high": 2}
        score = 10.0 if style in t.styles else -20.0
        score += 6 if (ctx.scale or "medium") in t.scales else -6
        budget = {"low": 0, "high": 2}.get(ctx.budget or "", 1)
        score -= 4 * max(0, rank[t.cost] - budget)
        score -= rank[t.complexity] * (3 if ctx.team == "small" else 1)
        return score + (2 if t.default else 0)

    @staticmethod
    def _justify(t: CatalogTechnology, style: S) -> str:
        parts = [t.description]
        if t.strengths:
            parts.append("Atouts : " + ", ".join(t.strengths) + ".")
        parts.append(f"Compatible avec le style {style.value}.")
        return " ".join(parts)