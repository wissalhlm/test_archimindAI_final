"""Générateur du diagramme UML Component (Mermaid). Propriétaire : Membre 2.

Point d'entrée utilisé par src/pipeline.py (render) : generate_component(model) -> str,
stocké ensuite par le pipeline dans model.diagrams.component.
Mermaid n'a pas de type « UML component » natif : on utilise un `flowchart`
avec des stéréotypes UML, un sous-graphe « backend » contenant les composants
de type « module » (monolithes) et des flèches pointillées pour les échanges asynchrones (publishes/subscribes).
"""
from __future__ import annotations

import re

from src.core.enums import ComponentType as T, RelationType as R
from src.core.schemas import ArchitectureComponent, ArchitectureModel

STEREOTYPES = {
    T.FRONTEND: "component", T.BACKEND: "component", T.AUTH: "component",
    T.MODULE: "module", T.SERVICE: "service", T.GATEWAY: "gateway",
    T.DATABASE: "database", T.STORAGE: "storage", T.CACHE: "cache",
    T.MESSAGE_BROKER: "queue", T.EXTERNAL: "external",
}
CLASS_OF = {
    T.FRONTEND: "ui",
    T.BACKEND: "app", T.AUTH: "app", T.MODULE: "app", T.SERVICE: "app", T.GATEWAY: "app",
    T.DATABASE: "data", T.STORAGE: "data",
    T.CACHE: "infra", T.MESSAGE_BROKER: "infra",
    T.EXTERNAL: "ext",
}
CLASS_DEFS = {
    "ui": "fill:#E3F2FD,stroke:#1565C0,color:#0D47A1",
    "app": "fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20",
    "data": "fill:#FFF3E0,stroke:#EF6C00,color:#E65100",
    "infra": "fill:#F3E5F5,stroke:#6A1B9A,color:#4A148C",
    "ext": "fill:#ECEFF1,stroke:#455A64,color:#263238,stroke-dasharray:4 3",
}
REL_LABELS = {
    R.CALLS: "appelle", R.READS: "lit", R.WRITES: "écrit",
    R.PUBLISHES: "publie", R.SUBSCRIBES: "s'abonne", R.DEPENDS_ON: "dépend de",
}
ASYNC = (R.PUBLISHES, R.SUBSCRIBES)


def safe_id(raw: str) -> str:
    """Identifiant Mermaid sûr ; le préfixe évite les mots réservés (« end »…)."""
    return "c_" + re.sub(r"[^A-Za-z0-9_]", "_", raw)


def escape_label(text: str) -> str:
    return (text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
            .replace(">", "&gt;").replace("|", "&#124;").replace("\n", " "))


class ComponentDiagramGenerator:
    def __init__(self, direction: str = "LR", show_technologies: bool = True) -> None:
        if direction not in ("LR", "RL", "TB", "TD", "BT"):
            raise ValueError(f"Direction Mermaid invalide : {direction}")
        self.direction = direction
        self.show_technologies = show_technologies

    def generate(self, model: ArchitectureModel) -> str:
        if not model.components:
            raise ValueError("Modèle sans composant : diagramme impossible")
        # Les modules métier (type « module ») sont dessinés à l'intérieur du backend.
        backend = next((c.id for c in model.components if c.type == T.BACKEND), None)
        children: dict[str, list[ArchitectureComponent]] = {}
        if backend:
            children[backend] = [c for c in model.components if c.type == T.MODULE]
        nested = {c.id for kids in children.values() for c in kids}

        style = model.style.name.value if model.style else "?"
        lines = ["---", f"title: UML Component — {escape_label(model.requirements.project_name)} ({style})",
                 "---", f"flowchart {self.direction}"]
        for c in model.components:
            if c.id not in nested:
                lines += self._render(c, children, 1)
        for r in model.relationships:
            label = REL_LABELS.get(r.type, r.type.value) + (f" ({r.protocol})" if r.protocol else "")
            arrow = "-.->" if r.type in ASYNC else "-->"
            lines.append(f'    {safe_id(r.source)} {arrow}|"{escape_label(label)}"| {safe_id(r.target)}')
        lines += [f"    classDef {k} {v}" for k, v in CLASS_DEFS.items()]
        lines += [f"    class {safe_id(c.id)} {CLASS_OF.get(c.type, 'app')}" for c in model.components]
        return "\n".join(lines) + "\n"

    # ----- nœuds ---------------------------------------------------------------
    def _label(self, c: ArchitectureComponent) -> str:
        parts = [f"«{STEREOTYPES.get(c.type, 'component')}»", f"<b>{escape_label(c.name)}</b>"]
        if self.show_technologies and c.technologies:
            parts.append(f"<i>[{escape_label(', '.join(c.technologies))}]</i>")
        return "<br/>".join(parts)

    @staticmethod
    def _shape(node: str, label: str, ctype: T) -> str:
        if ctype in (T.DATABASE, T.STORAGE, T.CACHE):
            return f'{node}[("{label}")]'
        if ctype == T.MESSAGE_BROKER:
            return f'{node}[/"{label}"/]'
        if ctype == T.EXTERNAL:
            return f'{node}{{{{"{label}"}}}}'
        return f'{node}["{label}"]'

    def _render(self, c: ArchitectureComponent, children: dict, indent: int) -> list[str]:
        pad = "    " * indent
        kids = children.get(c.id, [])
        if not kids:
            return [pad + self._shape(safe_id(c.id), self._label(c), c.type)]
        out = [f'{pad}subgraph {safe_id(c.id)}_box["{self._label(c)}"]', f"{pad}    direction TB",
               pad + "    " + self._shape(safe_id(c.id), f"«interface»<br/>{escape_label(c.name)}", c.type)]
        for k in kids:
            out += self._render(k, children, indent + 1)
        out.append(f"{pad}end")
        return out


def generate_component(model: ArchitectureModel, **options) -> str:
    """Code Mermaid du diagramme UML Component (appelé par src/pipeline.py)."""
    return ComponentDiagramGenerator(**options).generate(model)