import re
from src.core.schemas import ArchitectureModel

def generate_sequence_diagram(model: ArchitectureModel) -> str:
    """Génère un diagramme de séquence basique pour un scénario de connexion."""
    mermaid_code = "sequenceDiagram\n"
    
    # On simule un scénario : L'utilisateur se connecte au Frontend qui appelle le Backend
    # et vérifie dans la base de données.
    
    mermaid_code += "    actor Utilisateur\n"
    mermaid_code += "    participant Frontend\n"
    mermaid_code += "    participant Backend\n"
    mermaid_code += "    participant Auth\n"
    
    mermaid_code += "    Utilisateur->>Frontend: Saisit ses identifiants\n"
    mermaid_code += "    Frontend->>Backend: POST /login\n"
    mermaid_code += "    Backend->>Auth: Vérifie les identifiants\n"
    mermaid_code += "    Auth-->>Backend: OK (JWT Token)\n"
    mermaid_code += "    Backend-->>Frontend: 200 OK (Token)\n"
    mermaid_code += "    Frontend-->>Utilisateur: Affiche le tableau de bord\n"
    
    return mermaid_code