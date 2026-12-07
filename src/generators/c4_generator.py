import re
from src.core.schemas import ArchitectureModel

def generate_c4_diagram(model: ArchitectureModel) -> str:
    # Syntaxe de base
    mermaid_code = "flowchart TD\n"
    
    if not model.components:
        return "flowchart TD\n    A[Pas de composants]"

    # Dictionnaire pour faire le lien entre l'ID d'origine et l'ID propre
    id_map = {}
    
    # 1. Création des nœuds (Composants)
    for i, comp in enumerate(model.components):
        # On crée un ID totalement sûr (ex: c1, c2, c3)
        safe_id = f"C{i}"
        id_map[comp.id] = safe_id
        
        # On nettoie le nom pour enlever les caractères spéciaux qui cassent Mermaid
        safe_name = re.sub(r'[^a-zA-Z0-9 àâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ_-]', ' ', comp.name).strip()
        if not safe_name:
            safe_name = f"Composant {i+1}"
            
        mermaid_code += f'    {safe_id}["{safe_name}"]\n'
    
    # 2. Création des relations (Flèches)
    has_relations = False
    for rel in model.relationships:
        source = id_map.get(rel.source)
        target = id_map.get(rel.target)
        
        # On ne trace la flèche que si les deux composants existent
        if source and target:
            mermaid_code += f"    {source} --> {target}\n"
            has_relations = True
            
    # Si aucune relation n'est trouvée, on met une flèche bidon pour éviter le bug de Mermaid
    if not has_relations and len(model.components) > 1:
        mermaid_code += f"    C0 -.-> C1\n"

    return mermaid_code