"""Export de fichiers (rapports). Propriétaire : Partagé."""

from pathlib import Path

from config.settings import OUTPUT_DIR


def save_text(filename: str, content: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / filename
    path.write_text(content, encoding="utf-8")
    return path
