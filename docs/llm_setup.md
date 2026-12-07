# LLM local : Qwen3-VL 4B avec Ollama (Membre 1)

Le projet utilise par défaut `qwen3:1.7b` (léger, ~46 s/analyse sur CPU).
Le modèle du cahier des charges `qwen3-vl:4b` reste utilisable en alternative
(`LLM_MODEL=qwen3-vl:4b` dans `.env`) mais est ~6x plus lent sur CPU.

```bash
ollama pull qwen3:1.7b   # si pas encore installé
```

## Pourquoi l'API native d'Ollama
Les modèles Qwen3 sont des variantes **Thinking** (réflexion activée par défaut) : plus lents, et la
réflexion peut gêner la sortie JSON. Le service appelle donc `/api/chat` avec :
- `think: false`  : coupe la réflexion ;
- `format: <schéma>` : le JSON est contraint par le schéma Pydantic ;
- `temperature: 0`, `seed: 42` : réponses reproductibles ;
- `num_ctx: 8192` : contexte suffisant (Ollama en prend un petit par défaut).

## Mise en route
1. Ollama doit tourner (sous Windows, l'icône est dans la barre des tâches ; sinon `ollama serve`).
2. `copy .env.example .env` (rien à modifier si `ollama list` contient `qwen3:1.7b`).
3. Vérifier :
```bash
python -m src.services.llm_service
python -m src.services.requirements_analyzer tests/fixtures/projects/e_learning.txt
RUN_LIVE_LLM=1 pytest tests/test_requirements_live.py -s    # évaluation réelle des 5 projets
pytest                                                      # tests hors-ligne
```
(Sous PowerShell : `$env:RUN_LIVE_LLM=1; pytest tests/test_requirements_live.py -s`.)

Le premier appel charge le modèle en mémoire (plus long). `OLLAMA_KEEP_ALIVE=10m` le garde
chargé ensuite, et le cache disque rend les relances identiques instantanées.

## Problèmes courants
- « Ollama injoignable » : lancer Ollama ; vérifier `OLLAMA_HOST` (défaut `http://localhost:11434`).
- « Modèle introuvable » : `ollama list` et corriger `LLM_MODEL` dans `.env`.
- Timeout (CPU lent, ~6 tok/s) : le défaut est `LLM_TIMEOUT=900`. Si un appel dépasse
  encore, augmentez-le. Réponse tronquée : augmentez `LLM_MAX_TOKENS`.
- Pour réactiver la réflexion (déconseillé) : `LLM_THINK=true`.

## Alternative (LM Studio / llama.cpp)
`LLM_PROVIDER=openai`, `LLM_BASE_URL=http://localhost:1234/v1` (LM Studio) ou `:8080/v1` (llama.cpp),
et `LLM_MODEL` = identifiant affiché par `python -m src.services.llm_service`.
