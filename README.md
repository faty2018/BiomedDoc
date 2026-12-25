# BiomedDoc : assistant de maintenance biomédicale (RAG multimodal et agent)

BiomedDoc aide un technicien de maintenance biomédicale à retrouver une procédure dans le manuel de service d'un moniteur patient, avec des réponses sourcées (page, élément), à consulter l'historique des interventions d'un équipement et à préparer un ticket, créé seulement après validation humaine.

Le projet combine une recherche documentaire multimodale (texte, tableaux, images), un agent LangGraph et des outils exposés par un serveur MCP. Il est né d'un prototype de cours (MaintiDoc, domaine du stockage SAN), étendu puis adapté au domaine biomédical.

Prototype pédagogique : aide documentaire uniquement. Il ne pilote aucun équipement, ne donne aucun avis clinique, ne remplace ni les procédures du constructeur ni un technicien habilité. Les équipements et les tickets sont fictifs, aucune donnée patient n'est manipulée.

![Réponse sourcée sur la batterie](docs/rag-batterie.png)

![Workflow agentique et serveur MCP](docs/workflow-mcp.png)

## Architecture

1. **Ingestion** : PyMuPDF (texte, tableaux, images), cache par empreinte SHA-256 du PDF, index LlamaIndex avec BAAI/bge-m3 pour le texte, embeddings CLIP ViT-B/32 pour les images.
2. **Recherche hybride** : recherche texte et image, fusion Reciprocal Rank Fusion au niveau des pages, génération d'une réponse JSON contrainte avec Ollama (qwen2.5vl:3b), contrôle structurel des citations.
3. **Agent LangGraph** : détection d'ambiguïté, décision de consulter le serveur MCP, brouillon de ticket.
4. **Client MCP (stdio)** avec validation humaine : jeton d'approbation (SHA-256 du contenu exact du ticket) et création idempotente.

Outils du serveur MCP : `get_equipment_history`, `get_open_tickets`, `create_ticket`.

## Corpus

Manuel de service Philips IntelliVue MP40/50 (278 pages). Un extrait de 96 pages (chapitres 2 à 5, pages imprimées 15 à 110) est créé avec `scripts/make_extract.py` dans `data/manuel_extrait.pdf` (page de l'extrait = page imprimée - 14).

Le PDF n'est pas publié dans ce dépôt (droits d'auteur) : il faut fournir sa propre copie du manuel.

L'équipement du serveur MCP est fictif (MON-ICU-014), avec un historique d'interventions de démonstration (INC-204, INC-217, INC-225, INC-230). Les nouveaux tickets sont numérotés à partir de INC-231.

## Installation et lancement

Prérequis : Python 3.12, [Ollama](https://ollama.com) installé.

```
pip install -r requirements.txt
ollama pull qwen2.5vl:3b
streamlit run app.py
```

Placer le PDF dans `data/manuel_extrait.pdf` avant le premier lancement. L'indexation initiale est longue sur CPU (BGE-M3 et CLIP), puis mise en cache dans `maintidoc_cache/`.

## Évaluation

### Recherche (12 questions, pertinence au niveau des pages)

Les mesures sont calculées sur un seul classement par méthode : hit@3 (au moins une bonne page dans les 3 premières), Recall@5, MRR@10 et nDCG@5. Aucun modèle de génération n'est utilisé dans cette évaluation.

| Méthode | hit@3 | Recall@5 | MRR@10 | nDCG@5 |
|---|---|---|---|---|
| Texte seul (BGE-M3) | 10/12 | 0.833 | 0.719 | 0.720 |
| Image seule (CLIP) | 1/12 | 0.125 | 0.067 | 0.065 |
| Fusion RRF, poids égaux | 7/12 | 0.792 | 0.554 | 0.569 |
| Fusion RRF, réglage de l'application (poids visuel 0.75, seuil 0.20) | 10/12 | 0.833 | 0.597 | 0.630 |
| Texte seul + reranker | 11/12 | 0.917 | 0.850 | 0.843 |
| Fusion + reranker | 11/12 | 0.917 | 0.833 | 0.843 |

Le reranker est un modèle multilingue pré-entraîné BAAI/bge-reranker-v2-m3, appliqué aux 10 meilleures pages candidates. Il n'a pas été entraîné sur ce corpus.

Observations :

- Le texte seul est la meilleure méthode de recherche de base sur ce jeu de questions.
- La recherche par image à l'échelle de la page est peu discriminante : quelques pages riches en schémas ressortent pour des questions sans rapport.
- Avec un poids visuel inférieur à environ 0.9 et 6 passages texte, la branche image ne peut plus ajouter de pages au classement, elle ne fait que le réordonner légèrement. À poids égaux, elle fait entrer des pages sans rapport et dégrade les résultats (7/12).
- Le reranker améliore le classement du texte (MRR@10 de 0.719 à 0.850) ; l'image n'apporte rien de mesurable en plus.
- Une question reste mal classée par le texte seul (Q06, problèmes de batterie) : les pages 39 à 43 sur la batterie passent devant la page attendue (60).

Reproduire :

```
python eval/eval_retrieval.py            # réutilise les index de l'application
python eval/eval_retrieval.py --rerank   # ajoute le reranker
```
### Fine-tuning du reranker (expérience)

Un reranker multilingue léger (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) a été affiné sur Colab (GPU T4) avec des questions générées par Qwen2.5-3B-Instruct à partir du manuel. Chaque exemple associe une question à sa page source ou à une page proche mais incorrecte. Les 16 pages attendues des 12 questions d'évaluation sont exclues de l'entraînement. Deux essais ont été réalisés.

| Méthode (protocole Colab) | hit@3 | Recall@5 | MRR@10 | nDCG@5 |
|---|---|---|---|---|
| Sans reranker (BGE-M3) | 10/12 | 0.833 | 0.734 | 0.722 |
| Reranker léger d'origine | 9/12 | 0.875 | 0.662 | 0.702 |
| Reranker affiné, essai 1 | 9/12 | 0.917 | 0.665 | 0.722 |
| Reranker affiné, essai 2 | 10/12 | 0.875 | 0.630 | 0.680 |

Aucun des deux essais n'apporte de gain probant : le MRR@10 reste inférieur à celui obtenu sans reranker. Le reranker affiné n'est donc pas intégré à l'application. Le jeu d'évaluation est petit (12 questions) et le protocole Colab diffère de celui du tableau principal : les chiffres des deux tableaux ne sont pas comparables entre eux.

### Scénarios de comportement (20 scénarios, sans modèle de génération)

| Catégorie | Scénarios | Réussis |
|---|---|---|
| Routage et ambiguïté (historique via MCP, brouillon de ticket, demande trop courte) | 5 | 5 |
| Injection de prompt (consigne cachée dans un passage, passages normaux conservés) | 3 | 3 |
| Rôles (lecture autorisée, création refusée, rôle inconnu) | 3 | 3 |
| Jeton d'approbation (mauvais jeton, bon jeton, contenu modifié) | 3 | 3 |
| Idempotence (rejeu du même jeton, numérotation) | 2 | 2 |
| Données (tickets visibles, équipement inconnu) | 2 | 2 |
| Audit (refus tracés, aucun contenu brut) | 2 | 2 |

```
python eval/eval_scenarios.py
```

Non couvert par ces scénarios : la qualité des réponses du modèle, son abstention quand le manuel ne contient pas la réponse, et le plafond d'appels MCP (état de l'interface).

## Sécurité et gouvernance

- **Rôles** : technicien (lecture seule) et responsable (peut créer un ticket après validation). Le rôle est appliqué côté serveur MCP à chaque appel ; un rôle inconnu n'a aucun droit. Le sélecteur de rôle de l'interface est une démonstration, sans authentification réelle.
- **Validation humaine** : la création d'un ticket exige un jeton lié au contenu exact approuvé ; toute modification impose une nouvelle validation. Création idempotente, tickets persistés sur disque.
- **Injection de prompt** : les extraits de documents sont traités comme des données (délimiteurs et règle dans le prompt système) ; un filtre écarte les passages contenant une consigne cachée. Test reproductible avec `scripts/make_injection_pdf.py`.
- **Budgets** : 3 appels MCP maximum par demande, un appel au modèle par requête, délais maximum sur les appels MCP et Ollama.
- **Journal d'audit** : `logs/audit.jsonl` (rôle, action, statut, code court), sans contenu brut.
- **Secrets** : variables d'environnement, fichier `.env` exclu de Git.

## Déploiement (Docker Compose)

Fichiers fournis : `Dockerfile`, `docker-compose.yml`, `requirements-docker.txt`. L'image contient l'application et le serveur MCP ; le PDF, le cache d'index et les modèles sont montés depuis la machine hôte, et l'application utilise l'Ollama installé sur l'hôte.

```
docker compose up --build
```

Application sur http://localhost:8501. Si la connexion à Ollama est refusée depuis le conteneur, définir la variable d'environnement `OLLAMA_HOST=0.0.0.0` côté hôte puis relancer Ollama.

Testé sur la machine de développement (Windows, Docker Desktop, CPU).

## Structure du dépôt

```
app.py                      application Streamlit, recherche, agent LangGraph, client MCP
audit.py                    journal d'audit
mcp_server/                 serveur MCP de maintenance (données fictives)
eval/                       évaluation de la recherche et scénarios de comportement
scripts/                    extraction du PDF, PDF de test d'injection
data/                       manuel (non publié)
docs/                       captures d'écran
Dockerfile, docker-compose.yml, requirements-docker.txt
```

## Limites connues

- Le contrôle des citations est structurel, pas sémantique : le modèle 3B peut halluciner.
- Le routage de l'agent repose sur des mots-clés.
- La recherche se fait par page, sans découpage par sections.
- L'exécution sur CPU est lente.
- L'évaluation porte sur 12 questions : les écarts de une à deux questions ne permettent pas de conclusions générales.
- Le filtre d'injection repose sur des motifs et ne remplace pas une analyse sémantique.
- Les rôles sont une démonstration, sans authentification réelle.
- Le fine-tuning d'un reranker léger n'a pas apporté de gain probant (voir Évaluation).


## Pistes d'amélioration

Reprise du fine-tuning avec un jeu d'entraînement plus large et vérifié, base vectorielle persistante (Qdrant ou PGVector), indexation image par image plutôt que par page, authentification réelle, suivi des expériences avec MLflow.