"""Évaluation de la recherche BiomedDoc sur les questions Q01 à Q12 du manuel.

Pour chaque question, on compare les pages attendues aux pages classées par :
  - texte seul (BGE-M3)
  - image seule (CLIP)
  - fusion RRF pondérée (texte + image), avec plusieurs réglages du poids
    visuel et du seuil CLIP, dont celui de l'application
  - (option --rerank) reranker multilingue pré-entraîné appliqué aux 10
    meilleures pages du texte seul et de la fusion de l'application

Correction par rapport à la version précédente : pour chaque méthode, TOUTES
les mesures (hit@3, full@3, Recall@5, MRR@10, nDCG@5) sont calculées sur le
MÊME classement. Avant, hit@3 venait d'une fusion aux profondeurs de
l'application (6 passages texte, 4 images) et les autres mesures d'une
fusion sur 20 passages.

Mesures au niveau des pages, pertinence binaire.
Aucun modèle de génération (Ollama) n'est utilisé : seulement la recherche.

Lancement (fermer l'application Streamlit avant, pour libérer la RAM), depuis
le dossier du projet :
    python eval/eval_retrieval.py            # réutilise les index de l'application
    python eval/eval_retrieval.py --rerank   # ajoute le reranker

Par défaut, le script réutilise le cache de l'application (maintidoc_cache/ :
index texte BGE-M3 et embeddings CLIP déjà calculés). C'est rapide (quelques
secondes de recherche) et fidèle à l'application. Si ce cache n'existe pas,
le script reconstruit les index lui-même (lent, plusieurs dizaines de minutes
sur CPU) ; --rebuild force cette reconstruction ; --cache réutilise alors
hits_cache.json.

Résultats dans eval/results/ : eval_summary.csv, eval_per_question.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
PDF = ROOT / "data" / "manuel_extrait.pdf"
RESULTS_DIR = APP_DIR / "results"
HITS_CACHE = RESULTS_DIR / "hits_cache.json"

TOP_PAGES = 3          # pour hit@3 / full@3
DEEP = 20              # profondeur de recherche brute (texte et image)
APP_TEXT_K = 6         # passages texte utilisés par l'application
APP_VISUAL_K = 4       # images utilisées par l'application
APP_VISUAL_WEIGHT = 0.75
APP_MIN_VISUAL = 0.20
RERANK_CANDIDATES = 10
RERANKER_NAME = "BAAI/bge-reranker-v2-m3"

# Pages attendues (numéros de pages de data/manuel_extrait.pdf).
# visual = requête CLIP écrite à la main, en anglais. Dans l'application, la
# requête visuelle est la question française traduite par dictionnaire : elle
# est moins bonne, donc l'éval est ici plutôt favorable à la branche image.
QUESTIONS = [
    {"id": "Q01", "q": "Quelle est la frequence recommandee de maintenance preventive ?", "pages": {20, 21},
     "visual": "table of recommended frequency for preventive maintenance and performance tests"},
    {"id": "Q02", "q": "Comment faire le test de fuite du module de pression non invasive NBP ?", "pages": {24},
     "visual": "NBP leakage test setup with cuff tubing and manometer"},
    {"id": "Q03", "q": "Comment conditionner une batterie ?", "pages": {42, 43},
     "visual": "battery status window on the monitor screen"},
    {"id": "Q04", "q": "Comment calibrer l'ecran tactile ?", "pages": {44},
     "visual": "touchscreen calibration screen with target points"},
    {"id": "Q05", "q": "Que faire si l'ecran integre reste noir ?", "pages": {55},
     "visual": "troubleshooting table integrated display is blank"},
    {"id": "Q06", "q": "Quels sont les problemes lies a la batterie et leurs solutions ?", "pages": {60},
     "visual": "troubleshooting table battery related problems"},
    {"id": "Q07", "q": "Ou trouver la liste des codes d'erreur du moniteur ?", "pages": {73},
     "visual": "list of error codes table"},
    {"id": "Q08", "q": "Que verifier en cas de probleme de lampes d'alarme ?", "pages": {65},
     "visual": "alarm lamps on top of the patient monitor"},
    {"id": "Q09", "q": "Comment remplacer les tubes de retroeclairage ?", "pages": {80},
     "visual": "backlight tubes exchange inside the monitor"},
    {"id": "Q10", "q": "Comment retirer l'ecran tactile ?", "pages": {85},
     "visual": "removing the touchscreen from the front of the monitor"},
    {"id": "Q11", "q": "Comment s'organise le flux de donnees du moniteur ?", "pages": {8, 12},
     "visual": "software block diagram data flow of the monitor"},
    {"id": "Q12", "q": "Quels tests de securite electrique faut-il effectuer ?", "pages": {35, 36},
     "visual": "electrical safety test setup with safety analyzer"},
]

# Réglages de fusion testés : (nom, poids texte, poids visuel, seuil CLIP)
FUSION_CONFIGS = [
    ("fusion poids egaux 1.0/1.0, sans seuil", 1.0, 1.0, 0.0),
    ("fusion poids visuel 0.75, sans seuil", 1.0, 0.75, 0.0),
    ("fusion poids visuel 0.5, sans seuil", 1.0, 0.5, 0.0),
    ("fusion poids visuel 0.25, sans seuil", 1.0, 0.25, 0.0),
    ("fusion application (0.75, seuil 0.20)", 1.0, APP_VISUAL_WEIGHT, APP_MIN_VISUAL),
    ("fusion poids visuel 0.25, seuil 0.20", 1.0, 0.25, APP_MIN_VISUAL),
]
APP_CONFIG_NAME = "fusion application (0.75, seuil 0.20)"


# ---------- Logique pure (testable sans modèle) ----------

def unique_pages(hits, n):
    """Pages distinctes dans l'ordre du classement, au plus n."""
    pages = []
    for h in hits:
        if h["page"] not in pages:
            pages.append(h["page"])
        if len(pages) == n:
            break
    return pages


def fuse_rrf(text_hits, visual_hits, k=60, text_weight=1.0, visual_weight=1.0,
             min_visual_score=0.0):
    """Même logique que app.py : RRF pondérée au niveau des pages, la meilleure
    position de chaque page compte, les images sous le seuil CLIP sont ignorées."""
    best_text, best_visual = {}, {}
    for h in text_hits:
        p = h["page"]
        if p not in best_text or h["rank"] < best_text[p]:
            best_text[p] = h["rank"]
    for h in visual_hits:
        if float(h.get("score", 1.0)) < min_visual_score:
            continue
        p = h["page"]
        if p not in best_visual or h["rank"] < best_visual[p]:
            best_visual[p] = h["rank"]
    totals = {}
    for p, r in best_text.items():
        totals[p] = totals.get(p, 0.0) + text_weight / (k + r)
    for p, r in best_visual.items():
        totals[p] = totals.get(p, 0.0) + visual_weight / (k + r)
    return [p for p, _ in sorted(totals.items(), key=lambda x: (-x[1], x[0]))]


def ranking_metrics(expected, ranking):
    """Recall@5, MRR@10, nDCG@5 au niveau des pages (pertinence binaire)."""
    recall5 = len(expected & set(ranking[:5])) / len(expected)
    rr = 0.0
    for i, p in enumerate(ranking[:10], 1):
        if p in expected:
            rr = 1.0 / i
            break
    dcg = sum(1.0 / math.log2(i + 1) for i, p in enumerate(ranking[:5], 1) if p in expected)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(expected), 5) + 1))
    return recall5, rr, (dcg / idcg if idcg else 0.0)


def score_ranking(expected, ranking, top_pages=TOP_PAGES):
    """Toutes les mesures sur UN SEUL classement."""
    top = set(ranking[:top_pages])
    r5, rr, nd = ranking_metrics(expected, ranking)
    return {"hit": bool(expected & top), "full": expected <= top,
            "recall5": round(r5, 3), "mrr10": round(rr, 3), "ndcg5": round(nd, 3)}


def build_rankings(text_hits, visual_hits):
    """Un classement de pages par méthode, pour une question."""
    rankings = {
        "texte seul": unique_pages(text_hits, 99),
        "image seule": unique_pages(visual_hits, 99),
    }
    t_app, v_app = text_hits[:APP_TEXT_K], visual_hits[:APP_VISUAL_K]
    for name, tw, vw, thr in FUSION_CONFIGS:
        rankings[name] = fuse_rrf(t_app, v_app, text_weight=tw, visual_weight=vw,
                                  min_visual_score=thr)
    return rankings


def rerank_pages(question, candidates, page_text, scorer, cache):
    """Reclasse des pages candidates avec un modèle de reranking.
    scorer(list[(question, texte)]) -> list[float]. cache évite de recalculer."""
    todo = [p for p in candidates if (question, p) not in cache]
    if todo:
        scores = scorer([(question, page_text.get(p, "")) for p in todo])
        for p, s in zip(todo, scores):
            cache[(question, p)] = float(s)
    return sorted(candidates, key=lambda p: -cache[(question, p)])


def evaluate(questions, hits_by_id, page_text=None, scorer=None):
    """Retourne {méthode: {id_question: (classement, mesures)}}."""
    results = {}
    cache = {}
    for item in questions:
        h = hits_by_id[item["id"]]
        rankings = build_rankings(h["text"], h["visual"])
        if scorer is not None:
            for base in ("texte seul", APP_CONFIG_NAME):
                cands = rankings[base][:RERANK_CANDIDATES]
                reranked = rerank_pages(item["q"], cands, page_text, scorer, cache)
                rankings[f"{base} + reranker"] = reranked
        for name, ranking in rankings.items():
            results.setdefault(name, {})[item["id"]] = (
                ranking, score_ranking(item["pages"], ranking))
    return results


def summarize(results, n_questions):
    lines = [f"{'methode':42s} {'hit@3':>6s} {'full@3':>7s} {'Recall@5':>9s} {'MRR@10':>8s} {'nDCG@5':>8s}"]
    table = []
    for name, per_q in results.items():
        ms = [m for _, m in per_q.values()]
        n = len(ms)
        row = {"methode": name, "hit3": sum(m["hit"] for m in ms),
               "full3": sum(m["full"] for m in ms),
               "recall5": sum(m["recall5"] for m in ms) / n,
               "mrr10": sum(m["mrr10"] for m in ms) / n,
               "ndcg5": sum(m["ndcg5"] for m in ms) / n, "n": n}
        table.append(row)
        lines.append(f"{name:42s} {row['hit3']:>3d}/{n:<2d} {row['full3']:>4d}/{n:<2d} "
                     f"{row['recall5']:>9.3f} {row['mrr10']:>8.3f} {row['ndcg5']:>8.3f}")
    return "\n".join(lines), table


def markdown_table(table):
    out = ["| Methode | hit@3 | Recall@5 | MRR@10 | nDCG@5 |", "|---|---|---|---|---|"]
    for r in table:
        out.append(f"| {r['methode']} | {r['hit3']}/{r['n']} | {r['recall5']:.3f} | "
                   f"{r['mrr10']:.3f} | {r['ndcg5']:.3f} |")
    return "\n".join(out)


# ---------- Partie qui charge les vrais modèles ----------

def load_pdf(path):
    import pymupdf
    from PIL import Image
    doc = pymupdf.open(path)
    texts, tables, images = [], [], []
    for i, page in enumerate(doc):
        p = i + 1
        text = page.get_text("text", sort=True).strip()
        if text:
            texts.append({"id": f"P{p:02d}-TEXT", "page": p, "type": "texte", "text": text})
        try:
            for j, table in enumerate(page.find_tables().tables, 1):
                rows = [[str(v or "").strip() for v in r] for r in table.extract()]
                if rows:
                    tables.append({"id": f"P{p:02d}-TAB{j:02d}", "page": p, "type": "tableau",
                                   "text": "\n".join(" | ".join(r) for r in rows)})
        except Exception:
            pass
        seen = set()
        for j, info in enumerate(page.get_images(full=True), 1):
            xref = info[0]
            if xref in seen:
                continue
            seen.add(xref)
            try:
                im = Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("RGB")
                if im.width < 120 or im.height < 85:
                    continue
                images.append({"id": f"P{p:02d}-IMG{j:02d}", "page": p, "image": im})
            except Exception:
                continue
    doc.close()
    return texts, tables, images


def compute_hits(texts, tables, images):
    """Recherche brute (profondeur DEEP) texte et image, avec les scores."""
    import numpy as np
    from llama_index.core import Document, VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from sentence_transformers import SentenceTransformer

    print("Index texte (BGE-M3, CPU)...")
    emb = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device="cpu")
    docs = [Document(text=d["text"], metadata={"page": d["page"], "id": d["id"]})
            for d in [*texts, *tables]]
    index = VectorStoreIndex.from_documents(docs, embed_model=emb)
    retriever = index.as_retriever(similarity_top_k=DEEP)

    def text_fn(query):
        return [{"page": int(h.node.metadata["page"]), "rank": r, "score": float(h.score or 0.0)}
                for r, h in enumerate(retriever.retrieve(query), 1)]

    clip, vectors = None, None
    if images:
        print("Index image (CLIP, CPU)...")
        clip = SentenceTransformer("sentence-transformers/clip-ViT-B-32", device="cpu")
        vectors = np.asarray(clip.encode([x["image"] for x in images], normalize_embeddings=True,
                                         show_progress_bar=False), dtype=np.float32)

    def visual_fn(query):
        if clip is None:
            return []
        q = np.asarray(clip.encode([query], normalize_embeddings=True), dtype=np.float32)[0]
        sims = vectors @ q
        order = np.argsort(-sims)[:DEEP]
        return [{"page": images[int(i)]["page"], "rank": r, "score": float(sims[int(i)])}
                for r, i in enumerate(order, 1)]

    print("Recherche pour chaque question...")
    return {item["id"]: {"q": item["q"], "visual_q": item["visual"],
                         "text": text_fn(item["q"]), "visual": visual_fn(item["visual"])}
            for item in QUESTIONS}


def load_or_compute_hits(use_cache, texts, tables, images):
    if use_cache and HITS_CACHE.exists():
        cached = json.loads(HITS_CACHE.read_text(encoding="utf-8"))
        same = all(cached.get(it["id"], {}).get("q") == it["q"]
                   and cached.get(it["id"], {}).get("visual_q") == it["visual"]
                   for it in QUESTIONS)
        if same:
            print(f"Résultats de recherche relus depuis {HITS_CACHE.name}")
            return cached
        print("Questions modifiées : le cache est ignoré.")
    hits = compute_hits(texts, tables, images)
    HITS_CACHE.write_text(json.dumps(hits, ensure_ascii=False), encoding="utf-8")
    return hits


def find_app_cache():
    """Dossier de cache de l'application pour data/manuel_extrait.pdf, s'il existe."""
    if not PDF.exists():
        return None
    doc_hash = hashlib.sha256(PDF.read_bytes()).hexdigest()[:16]
    d = ROOT / "maintidoc_cache" / doc_hash
    needed = [d / "text_index" / "docstore.json", d / "clip_embeddings.npz", d / "manifest.json"]
    return d if all(p.exists() for p in needed) else None


def hits_from_app_cache(cache_dir):
    """Recherche brute sur les index déjà construits par l'application.
    Retourne (hits, texte par page)."""
    import numpy as np
    from llama_index.core import Settings, StorageContext, load_index_from_storage
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from sentence_transformers import SentenceTransformer

    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    page_of = {r["id"]: int(r["page"]) for r in manifest}
    npz = np.load(cache_dir / "clip_embeddings.npz", allow_pickle=True)
    img_ids = [str(x) for x in npz["ids"]]
    img_embs = np.asarray(npz["embs"], dtype=np.float32)

    print("Chargement de BGE-M3 (requêtes seulement) et de l'index texte de l'application...")
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device="cpu")
    index = load_index_from_storage(
        StorageContext.from_defaults(persist_dir=str(cache_dir / "text_index")))
    retriever = index.as_retriever(similarity_top_k=DEEP)

    print("Chargement de CLIP (requêtes seulement)...")
    clip = SentenceTransformer("sentence-transformers/clip-ViT-B-32", device="cpu")

    def text_fn(query):
        return [{"page": int(h.node.metadata["page"]), "rank": r, "score": float(h.score or 0.0)}
                for r, h in enumerate(retriever.retrieve(query), 1)]

    def visual_fn(query):
        if len(img_ids) == 0:
            return []
        q = np.asarray(clip.encode([query], normalize_embeddings=True), dtype=np.float32)[0]
        sims = img_embs @ q
        order = np.argsort(-sims)[:DEEP]
        return [{"page": page_of[img_ids[int(i)]], "rank": r, "score": float(sims[int(i)])}
                for r, i in enumerate(order, 1)]

    print(f"  {len(img_ids)} images indexées par l'application")
    hits = {item["id"]: {"q": item["q"], "visual_q": item["visual"],
                         "text": text_fn(item["q"]), "visual": visual_fn(item["visual"])}
            for item in QUESTIONS}
    page_text = {}
    for node in index.docstore.docs.values():
        p = int(node.metadata.get("page", 0))
        page_text[p] = (page_text.get(p, "") + "\n" + node.get_content()).strip()
    return hits, page_text


def make_scorer():
    from sentence_transformers import CrossEncoder
    print(f"Chargement du reranker {RERANKER_NAME} (CPU)...")
    model = CrossEncoder(RERANKER_NAME, max_length=512, device="cpu")
    return lambda pairs: model.predict(pairs, show_progress_bar=False).tolist()


def write_csvs(results, table):
    with open(RESULTS_DIR / "eval_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["methode", "hit3", "full3", "recall5", "mrr10", "ndcg5", "n"])
        w.writeheader()
        for r in table:
            w.writerow({**r, "recall5": round(r["recall5"], 3), "mrr10": round(r["mrr10"], 3),
                        "ndcg5": round(r["ndcg5"], 3)})
    with open(RESULTS_DIR / "eval_per_question.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["methode", "id", "attendues", "top5", "hit", "full", "recall5", "mrr10", "ndcg5"])
        exp = {q["id"]: sorted(q["pages"]) for q in QUESTIONS}
        for name, per_q in results.items():
            for qid, (ranking, m) in per_q.items():
                w.writerow([name, qid, json.dumps(exp[qid]), json.dumps(ranking[:5]),
                            m["hit"], m["full"], m["recall5"], m["mrr10"], m["ndcg5"]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", action="store_true", help="(reconstruction) réutiliser hits_cache.json")
    parser.add_argument("--rerank", action="store_true", help="ajouter le reranker")
    parser.add_argument("--rebuild", action="store_true", help="ignorer le cache de l'application")
    args = parser.parse_args()

    if not PDF.exists():
        sys.exit(f"PDF introuvable : {PDF}")
    RESULTS_DIR.mkdir(exist_ok=True)

    app_cache = None if args.rebuild else find_app_cache()
    if app_cache:
        print(f"Index de l'application réutilisés : {app_cache}")
        hits, page_text = hits_from_app_cache(app_cache)
    else:
        print("Cache de l'application introuvable : reconstruction des index (lent).")
        print("Extraction du PDF...")
        texts, tables, images = load_pdf(PDF)
        print(f"  {len(texts)} pages de texte, {len(tables)} tableaux, {len(images)} images")
        hits = load_or_compute_hits(args.cache, texts, tables, images)
        page_text = {}
        for d in [*texts, *tables]:
            page_text[d["page"]] = (page_text.get(d["page"], "") + "\n" + d["text"]).strip()

    scorer = make_scorer() if args.rerank else None

    print("Évaluation...")
    results = evaluate(QUESTIONS, hits, page_text=page_text, scorer=scorer)
    text, table = summarize(results, len(QUESTIONS))
    write_csvs(results, table)

    print()
    print(text)
    print("\nTableau pour le README :\n")
    print(markdown_table(table))
    print(f"\nRésultats enregistrés dans : {RESULTS_DIR}")


if __name__ == "__main__":
    main()
