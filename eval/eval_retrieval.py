"""Évaluation de la recherche MaintiDoc sur les questions Q01 à Q12 du manuel.

Pour chaque question, on compare les pages attendues (section 7 du manuel)
aux pages classées par :
  - texte seul (BGE-M3)
  - image seule (CLIP)
  - fusion RRF (texte + image), comme dans l'application

Mesures :
  - hit@3 / full@3 : bonne page (ou toutes les bonnes pages) dans les 3
    premières, comme la première version du script et l'application
  - Recall@5, MRR@10, nDCG@5 : mesures demandées par le cahier des charges
    (calculées au niveau des pages, pertinence binaire)

Aucun modèle de génération (Ollama) n'est utilisé : seulement la recherche.
Résultats : tableau dans le terminal + fichier eval_retrieval_results.csv

Lancement (fermer l'application Streamlit avant, pour libérer la RAM) :
    python src/lab_tayebifatimazahra/maintidoc/eval_retrieval.py
"""
from __future__ import annotations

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
OUT_CSV = APP_DIR / "results" / "eval_retrieval_results.csv"
TOP_PAGES = 3  # comme le curseur "Pages retenues après fusion" de l'application

# Pages attendues d'après la section 7 du manuel (numéros de pages du PDF).
# Q01 : FIG-01 (p2) et FIG-02 (p3) ; Q04 : INC-117 (p7) et FIG-03 (p4), etc.
# visual = requête CLIP, en anglais (CLIP comprend mieux l'anglais).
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


def fuse_rrf(text_hits, visual_hits, k=60):
    """Même fusion que app.py : au niveau des pages, sur les rangs."""
    totals = {}
    for hits in (text_hits, visual_hits):
        seen = set()
        for h in hits:
            p = h["page"]
            if p in seen:
                continue
            seen.add(p)
            totals[p] = totals.get(p, 0) + 1.0 / (k + h["rank"])
    return [p for p, _ in sorted(totals.items(), key=lambda x: -x[1])]


def score(expected, got):
    """hit = au moins une page attendue retrouvée ; full = toutes."""
    return bool(expected & set(got)), expected <= set(got)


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


APP_TEXT_DEPTH, APP_VISUAL_DEPTH = 8, 6  # profondeurs utilisées par app.py


def evaluate(questions, text_fn, visual_fn, top_pages=TOP_PAGES):
    """text_fn / visual_fn renvoient des résultats profonds (classement complet)."""
    rows = []
    for item in questions:
        t_full = text_fn(item["q"])
        v_full = visual_fn(item["visual"])
        exp = item["pages"]
        # Classements de pages, du meilleur au moins bon
        rank_text = unique_pages(t_full, 99)
        rank_image = unique_pages(v_full, 99)
        rank_fusion = fuse_rrf(t_full, v_full)
        # Fusion "comme l'application" : profondeurs 8 (texte) et 6 (image)
        app_fusion = fuse_rrf(t_full[:APP_TEXT_DEPTH], v_full[:APP_VISUAL_DEPTH])
        row = {"id": item["id"], "question": item["q"], "attendues": sorted(exp),
               "texte": rank_text[:top_pages], "image": rank_image[:top_pages],
               "fusion": app_fusion[:top_pages]}
        for name, top3, ranking in (("texte", rank_text[:top_pages], rank_text),
                                    ("image", rank_image[:top_pages], rank_image),
                                    ("fusion", app_fusion[:top_pages], rank_fusion)):
            hit, full = score(exp, top3)
            r5, rr, nd = ranking_metrics(exp, ranking)
            row.update({f"{name}_hit": hit, f"{name}_full": full,
                        f"{name}_recall5": round(r5, 3), f"{name}_mrr10": round(rr, 3),
                        f"{name}_ndcg5": round(nd, 3)})
        rows.append(row)
    return rows


def summarize(rows):
    n = len(rows)
    out = [f"{'methode':8s} {'hit@3':>7s} {'full@3':>7s} {'Recall@5':>9s} {'MRR@10':>8s} {'nDCG@5':>8s}"]
    for name in ("texte", "image", "fusion"):
        hit = sum(r[f"{name}_hit"] for r in rows)
        full = sum(r[f"{name}_full"] for r in rows)
        rec = sum(r[f"{name}_recall5"] for r in rows) / n
        mrr = sum(r[f"{name}_mrr10"] for r in rows) / n
        ndcg = sum(r[f"{name}_ndcg5"] for r in rows) / n
        out.append(f"{name:8s} {hit:>4d}/{n:<2d} {full:>4d}/{n:<2d} {rec:>9.3f} {mrr:>8.3f} {ndcg:>8.3f}")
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


def main():
    import numpy as np
    import pandas as pd
    from llama_index.core import Document, VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from sentence_transformers import SentenceTransformer

    if not PDF.exists():
        sys.exit(f"PDF introuvable : {PDF}")
    print("Extraction du PDF...")
    texts, tables, images = load_pdf(PDF)
    print(f"  {len(texts)} pages de texte, {len(tables)} tableaux, {len(images)} images")

    print("Index texte (BGE-M3, CPU)...")
    emb = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device="cpu")
    docs = [Document(text=d["text"], metadata={"page": d["page"], "id": d["id"]})
            for d in [*texts, *tables]]
    index = VectorStoreIndex.from_documents(docs, embed_model=emb)
    retriever = index.as_retriever(similarity_top_k=20)

    def text_fn(query):
        return [{"page": int(h.node.metadata["page"]), "rank": r}
                for r, h in enumerate(retriever.retrieve(query), 1)]

    clip, vectors = None, None
    if images:
        print("Index image (CLIP, CPU)...")
        clip = SentenceTransformer("sentence-transformers/clip-ViT-B-32", device="cpu")
        vectors = np.asarray(clip.encode([x["image"] for x in images],
                                         normalize_embeddings=True,
                                         show_progress_bar=False), dtype=np.float32)

    def visual_fn(query):
        if clip is None:
            return []
        q = np.asarray(clip.encode([query], normalize_embeddings=True), dtype=np.float32)[0]
        order = np.argsort(-(vectors @ q))[:20]
        return [{"page": images[i]["page"], "rank": r} for r, i in enumerate(order, 1)]

    print("Évaluation...")
    rows = evaluate(QUESTIONS, text_fn, visual_fn)
    df = pd.DataFrame(rows)
    df["attendues"] = df["attendues"].apply(json.dumps)
    for col in ("texte", "image", "fusion"):
        df[col] = df[col].apply(json.dumps)  # top 3 pages
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print()
    for r in rows:
        mark = "OK " if r["fusion_hit"] else "RATE"
        print(f"{mark} {r['id']} attendues={r['attendues']} "
              f"texte={r['texte']} image={r['image']} fusion={r['fusion']}")
    print()
    print(summarize(rows))
    print(f"\nRésultats enregistrés dans : {OUT_CSV}")


if __name__ == "__main__":
    main()