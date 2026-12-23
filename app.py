import asyncio
import json
from pathlib import Path

import numpy as np
import streamlit as st

from biomed_core import (
    DEFAULT_MODEL, DEFAULT_PDF_PATH, ROLES, build_evidence, build_or_load_indexes,
    call_mcp, check_mcp_budget, compute_bytes_sha256, detect_ambiguity, filter_injection,
    fuse_rrf, generate_answer, is_history_question, load_models, make_approval_token,
    parse_pdf_bytes, retrieve_text_hits, retrieve_visual_hits, should_consult_mcp,
    validate_citations, validate_response_contract, wants_ticket_draft,
)
from biomed_core import build_agent_graph

st.set_page_config(page_title="BiomedDoc — RAG Multimodal & Agent MCP", layout="wide")


@st.cache_resource(show_spinner="Chargement des modèles d'embeddings (BGE-M3 & CLIP)...")
def load_retrieval_models():
    return load_models()


def call_ollama_json(model_name: str, question: str, evidence: list[dict], num_ctx: int = 2048, max_images: int = 0) -> str:
    def warn(blocked):
        st.warning("Passage suspect ignoré (consigne cachée détectée) : " + ", ".join(blocked))
    return generate_answer(model_name, question, evidence, num_ctx, max_images, on_blocked=warn)


def reset_mcp_budget() -> None:
    """À appeler au début de chaque demande (clic sur un bouton d'action)."""
    st.session_state["mcp_budget_used"] = 0


def call_mcp_tool(tool_name: str, arguments: dict, role: str | None = None) -> dict:
    role = role or st.session_state.get("role", "technicien")
    used = st.session_state.get("mcp_budget_used", 0)
    check_mcp_budget(used, role, tool_name)
    st.session_state["mcp_budget_used"] = used + 1
    return asyncio.run(call_mcp(tool_name, arguments, role))


# ==============================================================================
# INTERFACE STREAMLIT
# ==============================================================================
def init_session_state():
    st.session_state.setdefault("records", [])
    st.session_state.setdefault("doc_hash", "")
    st.session_state.setdefault("text_index", None)
    st.session_state.setdefault("img_records", [])
    st.session_state.setdefault("img_embs", np.zeros((0, 512), dtype=np.float32))
    st.session_state.setdefault("search_done", False)
    st.session_state.setdefault("question", "La batterie a-t-elle un antécédent ? Prépare un ticket si nécessaire.")
    st.session_state.setdefault("ranked_pages", [])
    st.session_state.setdefault("evidence", [])
    st.session_state.setdefault("history", {})
    st.session_state.setdefault("open_tickets", {})
    st.session_state.setdefault("draft", None)
    st.session_state.setdefault("ticket_result", None)
    st.session_state.setdefault("steps_executed", [])
    st.session_state.setdefault("clarification_reason", "")


def main():
    init_session_state()
    st.title("BiomedDoc — Assistant de maintenance biomédicale")
    st.caption("Extraction PDF • Recherche hybride BGE-M3 + CLIP + RRF • Génération JSON • LangGraph & MCP avec validation humaine")

    with st.sidebar:
        st.header("Paramètres & Contraintes locales")
        role = st.selectbox("Rôle utilisateur (démo)", ROLES, key="role")
        st.caption("technicien : lecture seule. responsable : peut créer un ticket après validation.")
        st.divider()
        uploaded_pdf = st.file_uploader("Importer un manuel PDF", type=["pdf"])
        model_name = st.text_input("Modèle Ollama", value=DEFAULT_MODEL)
        top_pages = st.slider("Pages retenues après RRF", min_value=1, max_value=4, value=2)
        num_ctx = st.select_slider("Contexte Ollama (num_ctx)", options=[1024, 2048, 4096], value=2048)
        max_images = st.slider("Images transmises au VLM", min_value=0, max_value=2, value=0)

        st.divider()
        st.subheader("Pondération RRF ")
        text_weight = st.slider("Poids branche texte", min_value=0.2, max_value=2.0, value=1.0, step=0.1)
        visual_weight = st.slider("Poids branche visuelle", min_value=0.0, max_value=2.0, value=0.75, step=0.05)
        min_visual_score = st.slider("Score CLIP minimal", min_value=0.0, max_value=0.5, value=0.20, step=0.02)

    # Chargement PDF (Carte 1)
    pdf_bytes = None
    doc_label = ""
    if uploaded_pdf is not None:
        pdf_bytes = uploaded_pdf.getvalue()
        doc_label = uploaded_pdf.name
    elif DEFAULT_PDF_PATH.exists():
        pdf_bytes = DEFAULT_PDF_PATH.read_bytes()
        doc_label = DEFAULT_PDF_PATH.name

    if pdf_bytes is None:
        st.warning("Aucun PDF trouvé. Importe un fichier PDF dans la barre latérale.")
        return

    current_hash = compute_bytes_sha256(pdf_bytes)
    if st.session_state["doc_hash"] != current_hash:
        records, _ = parse_pdf_bytes(pdf_bytes, doc_label)
        embed_model, clip_model = load_retrieval_models()
        text_index, img_records, img_embs = build_or_load_indexes(records, current_hash, embed_model, clip_model)
        st.session_state["records"] = records
        st.session_state["doc_hash"] = current_hash
        st.session_state["text_index"] = text_index
        st.session_state["img_records"] = img_records
        st.session_state["img_embs"] = img_embs
        st.session_state["search_done"] = False

    records = st.session_state["records"]
    text_index = st.session_state["text_index"]
    img_records = st.session_state["img_records"]
    img_embs = st.session_state["img_embs"]

    n_txt = sum(1 for r in records if r["modality"] == "text")
    n_tab = sum(1 for r in records if r["modality"] == "table")
    n_img = sum(1 for r in records if r["modality"] == "image")
    st.info(
        f"Document actif : **{doc_label}** (`sha256: {current_hash[:12]}…`) — "
        f"**{len(records)}** éléments indexés ({n_txt} textes, {n_tab} tableaux, {n_img} images) • Cache persistant : `maintidoc_cache/{current_hash[:16]}`"
    )

    # Recherche (Carte 2)
    question = st.text_input("Question technique ou demande de maintenance", value=st.session_state["question"])
    st.session_state["question"] = question

    if st.button("Rechercher les preuves", type="primary"):
        _, clip_model = load_retrieval_models()
        t_hits = retrieve_text_hits(text_index, question, top_k=6)
        v_hits = retrieve_visual_hits(clip_model, img_records, img_embs, question, top_k=4)
        ranked = fuse_rrf(
            t_hits,
            v_hits,
            k=60,
            text_weight=text_weight,
            visual_weight=visual_weight,
            min_visual_score=min_visual_score,
        )
        evidence = build_evidence(records, ranked, top_pages=top_pages)
        st.session_state["ranked_pages"] = ranked
        st.session_state["evidence"] = evidence
        st.session_state["search_done"] = True

    if st.session_state["search_done"]:
        st.subheader("Pages retenues après fusion RRF")
        st.dataframe(st.session_state["ranked_pages"], use_container_width=True)

        st.subheader("Preuves sélectionnées")
        for ev in st.session_state["evidence"]:
            with st.expander(f"{ev['id']} — page {ev['page']} ({ev['type']})", expanded=(ev["type"] != "image")):
                if ev.get("text"):
                    st.write(ev["text"])
                if ev.get("image_path") and Path(ev["image_path"]).exists():
                    st.image(ev["image_path"], caption=f"{ev['id']} · page {ev['page']}")

        # Génération JSON & contrôle citations (Carte 2)
        st.divider()
        generate_clicked = st.button(f"Générer la réponse ({model_name})")
        if generate_clicked and is_history_question(question) and not st.session_state.get("history"):
            st.warning("Cette question porte sur l'historique de l'équipement, qui n'est pas dans le manuel. Exécute d'abord le workflow LangGraph (serveur MCP), puis relance.")
        elif generate_clicked:
            try:
                raw = call_ollama_json(
                    model_name=model_name,
                    question=question,
                    evidence=st.session_state["evidence"],
                    num_ctx=num_ctx,
                    max_images=max_images,
                )
                try:
                    parsed = json.loads(raw)
                    st.markdown("### Réponse")
                    st.write(parsed.get("answer", ""))
                    st.caption(f"Statut : {parsed.get('status', 'inconnu')}")
                    citations = validate_citations(parsed, st.session_state["evidence"])
                    if citations:
                        st.markdown("**Références annoncées**")
                        for citation, ok in citations:
                            if ok:
                                st.success(f"{citation.get('id')} · page {citation.get('page')} — référence présente dans les preuves")
                            else:
                                st.error(f"Référence non vérifiable : {citation}")
                    else:
                        st.warning("Aucune référence structurée fournie par le modèle.")
                    for u in parsed.get("uncertainties", []):
                        st.warning(u)
                    contract_issues = validate_response_contract(parsed, st.session_state["evidence"])
                    for issue in contract_issues:
                        st.warning(f"Contrôle qualité : {issue}")
                    st.caption("Validation structurelle uniquement : la pertinence sémantique des citations doit être contrôlée humainement.")
                except json.JSONDecodeError:
                    st.warning("Le modèle n'a pas renvoyé un JSON valide. Réponse brute :")
                    st.code(raw)
                st.download_button("Télécharger la réponse brute JSON / texte", raw, "maintidoc_reponse.txt")
            except Exception as ex:
                st.error(f"Erreur Ollama : {type(ex).__name__}: {ex}")

    # Orchestration LangGraph + MCP (Cartes 3 & 4)
    st.divider()
    st.subheader("Workflow Agentique & Serveur MCP")
    run_workflow = st.button("Exécuter le workflow LangGraph")
    if run_workflow:
        reset_mcp_budget()
        try:
            app_graph = build_agent_graph(call_mcp_tool)
            result_state = app_graph.invoke({
                "question": question,
                "evidence": st.session_state.get("evidence") or [],
                "history": st.session_state.get("history") or {},
                "open_tickets": st.session_state.get("open_tickets") or {},
                "draft": None,
                "mcp_calls": 0,
                "steps_executed": [],
            })
            st.session_state["history"] = result_state.get("history") or {}
            st.session_state["open_tickets"] = result_state.get("open_tickets") or {}
            st.session_state["steps_executed"] = result_state.get("steps_executed") or []
            st.session_state["clarification_reason"] = result_state.get("clarification_reason") or ""
            st.session_state["draft"] = result_state.get("draft")
            st.session_state["ticket_result"] = None
        except Exception as ex:
            st.error(f"Erreur workflow LangGraph / MCP : {type(ex).__name__}: {ex}")
    if st.session_state.get("steps_executed"):
            st.caption("Nœuds LangGraph exécutés : " + " → ".join(st.session_state["steps_executed"]))
            with st.expander("Voir le schéma du graphe LangGraph"):
                st.graphviz_chart("""
                digraph MaintiDoc {
                    rankdir=LR;
                    node [shape=box, style=rounded];
                    route_request -> consult_mcp [label="besoin MCP"];
                    route_request -> prepare_ticket_draft [label="ticket sans MCP"];
                    route_request -> END [label="question simple"];
                    consult_mcp -> prepare_ticket_draft [label="brouillon demandé"];
                    consult_mcp -> END [label="fin"];
                    prepare_ticket_draft -> END;
                }
                """)
    if st.session_state.get("clarification_reason"):
        st.info(st.session_state["clarification_reason"])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Historique équipement (MCP)**")
        st.json(st.session_state.get("history") or {})
    with col2:
        st.markdown("**Tickets ouverts (MCP)**")
        st.json(st.session_state.get("open_tickets") or {})

    # Brouillon, jeton, validation humaine & création idempotente (Carte 4)
    draft = st.session_state.get("draft")
    if isinstance(draft, dict):
        st.markdown("### Brouillon de ticket — Validation humaine obligatoire")
        eq_id = st.text_input("Equipment ID", value=draft.get("equipment_id", "MON-ICU-014"))
        title = st.text_input("Titre du ticket", value=draft.get("title", ""))
        description = st.text_area("Description du ticket", value=draft.get("description", ""), height=130)

        token = make_approval_token(eq_id, title, description)
        st.caption(f"Jeton d'approbation calculé sur le contenu exact : `{token}`")

        human_ok = st.checkbox("Je confirme avoir vérifié le contenu exact de ce ticket et j'autorise sa création.")
        if st.button("Créer le ticket via MCP", disabled=not human_ok, type="primary"):
            reset_mcp_budget()
            try:
                res = call_mcp_tool(
                    "create_ticket",
                    {
                        "equipment_id": eq_id,
                        "title": title,
                        "description": description,
                        "approval_token": token,
                    },
                )
                st.session_state["ticket_result"] = res
            except Exception as ex:
                st.error(f"Erreur création ticket MCP : {type(ex).__name__}: {ex}")

    ticket_res = st.session_state.get("ticket_result")
    if ticket_res is not None:
        if "error" in ticket_res:
            st.error(ticket_res["error"])
        else:
            st.success("Réponse du serveur MCP lors de la création :")
            st.json(ticket_res)

    st.divider()
    st.caption("Prototype didactique : validation humaine requise avant création de ticket via MCP. Aucune action directe sur des équipements.")


if __name__ == "__main__":
    main()
