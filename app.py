import asyncio
import json
from pathlib import Path

import numpy as np
import streamlit as st

from biomed_core import (
    DEFAULT_MODEL, DEFAULT_PDF_PATH, ROLES, build_evidence, build_or_load_indexes,
    call_mcp, check_mcp_budget, compute_bytes_sha256, fuse_rrf, generate_answer,
    is_history_question, load_models, make_approval_token, parse_pdf_bytes,
    retrieve_text_hits, retrieve_visual_hits, validate_citations,
    validate_response_contract, build_agent_graph,
)


# ─────────────────────────────────────────────────────────────
#  STYLE
# ─────────────────────────────────────────────────────────────

def inject_css() -> None:
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
            --bg:        #0b0f17;
            --surface:   #121826;
            --surface-2: #161e2e;
            --border:    #1f2937;
            --border-2:  #263244;
            --text:      #e6edf7;
            --muted:     #94a3b8;
            --faint:     #64748b;
            --accent:    #38bdf8;
            --accent-2:  #0ea5e9;
            --ok:        #22c55e;
            --ok-bg:     #052e16;
            --warn:      #f59e0b;
            --warn-bg:   #2a1905;
            --err:       #ef4444;
            --err-bg:    #2a0a0d;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 4rem;
            max-width: 1360px;
        }
        code, pre, .mono { font-family: 'JetBrains Mono', monospace; }

        /* ── Header ─────────────────────────────────────── */
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1.5rem;
            padding-bottom: 1.5rem;
            margin-bottom: 1.75rem;
            border-bottom: 1px solid var(--border);
        }
        .header-left { display: flex; align-items: center; gap: 0.9rem; }
        .logo {
            width: 40px; height: 40px;
            border-radius: 10px;
            background: linear-gradient(135deg, var(--accent), #6366f1);
            display: flex; align-items: center; justify-content: center;
            font-weight: 700; font-size: 1.1rem; color: #0b0f17;
        }
        .header h1 {
            margin: 0;
            font-size: 1.4rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--text);
        }
        .header p {
            margin: 0.15rem 0 0 0;
            font-size: 0.82rem;
            color: var(--muted);
        }
        .pills { display: flex; gap: 0.5rem; flex-wrap: wrap; }
        .pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            padding: 0.32rem 0.7rem;
            border-radius: 999px;
            background: var(--surface);
            border: 1px solid var(--border-2);
            color: var(--muted);
        }
        .pill-accent { border-color: #1e3a5f; background: #0b1220; color: var(--accent); }
        .pill-ok     { border-color: #14532d; background: var(--ok-bg); color: #86efac; }
        .pill-warn   { border-color: #713f12; background: var(--warn-bg); color: #fde047; }

        /* ── Cards ──────────────────────────────────────── */
        .card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
        }
        .card-head {
            display: flex; justify-content: space-between; align-items: center;
            margin-bottom: 0.6rem;
            font-size: 0.72rem;
            color: var(--faint);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 600;
        }
        .card-body {
            color: var(--text);
            line-height: 1.65;
            font-size: 0.94rem;
        }

        /* ── Citations ──────────────────────────────────── */
        .cite {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            padding: 0.4rem 0.7rem;
            border-radius: 8px;
            margin-bottom: 0.3rem;
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
        }
        .cite-ok  { background: var(--ok-bg);  border: 1px solid #166534; color: #bbf7d0; }
        .cite-err { background: var(--err-bg); border: 1px solid #7f1d1d; color: #fecaca; }

        /* ── Token strip ────────────────────────────────── */
        .token {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            color: #93c5fd;
            background: #0b1220;
            border: 1px solid #1e3a5f;
            border-radius: 8px;
            padding: 0.55rem 0.8rem;
            margin: 0.5rem 0 0.85rem 0;
            word-break: break-all;
        }

        /* ── Sidebar doc meta ───────────────────────────── */
        .doc-meta {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.8rem 0.9rem;
            font-size: 0.78rem;
            color: var(--muted);
            line-height: 1.55;
        }
        .doc-meta .k { color: var(--faint); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; }
        .doc-meta .v { color: var(--text); }

        /* ── Streamlit tweaks ───────────────────────────── */
        .stButton > button[kind="primary"] {
            background: var(--accent);
            border: none;
            color: #0b0f17;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background: var(--accent-2);
        }
        div[data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.72rem !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--faint) !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.4rem !important;
            color: var(--text) !important;
        }
    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  HELPERS (inchangés)
# ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Chargement des modèles d'embeddings (BGE-M3 & CLIP)...")
def load_retrieval_models():
    return load_models()


def call_ollama_json(model_name: str, question: str, evidence: list[dict], num_ctx: int = 2048, max_images: int = 0) -> str:
    def warn(blocked):
        st.warning("Passage ignoré (consigne cachée détectée) : " + ", ".join(blocked))
    return generate_answer(model_name, question, evidence, num_ctx, max_images, on_blocked=warn)


def reset_mcp_budget() -> None:
    st.session_state["mcp_budget_used"] = 0


def call_mcp_tool(tool_name: str, arguments: dict, role: str | None = None) -> dict:
    role = role or st.session_state.get("role", "technicien")
    used = st.session_state.get("mcp_budget_used", 0)
    check_mcp_budget(used, role, tool_name)
    st.session_state["mcp_budget_used"] = used + 1
    return asyncio.run(call_mcp(tool_name, arguments, role))


def init_session_state() -> None:
    defaults = {
        "records": [], "doc_hash": "", "text_index": None,
        "img_records": [], "img_embs": np.zeros((0, 512), dtype=np.float32),
        "search_done": False,
        "question": "La batterie a-t-elle un antécédent ? Prépare un ticket si nécessaire.",
        "ranked_pages": [], "evidence": [], "history": {}, "open_tickets": {},
        "draft": None, "ticket_result": None,
        "steps_executed": [], "clarification_reason": "",
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(page_title="BiomedDoc", layout="wide", initial_sidebar_state="expanded")
    init_session_state()
    inject_css()

    # ── Sidebar ──────────────────────────────────────────
    with st.sidebar:
        st.markdown("### Session")
        role = st.selectbox("Rôle", ROLES, key="role")
        st.caption("Lecture seule" if role == "technicien"
                   else "Lecture + création de ticket après validation")

        with st.expander("⚙️ Paramètres RAG & VLM", expanded=False):
            uploaded_pdf = st.file_uploader("Manuel PDF", type=["pdf"])
            model_name = st.text_input("Modèle Ollama", value=DEFAULT_MODEL)
            top_pages = st.slider("Pages RRF", 1, 4, 2)
            num_ctx = st.select_slider("Contexte (num_ctx)", [1024, 2048, 4096], value=2048)
            max_images = st.slider("Images VLM", 0, 2, 0)
            text_weight = st.slider("Poids texte", 0.2, 2.0, 1.0, 0.1)
            visual_weight = st.slider("Poids visuel", 0.0, 2.0, 0.75, 0.05)
            min_visual_score = st.slider("Seuil CLIP", 0.0, 0.5, 0.20, 0.02)

    # ── Source PDF ───────────────────────────────────────
    pdf_bytes, doc_label = None, ""
    if uploaded_pdf is not None:
        pdf_bytes, doc_label = uploaded_pdf.getvalue(), uploaded_pdf.name
    elif DEFAULT_PDF_PATH.exists():
        pdf_bytes, doc_label = DEFAULT_PDF_PATH.read_bytes(), DEFAULT_PDF_PATH.name

    # ── Header ───────────────────────────────────────────
    role_cls = "pill-ok" if role == "responsable" else "pill-warn"
    st.markdown(f"""
    <div class="header">
        <div class="header-left">
            <div class="logo">B</div>
            <div>
                <h1>BiomedDoc</h1>
                <p>Maintenance biomédicale · Recherche hybride (BGE-M3 + CLIP) · LangGraph &amp; MCP</p>
            </div>
        </div>
        <div class="pills">
            <span class="pill pill-accent">{model_name}</span>
            <span class="pill {role_cls}">{role}</span>
            <span class="pill">aide documentaire</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if pdf_bytes is None:
        st.warning("Aucun PDF trouvé. Importe un fichier dans **Paramètres RAG & VLM**.")
        return

    # ── Indexation ───────────────────────────────────────
    current_hash = compute_bytes_sha256(pdf_bytes)
    if st.session_state["doc_hash"] != current_hash:
        with st.spinner("Indexation du PDF..."):
            records, _ = parse_pdf_bytes(pdf_bytes, doc_label)
            embed_model, clip_model = load_retrieval_models()
            text_index, img_records, img_embs = build_or_load_indexes(
                records, current_hash, embed_model, clip_model
            )
            st.session_state.update({
                "records": records, "doc_hash": current_hash,
                "text_index": text_index, "img_records": img_records,
                "img_embs": img_embs, "search_done": False,
            })

    records = st.session_state["records"]
    text_index = st.session_state["text_index"]
    img_records = st.session_state["img_records"]
    img_embs = st.session_state["img_embs"]

    n_txt = sum(1 for r in records if r["modality"] == "text")
    n_tab = sum(1 for r in records if r["modality"] == "table")
    n_img = sum(1 for r in records if r["modality"] == "image")

    # ── Sidebar doc meta ─────────────────────────────────
    with st.sidebar:
        st.markdown(f"""
        <div class="doc-meta">
            <div class="k">Fichier</div>
            <div class="v">{doc_label}</div>
            <div class="k" style="margin-top:0.5rem;">SHA-256</div>
            <div class="v mono">{current_hash[:16]}…</div>
            <div class="k" style="margin-top:0.5rem;">Cache</div>
            <div class="v mono">maintidoc_cache/{current_hash[:12]}…</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Métriques ────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Indexés", len(records))
    m2.metric("Textes", n_txt)
    m3.metric("Tableaux", n_tab)
    m4.metric("Images", n_img)

    # ── Onglets ──────────────────────────────────────────
    tab_q, tab_t = st.tabs(["🔍 Requête & Preuves", "🎫 Agent & Tickets MCP"])
    with tab_q:
        question = question_section(
            records, text_index, img_records, img_embs, model_name,
            top_pages, num_ctx, max_images, text_weight, visual_weight, min_visual_score,
        )
    with tab_t:
        ticket_section(question)


# ─────────────────────────────────────────────────────────────
#  QUESTION SECTION
# ─────────────────────────────────────────────────────────────

def question_section(
    records, text_index, img_records, img_embs, model_name,
    top_pages, num_ctx, max_images, text_weight, visual_weight, min_visual_score,
):
    c_q, c_b = st.columns([5, 1.3], vertical_alignment="bottom")
    with c_q:
        question = st.text_input(
            "Question technique ou demande de maintenance",
            value=st.session_state["question"],
            label_visibility="collapsed",
            placeholder="Pose ta question sur le manuel…",
        )
        st.session_state["question"] = question
    with c_b:
        if st.button("Rechercher", type="primary", use_container_width=True):
            _, clip_model = load_retrieval_models()
            t_hits = retrieve_text_hits(text_index, question, top_k=6)
            v_hits = retrieve_visual_hits(clip_model, img_records, img_embs, question, top_k=4)
            ranked = fuse_rrf(
                t_hits, v_hits, k=60,
                text_weight=text_weight,
                visual_weight=visual_weight,
                min_visual_score=min_visual_score,
            )
            st.session_state["ranked_pages"] = ranked
            st.session_state["evidence"] = build_evidence(records, ranked, top_pages=top_pages)
            st.session_state["search_done"] = True

    if not st.session_state["search_done"]:
        return question

    col_ev, col_ans = st.columns([1, 1.2], gap="large")

    # ── Preuves ──────────────────────────────────────────
    with col_ev:
        st.markdown("##### Preuves RRF")
        for ev in st.session_state["evidence"]:
            label = f"{ev['id']}  ·  p.{ev['page']}  ·  {ev['type']}"
            with st.expander(label, expanded=False):
                if ev.get("text"):
                    st.write(ev["text"])
                if ev.get("image_path") and Path(ev["image_path"]).exists():
                    st.image(ev["image_path"], use_container_width=True)

        with st.expander("📊 Scores RRF"):
            st.dataframe(st.session_state["ranked_pages"], hide_index=True, use_container_width=True)

    # ── Génération ───────────────────────────────────────
    with col_ans:
        st.markdown("##### Génération")
        gen = st.button(f"Générer ({model_name})", type="primary", use_container_width=True)

        if gen and is_history_question(question) and not st.session_state.get("history"):
            st.warning("Historique absent du manuel. Lance d'abord l'agent dans l'onglet MCP.")
        elif gen:
            try:
                raw = call_ollama_json(
                    model_name=model_name, question=question,
                    evidence=st.session_state["evidence"],
                    num_ctx=num_ctx, max_images=max_images,
                )
                try:
                    parsed = json.loads(raw)
                    st.markdown(f"""
                    <div class="card">
                        <div class="card-head">
                            <span>Réponse structurée</span>
                            <span class="mono">{parsed.get("status", "inconnu")}</span>
                        </div>
                        <div class="card-body">{parsed.get("answer", "")}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    citations = validate_citations(parsed, st.session_state["evidence"])
                    if citations:
                        for citation, ok in citations:
                            if ok:
                                st.markdown(
                                    f'<div class="cite cite-ok">✓ {citation.get("id")} · p.{citation.get("page")}</div>',
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.markdown(
                                    f'<div class="cite cite-err">✗ {citation}</div>',
                                    unsafe_allow_html=True,
                                )
                    else:
                        st.info("Aucune citation structurée retournée.")

                    for u in parsed.get("uncertainties", []):
                        st.warning(u)
                    for issue in validate_response_contract(parsed, st.session_state["evidence"]):
                        st.warning(f"Contrat : {issue}")
                except json.JSONDecodeError:
                    st.warning("JSON invalide — sortie brute :")
                    st.code(raw)

                st.download_button("⬇️ Télécharger la réponse", raw, "maintidoc_reponse.txt")
            except Exception as ex:
                st.error(f"Erreur Ollama : {type(ex).__name__}: {ex}")

    return question


# ─────────────────────────────────────────────────────────────
#  TICKET SECTION
# ─────────────────────────────────────────────────────────────

def ticket_section(question: str) -> None:
    c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
    with c1:
        st.markdown(f"**Requête courante :** `{question}`")
    with c2:
        run_workflow = st.button("▶ Exécuter le graphe", type="primary", use_container_width=True)

    if run_workflow:
        reset_mcp_budget()
        try:
            app_graph = build_agent_graph(call_mcp_tool)
            result_state = app_graph.invoke({
                "question": question,
                "evidence": st.session_state.get("evidence") or [],
                "history": st.session_state.get("history") or {},
                "open_tickets": st.session_state.get("open_tickets") or {},
                "draft": None, "mcp_calls": 0, "steps_executed": [],
            })
            st.session_state.update({
                "history": result_state.get("history") or {},
                "open_tickets": result_state.get("open_tickets") or {},
                "steps_executed": result_state.get("steps_executed") or [],
                "clarification_reason": result_state.get("clarification_reason") or "",
                "draft": result_state.get("draft"),
                "ticket_result": None,
            })
        except Exception as ex:
            st.error(f"Erreur LangGraph / MCP : {type(ex).__name__}: {ex}")

    if st.session_state.get("steps_executed"):
        st.caption("Trace : " + " → ".join(st.session_state["steps_executed"]))
        with st.expander("🕸 Graphe LangGraph"):
            st.graphviz_chart("""
            digraph MaintiDoc {
                rankdir=LR;
                bgcolor="transparent";
                node [shape=box, style="rounded,filled", fillcolor="#121826", fontcolor="#e6edf7", color="#263244"];
                edge [color="#64748b", fontcolor="#94a3b8"];
                route_request -> consult_mcp [label="MCP"];
                route_request -> prepare_ticket_draft [label="brouillon"];
                route_request -> END [label="fin"];
                consult_mcp -> prepare_ticket_draft [label="brouillon"];
                consult_mcp -> END;
                prepare_ticket_draft -> END;
            }
            """)

    if st.session_state.get("clarification_reason"):
        st.info(st.session_state["clarification_reason"])

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown("##### Historique équipement")
        st.dataframe((st.session_state.get("history") or {}).get("history", []),
                     hide_index=True, use_container_width=True)
    with col2:
        st.markdown("##### Tickets ouverts")
        st.dataframe((st.session_state.get("open_tickets") or {}).get("open_tickets", []),
                     hide_index=True, use_container_width=True)

    draft = st.session_state.get("draft")
    if isinstance(draft, dict):
        st.divider()
        st.markdown("##### ✅ Validation humaine — Brouillon de ticket")
        c_eq, c_ti = st.columns([1, 3])
        with c_eq:
            eq_id = st.text_input("Equipment ID", value=draft.get("equipment_id", "MON-ICU-014"))
        with c_ti:
            title = st.text_input("Titre", value=draft.get("title", ""))
        description = st.text_area("Description", value=draft.get("description", ""), height=120)

        token = make_approval_token(eq_id, title, description)
        st.markdown(f'<div class="token">SHA-256 : {token}</div>', unsafe_allow_html=True)

        human_ok = st.checkbox("Je confirme le contenu exact et j'autorise la création.")
        if st.button("Créer le ticket via MCP", disabled=not human_ok, type="primary"):
            reset_mcp_budget()
            try:
                res = call_mcp_tool("create_ticket", {
                    "equipment_id": eq_id, "title": title,
                    "description": description, "approval_token": token,
                })
                st.session_state["ticket_result"] = res
            except Exception as ex:
                st.error(f"Erreur création MCP : {type(ex).__name__}: {ex}")

    ticket_res = st.session_state.get("ticket_result")
    if ticket_res is not None:
        if "error" in ticket_res:
            st.error(ticket_res["error"])
        else:
            st.success("Ticket créé")
            st.json(ticket_res)


if __name__ == "__main__":
    main()