"""Bot Telegram de BiomedDoc (long polling). Lancement : python bot.py"""
import asyncio
import json
import logging
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup, Update
from telegram.error import TelegramError
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters

import biomed_core as core
from audit import log_event
from bot_rules import Drafts, load_users

APP_DIR = Path(__file__).resolve().parent
USERS_PATH = APP_DIR / "telegram_users.json"
EQUIPMENT = "MON-ICU-014"
PRINTED_OFFSET = 14  # page imprimée = page de l'extrait + 14
DISCLAIMER = "Aide documentaire uniquement, sans avis clinique. Vérifie dans le manuel."
HELP = ("Envoie une question sur le manuel, ou utilise :\n"
        "/historique - interventions passées\n"
        "/tickets - tickets ouverts\n"
        "/ticket <problème> - préparer un ticket")

ENGINE: dict = {}
DRAFTS = Drafts()
GENERATION_LOCK = asyncio.Lock()  # une seule génération à la fois (8 Go de RAM)
BTN_HISTORY, BTN_TICKETS, BTN_NEW = "Historique", "Tickets ouverts", "Nouveau ticket"
MENU = ReplyKeyboardMarkup([[BTN_HISTORY, BTN_TICKETS], [BTN_NEW]], resize_keyboard=True, is_persistent=True)
COMMANDS = [("start", "Afficher l'aide et les boutons"), ("historique", "Interventions passées"),
            ("tickets", "Tickets ouverts"), ("ticket", "Préparer un ticket : /ticket <problème>")]


def load_engine() -> None:
    pdf = core.DEFAULT_PDF_PATH
    records, doc_hash = core.parse_pdf_bytes(pdf.read_bytes(), pdf.name)
    embed_model, clip_model = core.load_models()
    text_index, img_records, img_embs = core.build_or_load_indexes(records, doc_hash, embed_model, clip_model)
    ENGINE.update(records=records, clip=clip_model, index=text_index, imgs=img_records, embs=img_embs)


def search(question: str) -> list[dict]:
    text_hits = core.retrieve_text_hits(ENGINE["index"], question, top_k=6)
    visual_hits = core.retrieve_visual_hits(ENGINE["clip"], ENGINE["imgs"], ENGINE["embs"], question, top_k=4)
    ranked = core.fuse_rrf(text_hits, visual_hits)
    evidence, _ = core.filter_injection(core.build_evidence(ENGINE["records"], ranked, top_pages=2))
    return evidence


def answer(question: str) -> str:
    logging.info("1/3 recherche dans le manuel...")
    evidence = search(question)
    logging.info("2/3 recherche finie, pages %s ; appel à Ollama...", sorted({e["page"] for e in evidence}))
    try:
        raw = core.generate_answer(core.DEFAULT_MODEL, question, evidence)
    except requests.HTTPError as exc:
        logging.error("Ollama %s : %s", exc.response.status_code, exc.response.text[:300])
        raise
    logging.info("3/3 réponse reçue")
    pages = sorted({e["page"] for e in evidence})
    try:
        parsed = json.loads(raw)
        cited = sorted({c["page"] for c, ok in core.validate_citations(parsed, evidence) if ok})
        lines = [str(parsed.get("answer") or "Pas de réponse.")]
        lines += [f"Incertitude : {u}" for u in parsed.get("uncertainties") or []]
        lines += [f"Contrôle : {w}" for w in core.validate_response_contract(parsed, evidence)]
    except (json.JSONDecodeError, AttributeError, TypeError):
        cited, lines = [], ["Le modèle n'a pas renvoyé une réponse exploitable."]
    label = "Sources citées" if cited else "Pages consultées (aucune citation vérifiée)"
    refs = ", ".join(f"p. {p} (imprimée {p + PRINTED_OFFSET})" for p in cited or pages)
    return "\n\n".join(lines + [f"{label} : {refs or 'aucune'}", DISCLAIMER])


def current_user(update: Update) -> dict | None:
    user = load_users(USERS_PATH).get(update.effective_user.id)
    if user is None:
        log_event("-", "telegram_access", "denied", "unknown_user")
    return user


def make_tool_caller(role: str):
    """Appels MCP d'une demande, avec le plafond de 3."""
    used = 0

    def call(tool: str, arguments: dict) -> dict:
        nonlocal used
        core.check_mcp_budget(used, role, tool)
        used += 1
        return asyncio.run(core.call_mcp(tool, arguments, role))

    return call


def guarded(handler):
    """Refuse les inconnus et transforme les erreurs en message court."""
    async def wrapper(update: Update, context):
        user = current_user(update)
        if user is None:
            await update.effective_message.reply_text("Accès refusé.")
            return
        try:
            await handler(update, context, user)
        except Exception as exc:  # noqa: BLE001
            logging.error("Erreur %s", type(exc).__name__)
            log_event(user["role"], "bot_request", "error", type(exc).__name__)
            await update.effective_message.reply_text(f"Erreur : {type(exc).__name__}. Réessaie.")
    return wrapper


@guarded
async def start(update: Update, context, user):
    await update.message.reply_text(f"BiomedDoc, rôle : {user['role']}.\n\n{HELP}\n\n{DISCLAIMER}", reply_markup=MENU)


@guarded
async def question(update: Update, context, user):
    text = update.message.text.strip()
    waiting = context.user_data.pop("new_ticket", False)
    if text == BTN_HISTORY:
        await show_tickets(update, user, "get_equipment_history", "history")
        return
    if text == BTN_TICKETS:
        await show_tickets(update, user, "get_open_tickets", "open_tickets")
        return
    if text == BTN_NEW:
        context.user_data["new_ticket"] = True
        await update.message.reply_text("Décris le problème en une phrase.")
        return
    if waiting:
        await prepare_ticket(update, context, user, text[:500])
        return
    if core.is_history_question(text):
        await update.message.reply_text("L'historique n'est pas dans le manuel : utilise /historique ou /tickets.")
        return
    if GENERATION_LOCK.locked():
        await update.message.reply_text("Une réponse est déjà en cours, réessaie dans quelques minutes.")
        return
    async with GENERATION_LOCK:
        await update.message.reply_text("Recherche en cours, cela peut prendre quelques minutes...")
        reply = await asyncio.to_thread(answer, text)
    log_event(user["role"], "bot_question", "ok", user["alias"])
    await update.message.reply_text(reply[:4000])


async def show_tickets(update: Update, user, tool: str, key: str):
    result = await core.call_mcp(tool, {"equipment_id": EQUIPMENT}, user["role"])
    if "error" in result:
        await update.message.reply_text(result["error"])
        return
    lines = []
    for t in result.get(key, []):
        detail = t.get("note") or t.get("title", "")
        lines.append(f"{t['ticket']} ({t.get('status', '?')}) {t.get('date', '')}\n{detail}")
    await update.message.reply_text(("\n\n".join(lines) or "Aucun élément.")[:4000])


@guarded
async def history(update: Update, context, user):
    await show_tickets(update, user, "get_equipment_history", "history")


@guarded
async def open_tickets(update: Update, context, user):
    await show_tickets(update, user, "get_open_tickets", "open_tickets")


@guarded
async def ticket(update: Update, context, user):
    problem = " ".join(context.args).strip()[:500]
    if not problem:
        await update.message.reply_text("Exemple : /ticket la batterie ne charge plus")
        return
    await prepare_ticket(update, context, user, problem)


async def prepare_ticket(update: Update, context, user, problem: str):
    q = f"Ticket : {problem}"

    def run_graph():
        graph = core.build_agent_graph(make_tool_caller(user["role"]))
        return graph.invoke({"question": q, "evidence": search(problem), "history": {},
                             "open_tickets": {}, "mcp_calls": 0, "steps_executed": []})

    state = await asyncio.to_thread(run_graph)
    draft = state["draft"]
    draft_id = DRAFTS.add(update.effective_user.id, draft)
    preview = (f"Brouillon de {user['alias']} pour {draft['equipment_id']}\n\n"
               f"{draft['title']}\n\n{draft['description']}")
    if state.get("clarification_reason"):
        preview += f"\n\nAttention : {state['clarification_reason']}"
    buttons = InlineKeyboardMarkup([[
        InlineKeyboardButton("Approuver", callback_data=f"ok:{draft_id}"),
        InlineKeyboardButton("Refuser", callback_data=f"no:{draft_id}"),
    ]])

    if user["role"] == "responsable":
        await update.message.reply_text(preview, reply_markup=buttons)
        return
    sent = 0
    for uid, other in load_users(USERS_PATH).items():
        if other["role"] == "responsable":
            try:
                await context.bot.send_message(uid, preview, reply_markup=buttons)
                sent += 1
            except TelegramError:
                pass  # ce responsable n'a jamais ouvert le bot
    log_event(user["role"], "ticket_draft", "ok" if sent else "error", user["alias"])
    await update.message.reply_text(
        preview + ("\n\nEnvoyé au responsable pour validation." if sent
                   else "\n\nAucun responsable joignable : il doit d'abord ouvrir le bot."))


async def decide(update: Update, context):
    query = update.callback_query
    user = current_user(update)
    action, draft_id = query.data.split(":", 1)
    draft, problem = DRAFTS.take(draft_id, user)
    if draft is None:
        log_event(user["role"] if user else "-", "ticket_approval", "denied", "refused_click")
        await query.answer(problem, show_alert=True)
        return
    await query.answer()
    await query.edit_message_reply_markup(None)
    if action == "ok":
        fields = {k: draft[k] for k in ("equipment_id", "title", "description")}
        token = core.make_approval_token(**fields)
        try:
            result = await core.call_mcp("create_ticket", {**fields, "approval_token": token}, user["role"])
        except Exception as exc:  # noqa: BLE001
            result = {"error": f"Création non confirmée ({type(exc).__name__}). Vérifie avec /tickets."}
        message = result.get("error") or f"Ticket {result.get('ticket')} créé ({draft['title']})."
    else:
        log_event(user["role"], "ticket_approval", "denied", user["alias"])
        message = f"Brouillon refusé ({draft['title']})."
    await query.message.reply_text(message)
    if draft["author_id"] != update.effective_user.id:
        await context.bot.send_message(draft["author_id"], message)


async def set_menu(app: Application) -> None:
    await app.bot.set_my_commands(COMMANDS)


def main() -> None:
    os.chdir(APP_DIR)  # le journal d'audit utilise un chemin relatif
    load_dotenv(APP_DIR / ".env", encoding="utf-8-sig")
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN manquant dans .env")
    if not load_users(USERS_PATH):
        raise SystemExit("telegram_users.json absent, vide ou invalide")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # ses logs contiennent le token

    print("Chargement de l'index et des modèles...")
    load_engine()

    app = Application.builder().token(token).concurrent_updates(True).connect_timeout(30).read_timeout(30).get_updates_connect_timeout(30).post_init(set_menu).build()
    private = filters.ChatType.PRIVATE
    for name, handler in (("start", start), ("historique", history),
                          ("tickets", open_tickets), ("ticket", ticket)):
        app.add_handler(CommandHandler(name, handler, filters=private))
    app.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, question))
    app.add_handler(CallbackQueryHandler(decide, pattern=r"^(ok|no):"))
    print("Bot prêt. Ctrl+C pour arrêter.")
    app.run_polling(allowed_updates=["message", "callback_query"], drop_pending_updates=True, bootstrap_retries=5)


if __name__ == "__main__":
    main()
