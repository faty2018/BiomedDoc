"""Serveur MCP de maintenance biomédicale (démonstration) pour BiomedDoc.

Données entièrement fictives, inspirées des procédures du manuel de service
Philips IntelliVue MP40/50 (tests, batterie, écran tactile, dépannage).
Trois outils, comme dans le cahier des charges :
  - get_equipment_history(equipment_id)
  - get_open_tickets(equipment_id)
  - create_ticket(equipment_id, title, description, approval_token)

La création d'un ticket exige un jeton d'approbation lié au contenu exact
du ticket (voir make_approval_token). Toute modification du contenu change
le jeton, donc impose une nouvelle validation humaine. Le même jeton ne
crée jamais deux tickets (idempotence).

Ce serveur ne concerne que la maintenance technique de l'appareil :
aucune donnée patient n'est manipulée.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

# audit.py est à la racine du projet, un niveau au-dessus de mcp_server/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audit import log_event
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("maintenance-biomed")
# Rôle fixé au lancement du serveur (variable d'environnement).
# Rôle inconnu = aucun droit.
ROLE = os.environ.get("BIOMED_ROLE", "technicien").strip().lower()

PERMISSIONS = {
    "technicien": {"get_equipment_history", "get_open_tickets"},
    "responsable": {"get_equipment_history", "get_open_tickets", "create_ticket"},
}


def _authorize(action: str) -> str | None:
    """Retourne un message d'erreur si le rôle n'a pas le droit, sinon None."""
    if action in PERMISSIONS.get(ROLE, set()):
        return None
    log_event(ROLE, action, "denied", "role_not_allowed")
    return f"Accès refusé : le rôle {ROLE!r} ne peut pas utiliser {action}."

EQUIPMENT_ID = "MON-ICU-014"  # moniteur n°14, service de réanimation (fictif)

# Les tickets créés par l'outil create_ticket continuent cette numérotation.
NEXT_TICKET_NUMBER = 231

# Historique fictif. Le champ "status" est ajouté pour la démonstration.
HISTORY = [
    {"ticket": "INC-204", "date": "2026-09-14", "asset": "Batterie",
     "note": "Message de conditionnement de la batterie ; conditionnement effectué",
     "status": "closed"},
    {"ticket": "INC-217", "date": "2026-10-02", "asset": "Écran tactile",
     "note": "Réponse tactile imprécise ; calibration de l'écran tactile refaite",
     "status": "closed"},
    {"ticket": "INC-225", "date": "2026-10-20", "asset": "Module NBP",
     "note": "Test de fuite NBP en limite de tolérance ; suivi à prévoir",
     "status": "open"},
    {"ticket": "INC-230", "date": "2026-11-12", "asset": "Alarmes sonores",
     "note": "Tonalité d'alarme intermittente, non reproductible ; surveillance",
     "status": "open"},
]

# Les tickets créés sont sauvegardés sur disque, car le serveur est relancé
# à chaque appel par le client (approval_token -> ticket créé).
STORE_PATH = Path(__file__).resolve().parent / "tickets_store.json"


def _load_tickets() -> dict[str, dict]:
    if not STORE_PATH.exists():
        return {}
    try:
        return json.loads(STORE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_tickets(tickets: dict[str, dict]) -> None:
    tmp = STORE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STORE_PATH)  # écriture atomique : jamais de fichier à moitié écrit


def make_approval_token(equipment_id: str, title: str, description: str) -> str:
    """Jeton lié au contenu exact approuvé. À appeler APRÈS accord humain.

    Les valeurs sont nettoyées avec strip(), comme dans l'application, pour
    que les deux côtés calculent exactement le même jeton.
    """
    raw = f"{equipment_id.strip()}|{title.strip()}|{description.strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _check_equipment(equipment_id: str) -> str | None:
    if equipment_id != EQUIPMENT_ID:
        return f"Equipement inconnu : {equipment_id!r}. Attendu : {EQUIPMENT_ID}."
    return None


@mcp.tool()
def get_equipment_history(equipment_id: str) -> dict:
    """Historique des interventions d'un équipement (lecture seule)."""
    if denied := _authorize("get_equipment_history"):
        return {"error": denied}
    if err := _check_equipment(equipment_id):
        log_event(ROLE, "get_equipment_history", "error", "unknown_equipment")
        return {"error": err}
    log_event(ROLE, "get_equipment_history", "ok")
    return {"equipment_id": equipment_id, "history": HISTORY}


@mcp.tool()
def get_open_tickets(equipment_id: str) -> dict:
    """Tickets encore ouverts pour un équipement (lecture seule)."""
    if denied := _authorize("get_open_tickets"):
        return {"error": denied}
    if err := _check_equipment(equipment_id):
        log_event(ROLE, "get_open_tickets", "error", "unknown_equipment")
        return {"error": err}
    opened = [t for t in HISTORY if t["status"] == "open"]
    opened += list(_load_tickets().values())
    log_event(ROLE, "get_open_tickets", "ok")
    return {"equipment_id": equipment_id, "open_tickets": opened}


@mcp.tool()
def create_ticket(equipment_id: str, title: str, description: str,
                  approval_token: str) -> dict:
    """Crée un ticket, seulement si le jeton correspond au contenu approuvé."""
    if denied := _authorize("create_ticket"):
        return {"error": denied}
    if err := _check_equipment(equipment_id):
        log_event(ROLE, "create_ticket", "error", "unknown_equipment")
        return {"error": err}
    if not title.strip() or not description.strip():
        log_event(ROLE, "create_ticket", "error", "empty_fields")
        return {"error": "Titre et description obligatoires."}
    expected = make_approval_token(equipment_id, title, description)
    if approval_token != expected:
        log_event(ROLE, "create_ticket", "denied", "bad_token")
        return {"error": "Approbation invalide ou contenu modifié : "
                         "nouvelle validation humaine requise."}
    tickets = _load_tickets()
    if approval_token in tickets:  # idempotence : pas de doublon
        log_event(ROLE, "create_ticket", "ok", "already_created")
        return {"result": "already_created", **tickets[approval_token]}
    ticket = {"ticket": f"INC-{NEXT_TICKET_NUMBER + len(tickets)}",
              "equipment_id": equipment_id, "title": title,
              "description": description, "status": "open"}
    tickets[approval_token] = ticket
    _save_tickets(tickets)
    log_event(ROLE, "create_ticket", "ok", ticket["ticket"])
    return {"result": "created", **ticket}


if __name__ == "__main__":
    mcp.run()  # transport stdio par défaut