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

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("maintenance-biomed")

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

CREATED_TICKETS: dict[str, dict] = {}  # approval_token -> ticket créé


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
    if err := _check_equipment(equipment_id):
        return {"error": err}
    return {"equipment_id": equipment_id, "history": HISTORY}


@mcp.tool()
def get_open_tickets(equipment_id: str) -> dict:
    """Tickets encore ouverts pour un équipement (lecture seule)."""
    if err := _check_equipment(equipment_id):
        return {"error": err}
    opened = [t for t in HISTORY if t["status"] == "open"]
    opened += list(CREATED_TICKETS.values())
    return {"equipment_id": equipment_id, "open_tickets": opened}


@mcp.tool()
def create_ticket(equipment_id: str, title: str, description: str,
                  approval_token: str) -> dict:
    """Crée un ticket, seulement si le jeton correspond au contenu approuvé."""
    if err := _check_equipment(equipment_id):
        return {"error": err}
    if not title.strip() or not description.strip():
        return {"error": "Titre et description obligatoires."}
    expected = make_approval_token(equipment_id, title, description)
    if approval_token != expected:
        return {"error": "Approbation invalide ou contenu modifié : "
                         "nouvelle validation humaine requise."}
    if approval_token in CREATED_TICKETS:  # idempotence : pas de doublon
        return {"result": "already_created", **CREATED_TICKETS[approval_token]}
    ticket = {"ticket": f"INC-{NEXT_TICKET_NUMBER + len(CREATED_TICKETS)}",
              "equipment_id": equipment_id, "title": title,
              "description": description, "status": "open"}
    CREATED_TICKETS[approval_token] = ticket
    return {"result": "created", **ticket}


if __name__ == "__main__":
    mcp.run()  # transport stdio par défaut