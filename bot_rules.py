"""Règles du bot Telegram (utilisateurs, rôles, brouillons), sans dépendance à Telegram."""
import json
import secrets
import time
from pathlib import Path

ROLES = ("technicien", "responsable")
DRAFT_TTL_S = 600  # un brouillon expire après 10 minutes


def load_users(path: Path) -> dict[int, dict]:
    """Relu à chaque message. Fichier absent ou invalide : personne n'a accès."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return {
            int(uid): {"role": u["role"], "alias": str(u["alias"])}
            for uid, u in data.items() if u.get("role") in ROLES
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


class Drafts:
    """Brouillons en mémoire : perdus si le bot redémarre."""

    def __init__(self, clock=time.monotonic):
        self._items: dict[str, dict] = {}
        self._clock = clock

    def add(self, author_id: int, draft: dict) -> str:
        draft_id = secrets.token_hex(8)
        self._items[draft_id] = {**draft, "author_id": author_id, "created": self._clock()}
        return draft_id

    def take(self, draft_id: str, user: dict | None) -> tuple[dict | None, str]:
        """Retire le brouillon (usage unique) si l'utilisateur est un responsable."""
        if not user or user["role"] != "responsable":
            return None, "Seul un responsable peut approuver ou refuser."
        draft = self._items.pop(draft_id, None)
        if draft is None:
            return None, "Brouillon introuvable ou déjà traité."
        if self._clock() - draft["created"] > DRAFT_TTL_S:
            return None, "Brouillon expiré (plus de 10 minutes). Il faut le préparer à nouveau."
        return draft, ""
