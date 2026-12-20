import json
import os
from datetime import datetime, timezone

LOG_PATH = "logs/audit.jsonl"

def log_event(role, action, status, detail=""):
    """Écrit une ligne JSON par événement. Jamais de contenu brut."""
    os.makedirs("logs", exist_ok=True)
    event = {
        "time": datetime.now(timezone.utc).isoformat(),
        "role": role,
        "action": action,   # ex: get_equipment_history, create_ticket
        "status": status,   # ex: ok, denied, error
        "detail": detail,   # court : un code, pas le texte de la question
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")