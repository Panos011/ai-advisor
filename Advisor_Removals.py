"""Reconcile the Advisor blocklist from a read-only, identity-free projection."""

import json
import os
import re
from pathlib import Path

from Blocklist import entry_keys, save_blocklist


# Never export an operator, a URL, free text or a Firestore document body.
FIELDS = ["toolId", "syncStatus", "action", "nameKey", "domainKey"]
ACTIONS = {"soft_delete", "permanent_delete"}


def block_entry(tool_id, data):
    keys = entry_keys(data)
    name = keys["nameKey"]
    domain = keys["domainKey"]
    if (not isinstance(tool_id, str) or not 0 < len(tool_id) <= 512
            or "/" in tool_id or not tool_id.isprintable()
            or data.get("action") not in ACTIONS
            or not re.fullmatch(r"[a-z0-9]{0,512}", name)
            or not re.fullmatch(r"[a-z0-9.-]{0,253}", domain)
            or not (name or domain)):
        raise ValueError("Invalid removal identity. Review the queue.")
    return {"toolId": tool_id, "action": data["action"], "nameKey": name, "domainKey": domain}


def current_removals(db):
    """A later restoration always takes precedence over a stale tombstone."""
    blocked = []
    released = []
    for doc in db.collection("advisorDatasetDeletions").select(FIELDS).stream():
        data = doc.to_dict()
        if data.get("toolId") not in (None, doc.id):
            raise ValueError("Conflicting removal identity.")
        if data.get("syncStatus") == "cancelled":
            released.append(doc.id)
            continue
        action = data.get("action")
        if action not in ACTIONS:
            raise ValueError("Unknown removal action.")
        tool = db.collection("tools").document(doc.id).get(
            field_paths=["status", "isDeleted"]
        )
        if tool.exists:
            state = tool.to_dict()
            if state.get("status") != "archived" and state.get("isDeleted") is not True:
                # Do not replay a stale request for a live tool.
                released.append(doc.id)
                continue
        elif action != "permanent_delete":
            raise ValueError("Missing tool for soft deletion. Review the queue.")
        blocked.append(block_entry(doc.id, data))
    return {"blocked": blocked, "released": released}


def reconcile(snapshot, path="deleted_tools.json"):
    """Retain unrelated existing entries and remove only explicit restores."""
    if not isinstance(snapshot, dict) or set(snapshot) != {"blocked", "released"}:
        raise ValueError("Missing removal snapshot.")
    if not all(isinstance(v, list) for v in snapshot.values()):
        raise ValueError("Invalid removal snapshot.")
    old = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(old, list):
        raise ValueError("Invalid existing blocklist.")
    blocked = [block_entry(d["toolId"], d) for d in snapshot["blocked"]]
    replaced = {d["toolId"] for d in blocked}
    released = set(snapshot["released"])
    if (len(replaced) != len(blocked) or released & replaced or
            not all(isinstance(key, str) and key for key in released)):
        raise ValueError("Conflicting removal state.")
    final = [d for d in old if d.get("toolId") not in released | replaced] + blocked
    final.sort(key=lambda d: str(d.get("toolId") or d.get("nameKey") or ""))
    if final == old:
        return False
    save_blocklist(final, path=path)
    return True


def main():
    from google.cloud import firestore

    snapshot = current_removals(firestore.Client(project="ai-discovery-platform"))
    payload = json.dumps(snapshot, ensure_ascii=True, separators=(",", ":"))
    if len(payload) > 100_000:
        raise ValueError("Removal snapshot exceeds the workflow output budget.")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"removals={payload}\n")
    print(f"Verified {len(snapshot['blocked'])} removals against current tool state.")


if __name__ == "__main__":
    main()
