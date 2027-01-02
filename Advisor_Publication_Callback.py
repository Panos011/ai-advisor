"""Settle CommAI's durable Advisor publication queue after runtime deploy."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path


def target(payload):
    if isinstance(payload.get("upsert"), dict):
        return "advisorDatasetUpserts", payload["upsert"].get("toolId")
    if isinstance(payload.get("backfill"), dict):
        return "advisorDatasetBackfills", payload["backfill"].get("runId")
    return None, None


def parsed_timestamp(value):
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))


def requested_before_catalog(data, catalog_generated_at):
    requested_at = data.get("requestedAt") if isinstance(data, dict) else None
    cutoff = parsed_timestamp(catalog_generated_at)
    requested = parsed_timestamp(requested_at)
    if not cutoff or not requested:
        return False
    return requested <= cutoff


def covered_by_catalog(collection_name, document, cutoff, tool_ids, blocked_ids, version):
    data = document.to_dict()
    # Rebuilding identical content does not change the deployed timestamp.
    # An exact version match also covers later requests for that content.
    same_version = version and data.get("catalogVersion") == version
    if not same_version and not requested_before_catalog(data, cutoff):
        return False
    if collection_name == "advisorDatasetUpserts":
        return document.id in tool_ids
    if collection_name == "advisorDatasetDeletions":
        return document.id not in tool_ids and document.id in blocked_ids
    return False


def settle_pending_publications(db, backfill, tool_ids, blocked_ids):
    """Settle queue records provably covered by the deployed catalogue."""
    from google.cloud.firestore_v1.base_query import FieldFilter
    from google.cloud import firestore

    cutoff = backfill.get("catalogGeneratedAt")
    version = str(backfill.get("catalogVersion") or "")
    update = {
        "syncStatus": "synced",
        "syncError": None,
        "syncedAt": firestore.SERVER_TIMESTAMP,
        "updatedAt": firestore.SERVER_TIMESTAMP,
        "settledByCatalogVersion": version,
    }
    pending = []
    for collection_name in (
        "advisorDatasetUpserts", "advisorDatasetDeletions"
    ):
        query = db.collection(collection_name).where(
            filter=FieldFilter("syncStatus", "==", "pending")
        )
        for document in query.select(["requestedAt", "catalogVersion"]).stream():
            if covered_by_catalog(
                collection_name, document, cutoff, tool_ids, blocked_ids, version
            ):
                pending.append(document)

    backfills = db.collection("advisorDatasetBackfills").where(
        filter=FieldFilter("syncStatus", "==", "pending")
    )
    for document in backfills.select(["catalogVersion"]).stream():
        if str(document.to_dict().get("catalogVersion") or "") == version:
            pending.append(document)

    for offset in range(0, len(pending), 400):
        batch = db.batch()
        for document in pending[offset:offset + 400]:
            # A requeued request must not be overwritten by an older snapshot.
            batch.update(document.reference, update, option=db.write_option(
                last_update_time=document.update_time
            ))
        batch.commit()
    return len(pending)


def verified_index(directory):
    with (directory / "index_manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    with (directory / "meta.jsonl").open(encoding="utf-8") as handle:
        ids = [json.loads(line)["Tool_ID"] for line in handle]
    if not ids or len(ids) != manifest["rows"]:
        raise ValueError("Verified metadata does not match the deployed row count.")
    return manifest, set(filter(None, ids))


def verified_blocklist(path):
    """Read the blocklist checked out from the same commit as the verified index."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError("Invalid verified blocklist.")
    # Legacy name-only entries cannot establish deletion of a specific ID.
    return {e["toolId"] for e in entries if isinstance(e.get("toolId"), str) and e["toolId"]}


def publication_payload(event, catalog_version, verified, succeeded):
    """Use only the dispatch target or the exact catalogue verified in production."""
    if not catalog_version:
        action = event.get("action")
        payload = event.get("client_payload") or {}
        if action == "advisor-tool-upserted":
            return {"upsert": {"toolId": payload["upsert"]["toolId"]}}
        if action == "advisor-catalog-backfill-requested":
            return {"backfill": {"runId": payload["backfill"]["runId"]}}
        raise ValueError("Missing catalogue version or supported dispatch event.")

    if not re.fullmatch(r"[a-f0-9]{16}", catalog_version):
        raise ValueError("Invalid publication version.")
    backfill = {
        "runId": f"scheduled-{catalog_version}",
        "catalogVersion": catalog_version,
        "settlePending": True,
    }
    if succeeded:
        if verified.get("catalog_version") != catalog_version:
            raise ValueError("Production manifest does not cover this catalogue.")
        # Republishing identical content can advance the public pointer timestamp.
        # Only the deployed manifest proves which requests are covered.
        backfill["catalogGeneratedAt"] = verified.get("catalog_generated_at")
    return {"backfill": backfill}


def record_outcome(db, payload, succeeded, error, timestamp, tool_ids=None, blocked_ids=None):
    collection, document_id = target(payload)
    if not isinstance(document_id, str) or not document_id.strip() or "/" in document_id:
        raise ValueError("Cannot identify the publication callback target.")

    reference = db.collection(collection).document(document_id)
    update = {
        "syncStatus": "synced" if succeeded else "failed",
        "syncError": None if succeeded else (
            error or "Advisor publication workflow failed."
        )[:500],
        "syncedAt" if succeeded else "failedAt": timestamp,
        "updatedAt": timestamp,
    }
    backfill = payload.get("backfill") or {}
    if succeeded and backfill.get("settlePending") is True:
        previous = reference.get().to_dict() or {}
        version = backfill["catalogVersion"]
        cutoff = backfill.get("catalogGeneratedAt")
        if tool_ids is None or blocked_ids is None:
            raise ValueError("Verified index and blocklist required for catalogue settlement.")
        # Check again even with a receipt: a backfill for the same version
        # can arrive later. Write the receipt only after all batches commit.
        settled = settle_pending_publications(db, backfill, tool_ids, blocked_ids)
        print(f"Settled {settled} covered publication queue records.")
        if (
            previous.get("syncStatus") == "synced"
            and previous.get("settledByCatalogVersion") == version
            and previous.get("settledThrough") == cutoff
        ):
            print("Verified catalogue already settled.")
            return

        update.update(settledByCatalogVersion=version, settledThrough=cutoff)

    reference.set(update, merge=True)
    print(f"Recorded {update['syncStatus']} for {collection}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", required=True)
    parser.add_argument("--catalog-version", default="")
    parser.add_argument("--index", type=Path, default=Path("index"))
    parser.add_argument("--outcome", choices=("success", "failure"), required=True)
    parser.add_argument("--error", default="")
    args = parser.parse_args()
    succeeded = args.outcome == "success"
    verified, tool_ids, blocked_ids = {}, None, None
    if args.catalog_version and succeeded:
        verified, tool_ids = verified_index(args.index)
        blocked_ids = verified_blocklist(args.index.parent / "deleted_tools.json")
    with open(args.event, encoding="utf-8") as handle:
        payload = publication_payload(
            json.load(handle), args.catalog_version, verified, succeeded,
        )

    # The isolated callback job supplies short-lived Application Default Credentials.
    from google.cloud import firestore

    db = firestore.Client(project="ai-discovery-platform")
    record_outcome(
        db, payload, succeeded, args.error, firestore.SERVER_TIMESTAMP, tool_ids, blocked_ids
    )


if __name__ == "__main__":
    main()
