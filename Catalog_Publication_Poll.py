"""Prepare a verified public catalogue rebuild for event-driven and scheduled runs."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from Catalog_Source import LEGACY_BUCKET, VERSION_PATTERN, validate_catalog_url


CATALOG_METADATA_URL = (
    "https://firestore.googleapis.com/v1/projects/ai-discovery-platform/"
    "databases/(default)/documents/catalogMetadata/current"
)
DEFAULT_STATE = "index/catalog_publication.json"


def firestore_value(value):
    """Decode the small subset of Firestore REST values used by metadata."""
    if not isinstance(value, dict):
        return None
    for key in (
        "stringValue", "timestampValue", "integerValue", "doubleValue",
        "booleanValue",
    ):
        if key not in value:
            continue
        raw = value[key]
        if key == "integerValue":
            return int(raw)
        if key == "doubleValue":
            return float(raw)
        return raw
    return None


def parse_catalog_metadata(document):
    fields = document.get("fields") if isinstance(document, dict) else None
    if not isinstance(fields, dict):
        raise ValueError("Catalogue metadata response has no Firestore fields.")
    metadata = {key: firestore_value(value) for key, value in fields.items()}
    version = str(metadata.get("version") or "").strip()
    download_url = str(metadata.get("downloadUrl") or "").strip()
    tool_count = int(metadata.get("toolCount") or 0)
    generated_at = str(
        metadata.get("republishedAt") or metadata.get("generatedAt") or ""
    ).strip()
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError("Catalogue metadata has an invalid version.")
    validate_catalog_url(download_url, version)
    if tool_count < 1:
        raise ValueError("Catalogue metadata has no active tools.")
    if not generated_at:
        raise ValueError("Catalogue metadata has no generation timestamp.")
    return {
        "version": version,
        "downloadUrl": download_url,
        "toolCount": tool_count,
        "generatedAt": generated_at,
    }


def fetch_catalog_metadata(url=CATALOG_METADATA_URL):
    request = Request(url, headers={
        "Accept": "application/json",
        "User-Agent": "CommAI-Advisor-Catalogue-Poller/1.0",
    })
    with urlopen(request, timeout=30) as response:
        return parse_catalog_metadata(json.load(response))


def read_applied_version(path=DEFAULT_STATE):
    try:
        with open(path, encoding="utf-8") as handle:
            state = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError):
        return ""
    return str(state.get("catalogVersion") or "").strip()


def build_backfill_payload(metadata):
    version = metadata["version"]
    bucket = validate_catalog_url(metadata["downloadUrl"], version)
    return {
        "backfill": {
            "runId": f"scheduled-{version}",
            "requestedBy": "advisor-scheduled-recovery",
            "catalogVersion": version,
            "catalogDownloadUrl": metadata["downloadUrl"],
            "catalogGeneratedAt": metadata["generatedAt"],
            "toolCount": metadata["toolCount"],
            "settlePending": True,
            "allowLegacyUnversioned": bucket == LEGACY_BUCKET,
        }
    }


def append_github_output(path, key, value):
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"{key}={value}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", required=True)
    parser.add_argument("--state", default=DEFAULT_STATE)
    parser.add_argument("--github-output", default=os.getenv("GITHUB_OUTPUT"))
    parser.add_argument("--reconcile-removals", action="store_true")
    args = parser.parse_args()

    # In production every trigger reads the same canonical catalogue. No
    # untrusted event payload may bypass the active-tool or blocklist checks.
    removals_changed = False
    if args.reconcile_removals:
        from Advisor_Removals import reconcile

        removals_changed = reconcile(json.loads(os.environ["REMOVAL_SNAPSHOT"]))
    dispatch_payload = "" if args.reconcile_removals else os.getenv("CLIENT_PAYLOAD", "").strip()
    if dispatch_payload and dispatch_payload not in {"null", "{}"}:
        payload = json.loads(dispatch_payload)
        if not isinstance(payload, dict):
            raise ValueError("Repository dispatch payload must be an object.")
        Path(args.payload).write_text(
            json.dumps(payload), encoding="utf-8"
        )
        append_github_output(args.github_output, "needs_sync", "true")
        append_github_output(args.github_output, "source", "dispatch")
        print("Using the instant Firebase publication event.")
        return

    metadata = fetch_catalog_metadata()
    current_version = read_applied_version(args.state)
    needs_sync = removals_changed or metadata["version"] != current_version
    Path(args.payload).write_text(
        json.dumps(build_backfill_payload(metadata)), encoding="utf-8"
    )
    append_github_output(
        args.github_output, "needs_sync", "true" if needs_sync else "false"
    )
    append_github_output(args.github_output, "source", "catalogue_poll")
    append_github_output(args.github_output, "catalog_version", metadata["version"])
    if removals_changed:
        print("Advisor removal list changed. Rebuilding retrieval.")
    elif needs_sync:
        print(
            "CommAI catalogue changed from "
            f"{current_version or 'unrecorded'} to {metadata['version']}."
        )
    else:
        print(f"Advisor already contains catalogue {current_version}.")


if __name__ == "__main__":
    main()
