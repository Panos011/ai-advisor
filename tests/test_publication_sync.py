import csv
import gzip
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from Advisor_Publication_Callback import requested_before_catalog
from Apply_Publications import (
    apply_backfill,
    apply_upsert,
    download_catalog,
    parse_payload,
    read_rows,
    validate_catalog_url,
    write_catalog_state,
    write_rows,
)
from Catalog_Publication_Poll import (
    build_backfill_payload,
    parse_catalog_metadata,
    read_applied_version,
)
from Normalise_Workflow_Key import normalise_secret
from Wait_For_Advisor_Deploy import deployment_matches


PUBLIC_VERSION = "0123456789abcdef"
PUBLIC_URL = (
    "https://firebasestorage.googleapis.com/v0/b/"
    "ai-discovery-platform-public-artifacts/o/catalog%2F"
    f"tool-catalog-{PUBLIC_VERSION}-20260925T231234123Z-abcd1234.json?alt=media"
)


def public_document(url=PUBLIC_URL):
    return {"fields": {
        "version": {"stringValue": PUBLIC_VERSION},
        "downloadUrl": {"stringValue": url},
        "toolCount": {"integerValue": "1"},
        "generatedAt": {"timestampValue": "2026-09-25T23:12:34.123Z"},
    }}


class PublicationSyncTests(unittest.TestCase):
    def test_workflow_key_normalisation_removes_paste_artifacts(self):
        self.assertEqual(
            normalise_secret('  "sk-project-key\n"  '),
            "sk-project-key",
        )
        self.assertEqual(
            normalise_secret("OPENAI_API_KEY='sk-project-key\r\n'"),
            "sk-project-key",
        )

    def test_incremental_upsert_updates_by_tool_id_without_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "tools.csv"
            apply_upsert({
                "toolId": "tool-1",
                "name": "Original",
                "description": "First description",
                "website": "https://example.com",
                "features": ["Writing"],
            }, dataset)
            count = apply_upsert({
                "toolId": "tool-1",
                "name": "Renamed",
                "description": "Updated description",
                "website": "https://example.com",
                "features": ["Writing", "Research"],
            }, dataset)
            self.assertEqual(count, 1)
            with open(dataset, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["Name"], "Renamed")
            self.assertIn("Research", rows[0]["Features"])
            self.assertEqual(rows[0]["Tool_ID"], "tool-1")

    @patch("Apply_Publications.download_catalog")
    def test_snapshot_does_not_resurrect_old_prices_or_claims(self, download):
        current = {"id": "current", "name": "Current", "description": "Latest",
                   "website": "https://shared.example/current"}
        download.return_value = {"catalogVersion": "v1", "tools": [current]}
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "tools.csv"
            for kind in ("upsert", "backfill"):
                with self.subTest(kind=kind):
                    write_rows([
                        {"Name": "Sibling", "Tool_ID": "other", "Price": "$500",
                         "Tool_link": "https://shared.example/other", "Logo_File": "other.png"},
                        {"Name": "Current", "Tool_ID": "current", "Price": "$10",
                         "Features": "Export", "Pros": "Cheap", "Unique_Value": "Old",
                         "Logo_File": "current.png"},
                    ], dataset)
                    if kind == "upsert":
                        apply_upsert(current, dataset)
                    else:
                        apply_backfill({"catalogVersion": "v1", "toolCount": 1}, dataset)
                    rows = {r["Tool_ID"]: r for r in read_rows(dataset)}
                    if kind == "upsert":
                        self.assertEqual(rows["other"]["Price"], "$500")
                    else:
                        self.assertNotIn("other", rows)
                    self.assertEqual(rows["current"]["Logo_File"], "current.png")
                    for field in ("Price", "Features", "Pros", "Unique_Value"):
                        self.assertEqual(rows["current"][field], "")

    @patch("Apply_Publications.download_catalog")
    def test_legacy_deduplication_requires_more_than_a_shared_vendor(self, download):
        current = {"toolId": "editor", "name": "Editor", "description": "New",
                   "website": "https://vendor.example/editor"}
        download.return_value = {"catalogVersion": "v1", "tools": [current]}
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "tools.csv"
            for kind in ("upsert", "backfill"):
                with self.subTest(kind=kind):
                    write_rows([
                        {"Name": "Editor", "Tool_link": "https://vendor.example", "Price": "$90"},
                        {"Name": "Other", "Tool_link": "https://vendor.example/other"},
                        {"Name": "Editor", "Tool_link": "https://separate.example"},
                    ], dataset)
                    before = dataset.read_bytes()
                    with self.assertRaisesRegex(ValueError, "stable tool id"):
                        apply_upsert(dict(current, toolId=""), dataset)
                    self.assertEqual(dataset.read_bytes(), before)
                    if kind == "upsert":
                        apply_upsert(current, dataset)
                    else:
                        apply_backfill({"catalogVersion": "v1"}, dataset)
                    rows = read_rows(dataset)
                    self.assertCountEqual([r["Tool_link"] for r in rows], [
                        current["website"], "https://vendor.example/other", "https://separate.example",
                    ])
                    self.assertFalse(any(r["Price"] for r in rows))

    @patch("Apply_Publications.download_catalog")
    def test_backfill_replaces_dataset_and_honours_catalogue_version(self, download):
        download.return_value = {
            "catalogVersion": "v1",
            "tools": [{
                "id": "tool-2",
                "name": "Published",
                "description": "Published description",
                "website": "https://published.example",
                "category": "Writing",
                "capabilities": ["text generation"],
            }],
        }
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "tools.csv"
            count = apply_backfill({
                "catalogVersion": "v1",
                "catalogDownloadUrl": (
                    "https://firebasestorage.googleapis.com/v0/b/"
                    "ai-discovery-platform.firebasestorage.app/o/"
                    "catalog%2Ftool-catalog-v1.json?alt=media&token=secret"
                ),
                "toolCount": 1,
            }, dataset)
            self.assertEqual(count, 1)
            with open(dataset, newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["Tool_ID"], "tool-2")
            self.assertIn("text generation", row["Features"])

    def test_payload_requires_one_supported_publication_shape(self):
        with tempfile.NamedTemporaryFile("w+", suffix=".json") as handle:
            json.dump({"unexpected": {}}, handle)
            handle.flush()
            with self.assertRaises(ValueError):
                parse_payload(handle.name)

    def test_backfill_rejects_non_commai_storage_urls(self):
        with self.assertRaises(ValueError):
            validate_catalog_url("https://attacker.example/catalog.json")

    @patch("Apply_Publications.urlopen")
    def test_poll_and_apply_current_public_artifact(self, request):
        url = PUBLIC_URL + "&token=fixture"
        metadata = parse_catalog_metadata(public_document(url))
        backfill = build_backfill_payload(metadata)["backfill"]
        self.assertFalse(backfill["allowLegacyUnversioned"])
        catalog = {
            "catalogVersion": PUBLIC_VERSION,
            "tools": [{"id": "new", "name": "New", "description": "Example"}],
        }
        response = request.return_value.__enter__.return_value
        response.read.return_value = gzip.compress(json.dumps(catalog).encode())
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "tools.csv"
            self.assertEqual(apply_backfill(backfill, dataset), 1)
            with dataset.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(next(csv.DictReader(handle))["Tool_ID"], "new")
        self.assertEqual(request.call_args.args[0].full_url, url)

    @patch("Apply_Publications.urlopen")
    def test_poll_and_dispatch_reject_untrusted_or_mismatched_sources(self, request):
        for url in (
            PUBLIC_URL.replace("https:", "http:"),
            PUBLIC_URL.replace("googleapis.com", "googleapis.com.example"),
            PUBLIC_URL.replace("googleapis.com", "googleapis.com:1234"),
            PUBLIC_URL.replace("https://", "https://user@"),
            PUBLIC_URL.replace("-public-artifacts", "-untrusted"),
            PUBLIC_URL.replace("tool-catalog", "tool-index"),
            PUBLIC_URL.replace("%2F", "%252F"),
            PUBLIC_URL.replace("%2F", "%2F..%2F"),
            PUBLIC_URL.replace(PUBLIC_VERSION, "f" * 16),
            PUBLIC_URL.replace("-20260925T231234123Z-abcd1234", ""),
            PUBLIC_URL.replace("abcd1234.json", "anything.json"),
            PUBLIC_URL.replace("alt=media", "alt=json"),
            PUBLIC_URL + "&alt=media",
            PUBLIC_URL + "#fragment",
        ):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    parse_catalog_metadata(public_document(url))
                with self.assertRaises(ValueError):
                    download_catalog(url, PUBLIC_VERSION)
        request.assert_not_called()

    @patch("Apply_Publications.urlopen")
    def test_invalid_public_artifact_never_overwrites_existing_dataset(self, request):
        backfill = build_backfill_payload(parse_catalog_metadata(public_document()))["backfill"]
        backfill["allowLegacyUnversioned"] = True
        response = request.return_value.__enter__.return_value
        tool = {"id": "one", "name": "One", "description": "Example"}
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "tools.csv"
            dataset.write_text("unchanged", encoding="utf-8")
            for body in (
                {"tools": [tool]},
                {"catalogVersion": "f" * 16, "tools": [tool]},
                {"catalogVersion": PUBLIC_VERSION, "tools": []},
            ):
                response.read.return_value = json.dumps(body).encode()
                with self.assertRaises(ValueError):
                    apply_backfill(backfill, dataset)
                self.assertEqual(dataset.read_text(encoding="utf-8"), "unchanged")

    def test_deployment_requires_both_exact_verified_manifests(self):
        tools = {"rows": 2, "built_at": "a", "catalog_version": PUBLIC_VERSION}
        claims = {"tools": 2, "claims": 8, "built_at": "b"}
        health = {
            "ok": True,
            "items": 2,
            "vectors_loaded": True,
            "index_manifest": {**tools, "verified": True},
            "claim_index": {
                "loaded": True, "claims": 8,
                "manifest": {**claims, "verified": True},
            },
        }
        self.assertTrue(deployment_matches(health, tools, claims))
        for change in (
            {"items": 1},
            {"vectors_loaded": False},
            {"index_manifest": {**tools, "verified": False}},
            {"index_manifest": {**tools, "verified": True, "catalog_version": "old"}},
            {"claim_index": {**health["claim_index"], "loaded": False}},
            {"claim_index": {**health["claim_index"], "manifest": {
                **claims, "verified": True, "built_at": "old",
            }}},
        ):
            with self.subTest(change=change):
                self.assertFalse(deployment_matches({**health, **change}, tools, claims))

    def test_public_metadata_becomes_a_bounded_recovery_payload(self):
        metadata = parse_catalog_metadata({
            "fields": {
                "version": {"stringValue": "0123456789abcdef"},
                "downloadUrl": {"stringValue": (
                    "https://firebasestorage.googleapis.com/v0/b/"
                    "ai-discovery-platform.firebasestorage.app/o/catalog%2F"
                    "tool-catalog-0123456789abcdef.json?alt=media&token=x"
                )},
                "toolCount": {"integerValue": "2135"},
                "generatedAt": {"timestampValue": "2026-08-01T12:00:00Z"},
                "republishedAt": {
                    "timestampValue": "2026-08-08T12:00:00Z"
                },
            },
        })
        payload = build_backfill_payload(metadata)
        self.assertEqual(
            payload["backfill"]["catalogVersion"], "0123456789abcdef"
        )
        self.assertEqual(payload["backfill"]["toolCount"], 2135)
        self.assertTrue(payload["backfill"]["allowLegacyUnversioned"])
        self.assertEqual(
            payload["backfill"]["catalogGeneratedAt"],
            "2026-08-08T12:00:00Z",
        )
        self.assertTrue(payload["backfill"]["settlePending"])

    def test_catalog_state_prevents_rebuilding_the_same_version(self):
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / "state.json"
            write_catalog_state({
                "catalogVersion": "0123456789abcdef",
                "catalogGeneratedAt": "2026-08-08T12:00:00Z",
            }, 2135, state)
            self.assertEqual(
                read_applied_version(state), "0123456789abcdef"
            )

    def test_recovery_only_settles_requests_covered_by_catalog_snapshot(self):
        cutoff = "2026-08-08T12:00:00Z"
        self.assertTrue(requested_before_catalog({
            "requestedAt": datetime(
                2026, 8, 8, 11, 59, tzinfo=timezone.utc
            ),
        }, cutoff))
        self.assertFalse(requested_before_catalog({
            "requestedAt": datetime(
                2026, 8, 8, 12, 1, tzinfo=timezone.utc
            ),
        }, cutoff))

    @patch("Apply_Publications.download_catalog")
    def test_legacy_unversioned_catalogue_needs_explicit_compatibility(self, download):
        download.return_value = {
            "tools": [{
                "id": "legacy",
                "name": "Legacy",
                "description": "Legacy published description",
            }],
        }
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "tools.csv"
            with self.assertRaises(ValueError):
                apply_backfill({
                    "catalogVersion": "0123456789abcdef",
                    "catalogDownloadUrl": (
                        "https://firebasestorage.googleapis.com/v0/b/"
                        "ai-discovery-platform.firebasestorage.app/o/catalog%2F"
                        "tool-catalog-legacy.json?alt=media&token=x"
                    ),
                    "toolCount": 1,
                }, dataset)
            self.assertEqual(apply_backfill({
                "catalogVersion": "0123456789abcdef",
                "catalogDownloadUrl": (
                    "https://firebasestorage.googleapis.com/v0/b/"
                    "ai-discovery-platform.firebasestorage.app/o/catalog%2F"
                    "tool-catalog-legacy.json?alt=media&token=x"
                ),
                "toolCount": 1,
                "allowLegacyUnversioned": True,
            }, dataset), 1)

    @patch("Apply_Publications.download_catalog")
    def test_backfill_preserves_long_tail_but_removes_archived_managed_rows(
        self, download
    ):
        download.return_value = {
            "catalogVersion": "v2",
            "tools": [{
                "id": "catalog-tool",
                "name": "Catalog Tool",
                "description": "Current catalogue description",
            }],
        }
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "tools.csv"
            with open(dataset, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "Name", "Description", "Tool_ID"
                ])
                writer.writeheader()
                writer.writerows([
                    {
                        "Name": "Long Tail Specialist",
                        "Description": "Useful specialist",
                        "Tool_ID": "",
                    },
                    {
                        "Name": "Archived Managed Tool",
                        "Description": "No longer published",
                        "Tool_ID": "archived-tool",
                    },
                ])
            count = apply_backfill({
                "catalogVersion": "v2",
                "catalogDownloadUrl": (
                    "https://firebasestorage.googleapis.com/v0/b/"
                    "ai-discovery-platform.firebasestorage.app/o/catalog%2F"
                    "tool-catalog-v2.json?alt=media&token=x"
                ),
                "toolCount": 1,
            }, dataset)
            self.assertEqual(count, 2)
            with open(dataset, newline="", encoding="utf-8") as handle:
                names = {row["Name"] for row in csv.DictReader(handle)}
            self.assertEqual(names, {"Catalog Tool", "Long Tail Specialist"})


if __name__ == "__main__":
    unittest.main()
