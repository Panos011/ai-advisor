import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from Advisor_Publication_Callback import (
    covered_by_catalog,
    publication_payload,
    record_outcome,
    verified_index,
)


VERSION = "0123456789abcdef"
CUTOFF = "2026-12-29T15:00:00Z"
MANIFEST = {"catalog_version": VERSION, "catalog_generated_at": CUTOFF, "rows": 2}


class CallbackTests(unittest.TestCase):
    def test_full_catalogue_requires_the_deployed_version_and_row_count(self):
        with self.assertRaisesRegex(ValueError, "does not cover"):
            publication_payload({}, VERSION, {**MANIFEST, "catalog_version": "old"}, True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "index_manifest.json").write_text(json.dumps(MANIFEST))
            metadata = root / "meta.jsonl"
            metadata.write_text('{"Tool_ID":"present"}\n')
            with self.assertRaisesRegex(ValueError, "row count"):
                verified_index(root)
            metadata.write_text('{"Tool_ID":"present"}\n{"Tool_ID":""}\n')
            self.assertEqual(verified_index(root), (MANIFEST, {"present"}))

    def test_only_covered_requests_can_be_settled(self):
        for collection, tool, when, expected in (
            ("advisorDatasetUpserts", "present", CUTOFF, True),
            ("advisorDatasetUpserts", "absent", CUTOFF, False),
            ("advisorDatasetDeletions", "present", CUTOFF, False),
            ("advisorDatasetDeletions", "absent", CUTOFF, True),
            ("advisorDatasetUpserts", "present", "2026-12-29T15:00:01Z", False),
            ("advisorDatasetDeletions", "absent", None, False),
        ):
            with self.subTest(collection=collection, tool=tool, when=when):
                doc = Mock(id=tool)
                doc.to_dict.return_value = {"requestedAt": when}
                self.assertEqual(
                    covered_by_catalog(collection, doc, CUTOFF, {"present"}), expected
                )
                self.assertFalse(covered_by_catalog(collection, doc, None, {"present"}))

    @patch("Advisor_Publication_Callback.settle_pending_publications")
    def test_same_version_retries_a_failed_batch_then_avoids_duplicate_writes(self, settle):
        db = Mock()
        receipt = db.collection.return_value.document.return_value
        receipt.get.return_value.to_dict.return_value = None
        payload = publication_payload({}, VERSION, MANIFEST, True)
        self.assertEqual(payload["backfill"]["catalogGeneratedAt"], CUTOFF)
        settle.side_effect = [RuntimeError("batch conflict"), 2, 0]
        args = (db, payload, True, "", "now", {"present"})
        with self.assertRaisesRegex(RuntimeError, "batch conflict"):
            record_outcome(*args)
        receipt.set.assert_not_called()

        record_outcome(*args)
        db.collection.assert_called_with("advisorDatasetBackfills")
        db.collection.return_value.document.assert_called_with(f"scheduled-{VERSION}")
        update = receipt.set.call_args.args[0]
        self.assertEqual(update["syncStatus"], "synced")
        self.assertEqual(update["settledThrough"], CUTOFF)
        receipt.get.return_value.to_dict.return_value = update
        record_outcome(*args)
        self.assertEqual(settle.call_count, 3)
        receipt.set.assert_called_once()

    @patch("Advisor_Publication_Callback.settle_pending_publications")
    def test_failed_build_records_failure_without_syncing_other_requests(self, settle):
        db = Mock()
        payload = publication_payload({}, VERSION, {}, False)
        record_outcome(db, payload, False, "x" * 1000, "now")
        update = db.collection.return_value.document.return_value.set.call_args.args[0]
        self.assertEqual(update["syncStatus"], "failed")
        self.assertEqual(len(update["syncError"]), 500)
        self.assertNotIn("syncedAt", update)
        settle.assert_not_called()

    @patch("Advisor_Publication_Callback.settle_pending_publications")
    def test_dispatch_is_limited_to_the_requested_document(self, settle):
        for action, key, field, collection in (
            ("advisor-tool-upserted", "upsert", "toolId", "advisorDatasetUpserts"),
            ("advisor-catalog-backfill-requested", "backfill", "runId", "advisorDatasetBackfills"),
        ):
            db = Mock()
            event = {"action": action, "client_payload": {
                key: {field: "one", "settlePending": True}
            }}
            payload = publication_payload(event, "", {}, True)
            record_outcome(db, payload, True, "", "now")
            db.collection.assert_called_once_with(collection)
            db.collection.return_value.document.assert_called_once_with("one")
            payload[key][field] = "one/subcollection/two"
            with self.assertRaises(ValueError):
                record_outcome(db, payload, True, "", "now")
        settle.assert_not_called()
