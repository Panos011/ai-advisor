import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from Advisor_Removals import current_removals, reconcile
from Apply_Publications import apply_backfill, read_rows, write_rows
from Catalog_Publication_Poll import main


def removal(tool, **fields):
    return dict(toolId=tool, nameKey=tool, domainKey=tool + ".example",
                action="permanent_delete", **fields)


def queue(items):
    db = Mock()
    docs = []
    tools = {}
    for tool_id, data, state in items:
        doc = Mock(id=tool_id)
        doc.to_dict.return_value = data
        docs.append(doc)
        tools[tool_id] = Mock()
        current = tools[tool_id].get.return_value
        current.exists = state is not None
        current.to_dict.return_value = state
    db.collection.return_value.select.return_value.stream.return_value = docs
    db.collection.return_value.document.side_effect = tools.__getitem__
    return db


class RemovalSync(TestCase):
    def test_live_tool_supersedes_stale_request_and_historical_gaps_are_recovered(self):
        deleted = removal("gone")
        archived = dict(removal("old"), action="soft_delete")
        db = queue([
            ("gone", dict(deleted, syncStatus="synced", requestedBy="private",
                          archiveReason="private", sourceUrlKey="private"), None),
            ("old", archived, {"status": "archived"}),
            ("back", dict(removal("back"), action="soft_delete", syncStatus="pending"),
             {"status": "active", "isDeleted": False}),
            ("clear", {"syncStatus": "cancelled"}, None),
        ])
        self.assertEqual(current_removals(db), {
            "blocked": [deleted, archived], "released": ["back", "clear"]
        })
        self.assertNotIn("private", repr(db.mock_calls))

    def test_malformed_or_conflicting_snapshot_cannot_clear_the_blocklist(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "block.json")
            path.write_text('[{"toolId":"keep"}]')
            for invalid in [{}, {"blocked": [], "released": None},
                            {"blocked": [removal("x")], "released": ["x"]},
                            {"blocked": [removal("x"), removal("x")], "released": []},
                            {"blocked": [dict(removal("x"), domainKey="bad\\nkey")], "released": []}]:
                with self.assertRaises(ValueError):
                    reconcile(invalid, path)
            self.assertEqual(json.loads(path.read_text()), [{"toolId": "keep"}])
        with self.assertRaises(ValueError):
            current_removals(queue([("bad", removal("other"), None)]))
        with self.assertRaises(ValueError):
            current_removals(queue([("bad", dict(removal("bad"), action="soft_delete"), None)]))

    def test_idempotent_and_explicit_restore_preserves_unrelated_record(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "block.json")
            path.write_text(json.dumps([removal("back"), removal("keep")]))
            snapshot = {"blocked": [removal("gone", requestedBy="private")], "released": ["back"]}
            self.assertTrue(reconcile(snapshot, path))
            self.assertEqual(json.loads(path.read_text()), [removal("gone"), removal("keep")])
            self.assertFalse(reconcile(snapshot, path))

    @patch("Apply_Publications.load_blocklist", return_value=[removal("gone")])
    @patch("Apply_Publications.download_catalog")
    def test_idless_removed_rows_filtered_and_namesakes_preserved(self, download, _blocks):
        tool = {"id": "live", "name": "Live", "description": "Live tool"}
        download.return_value = {"tools": [tool], "catalogVersion": "abc"}
        with TemporaryDirectory() as folder:
            path = Path(folder, "tools.csv")
            write_rows([{"Name": "Gone", "Tool_link": "https://gone.example"},
                        {"Name": "Gone", "Tool_link": "https://another.example"},
                        {"Name": "Other", "Tool_link": "https://gone.example"}], path)
            self.assertEqual(apply_backfill({"catalogVersion": "abc"}, path), 3)
            self.assertEqual([r["Tool_link"] for r in read_rows(path)][1:],
                             ["https://another.example", "https://gone.example"])
            tool["id"] = "gone"
            with self.assertRaises(ValueError):
                apply_backfill({"catalogVersion": "abc"}, path)

    @patch("Catalog_Publication_Poll.fetch_catalog_metadata")
    def test_unchanged_version_rebuilds_once_when_blocklist_changed(self, fetch):
        version = "1234567890abcdef"
        fetch.return_value = {
            "version": version, "toolCount": 1, "generatedAt": "2027-01-01T12:00:00Z",
            "downloadUrl": ("https://firebasestorage.googleapis.com/v0/b/"
                            "ai-discovery-platform-public-artifacts/o/catalog%2F"
                            f"tool-catalog-{version}-20261201T120000000Z-12345678.json?alt=media")
        }
        snapshot = {"blocked": [removal("gone")], "released": []}
        argv = ["poll", "--reconcile-removals", "--state", "state", "--payload", "payload",
                "--github-output", "output"]
        with TemporaryDirectory() as folder, patch.object(sys, "argv", argv), patch.dict(
            os.environ, REMOVAL_SNAPSHOT=json.dumps(snapshot), CLIENT_PAYLOAD="not trusted"
        ):
            here = os.getcwd()
            try:
                os.chdir(folder)
                Path("deleted_tools.json").write_text("[]")
                Path("state").write_text(json.dumps({"catalogVersion": version}))
                main()
                self.assertIn("needs_sync=true", Path("output").read_text())
                Path("output").unlink()
                main()
                self.assertIn("needs_sync=false", Path("output").read_text())
            finally:
                os.chdir(here)
