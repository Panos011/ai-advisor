import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import api


class SearchStartupTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "meta.jsonl"
        self.rows = [
            {"Name": "Draft", "Description": "Draft text", "Price": "Free"},
            {"Name": "Coder", "Categories": "Coding", "Price": "$15/month"},
        ]
        self.path.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        api.build_search_cache(str(self.path))

    def test_cold_search_matches_original_without_recomputing(self):
        expected = [api._compute_search_tokens(row) for row in self.rows]
        with patch.object(api, "_compute_search_tokens", side_effect=AssertionError):
            actual = api._search_index(self.rows, warm_path=str(self.path))
            self.assertEqual(actual, expected)
            self.assertIs(api._search_index(self.rows), actual)

    def test_catalogue_change_misses_cache_even_at_equal_length(self):
        self.path.write_text(self.path.read_text().replace("Draft", "Other"))
        self.assertIsNone(api._load_search_cache(str(self.path), 2))

    def test_corrupt_or_incomplete_data_never_served(self):
        self.assertIsNone(api._load_search_cache(str(self.path), 1))
        cache = Path(api._search_cache_path(str(self.path)))
        cache.write_bytes(cache.read_bytes()[:-5])
        self.assertEqual(api._search_index(self.rows, warm_path=str(self.path)),
                         [api._compute_search_tokens(row) for row in self.rows])
