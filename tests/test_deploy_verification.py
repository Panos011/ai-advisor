import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DeploymentVerificationTests(unittest.TestCase):
    def test_slim_image_falls_back_to_gcloud_interpreter_or_fails_closed(self):
        # No python3 on PATH. Stub only the local "gcloud info" lookup.
        probe = """
            PATH=/missing
            gcloud() {
                [[ "$1" == info && "$2" == '--format=value(basic.python_location)' ]] || return 1
                echo "$candidate"
            }
            candidate="$1"
            source ./cloudbuild_python.sh
        """
        for location in (sys.executable, "", "relative/python3", "/missing/python3"):
            with self.subTest(location=location):
                result = subprocess.run(
                    ["bash", "-c", probe, "probe", location],
                    cwd=ROOT, capture_output=True,
                )
                self.assertEqual(result.returncode == 0, location == sys.executable)

    def test_cloud_build_health_file_requires_exact_artifacts_without_logging_payload(self):
        tools = {"rows": 1, "built_at": "new", "catalog_version": "abc"}
        claims = {"tools": 1, "claims": 4, "built_at": "new"}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "index_manifest.json"
            manifest.write_text(json.dumps(tools), encoding="utf-8")
            (root / "claims_manifest.json").write_text(json.dumps(claims), encoding="utf-8")
            for build in ("new", "stale"):
                response = root / "health.json"
                response.write_text(json.dumps({
                    "private": "not-for-logs",
                    "ok": True, "vectors_loaded": True, "items": 1,
                    "index_manifest": {**tools, "verified": True},
                    "claim_index": {
                        "claims": 4, "loaded": True,
                        "manifest": {**claims, "built_at": build, "verified": True},
                    },
                }), encoding="utf-8")
                result = subprocess.run([
                    sys.executable, "Wait_For_Advisor_Deploy.py",
                    "--manifest", str(manifest), "--health-file", str(response),
                ], cwd=ROOT, capture_output=True)
                self.assertEqual(result.returncode == 0, build == "new")
                self.assertNotIn(b"not-for-logs", result.stdout + result.stderr)
