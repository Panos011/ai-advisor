"""Allow only the two CommAI full-catalogue sources used by the publisher."""

import re
from urllib.parse import parse_qs, urlsplit


PUBLIC_BUCKET = "ai-discovery-platform-public-artifacts"
LEGACY_BUCKET = "ai-discovery-platform.firebasestorage.app"
VERSION_PATTERN = re.compile(r"[a-f0-9]{16}")
# Match the immutable object names in storage.public-artifacts.rules.
CATALOG_PATH = re.compile(
    r"/v0/b/(?P<bucket>[^/]+)/o/catalog%2[Ff]tool-catalog-"
    r"(?P<version>[a-f0-9]{16})"
    r"(?P<stamp>-[0-9]{8}T[0-9]{9}Z-[a-f0-9]{8})?\.json"
)


def validate_catalog_url(url, expected_version=None):
    """Check both the scheduled Firestore pointer and direct dispatch URLs."""
    parsed = urlsplit(url)
    match = CATALOG_PATH.fullmatch(parsed.path)
    if (
        parsed.scheme != "https"
        or parsed.netloc != "firebasestorage.googleapis.com"
        or parsed.fragment
        or any(char.isspace() for char in url)
        or parse_qs(parsed.query, keep_blank_values=True).get("alt") != ["media"]
        or not match
        or match["bucket"] not in (PUBLIC_BUCKET, LEGACY_BUCKET)
        or (match["bucket"] == PUBLIC_BUCKET and not match["stamp"])
    ):
        raise ValueError("Unexpected CommAI catalogue download URL.")
    if expected_version is not None and match["version"] != expected_version:
        raise ValueError("Catalogue URL version does not match the publication.")
    return match["bucket"]
