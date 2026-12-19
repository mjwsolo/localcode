"""server.json, the MCP Registry listing, matches the README that PyPI shows and the command users run."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_listing_names_this_package_and_starts_the_mcp_server():
    listing = json.loads((ROOT / "server.json").read_text())
    package = listing["packages"][0]
    # The registry reads this line from the README on PyPI to check who owns the package.
    assert listing["name"] == re.search(r"<!-- mcp-name: (\S+) -->", (ROOT / "README.md").read_text()).group(1)
    assert len(listing["description"]) <= 100
    assert (package["registryType"], package["identifier"]) == ("pypi", "localcode")
    assert [a["value"] for a in package["packageArguments"]] == ["mcp", "serve"]
    assert listing["version"] == package["version"]
