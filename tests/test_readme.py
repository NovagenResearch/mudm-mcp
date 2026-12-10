"""The README's tool table is checked against the registered tools."""
import asyncio
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def test_every_registered_tool_is_named_in_the_readme():
    from mudm_mcp import server
    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    text = README.read_text(encoding="utf-8")
    missing = sorted(n for n in names if f"`{n}`" not in text)
    assert not missing, f"README does not name: {missing}"


def test_readme_and_docs_have_no_dashes():
    import re
    root = README.parent
    for path in (README, root / "docs" / "demo.md", root / "docs" / "measurements-0.2.md"):
        if path.exists():
            assert not re.search("[—–]", path.read_text(encoding="utf-8")), path.name


def test_documents_do_not_mention_how_the_work_was_organised():
    root = README.parent
    for path in (README, root / "docs" / "demo.md", root / "docs" / "measurements-0.2.md"):
        text = path.read_text(encoding="utf-8").lower()
        for word in ("controller", "addendum", "implementer"):
            assert word not in text, f"{path.name} contains {word!r}"
