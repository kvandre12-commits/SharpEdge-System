"""ALEXANDRIA catalog: schema, class/license guards, FTS search, contact sheet."""
import pytest

from cockpit import alexandria as ax


@pytest.fixture()
def seeded(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARPEDGE_HOME", str(tmp_path))
    (tmp_path / "cockpit").mkdir()
    (tmp_path / "data").mkdir()
    ax.init_db()
    ax.add_entry({"id": "test-recipe", "cls": "recipe", "title": "Test Recipe Mech",
                  "category": "character", "description": "a walking forge",
                  "license": "proprietary_ref", "attributes": "mech,walking"})
    ax.add_entry({"id": "test-usable", "cls": "usable", "title": "CC0 Gear Texture",
                  "category": "materials", "license": "cc0",
                  "attribution": "PolyHaven CC0", "attributes": "texture,metal"})
    ax.add_entry({"id": "test-concept", "cls": "concept", "title": "Soft Body Titan Skin",
                  "category": "character", "license": "unknown",
                  "missing_capability": "soft-body sim", "attributes": "mech,organic"})
    return tmp_path


def test_license_guard(seeded):
    with pytest.raises(ValueError):
        ax.add_entry({"id": "bad", "cls": "usable", "license": "unknown",
                      "title": "x", "category": "t"})
    with pytest.raises(ValueError):
        ax.add_entry({"id": "bad2", "cls": "usable", "license": "proprietary_ref",
                      "title": "x", "category": "t"})


def test_search_and_filters(seeded):
    assert {e["id"] for e in ax.search("mech")} >= {"test-recipe", "test-concept"}
    assert [e["id"] for e in ax.search("", cls="usable")] == ["test-usable"]
    assert ax.search("zzz-no-match") == []
    assert ax.get("test-recipe")["cls"] == "recipe"


def test_stats_shape(seeded):
    s = ax.stats()
    assert s["total"] == 3
    assert s["by_class"]["recipe"] == 1


def test_contact_sheet_renders(seeded):
    # Visual tooling is OPTIONAL (Pillow): clean CI installs may lack it.
    # Skip honestly rather than fail the gate -- the financial lake and
    # federation paths must never depend on imaging libraries.
    pytest.importorskip("PIL", reason="Pillow not installed (optional visual tooling)")
    from cockpit.alexandria_contact import contact_sheet
    out = contact_sheet("mech", out_name="test-sheet")
    assert out.is_file() and out.stat().st_size > 1000


def test_real_catalog_has_seed_entries():
    # The production catalog (data/alexandria of the MAIN phone checkout)
    # should carry the founding sweep. A clean clone/worktree checkout
    # has its own (empty) catalog by design -- assert only where the
    # production catalog is the one under test.
    from cockpit.sharpedge_paths import repo_root as _rr
    main_checkout = _rr().parent / "SharpEdge-System"
    prod = main_checkout / "data" / "alexandria" / "catalog.db"
    if prod.is_file() and _rr() == main_checkout:
        s = ax.stats()
        assert s["total"] >= 20
        assert s["by_class"].get("recipe", 0) >= 5
