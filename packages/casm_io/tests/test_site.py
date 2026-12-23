import pytest

from casm_io import site


@pytest.fixture
def site_toml(tmp_path, monkeypatch):
    path = tmp_path / "site.toml"
    path.write_text('vis_dir = "/srv/vis"\nhosts = ["a", "b"]\n')
    monkeypatch.setenv("CASM_SITE_CONFIG", str(path))
    monkeypatch.delenv("CASM_VIS_DIR", raising=False)
    site._read.cache_clear()
    yield path
    site._read.cache_clear()


def test_override_wins(site_toml, monkeypatch):
    monkeypatch.setenv("CASM_VIS_DIR", "/from/env")
    assert site.site_value("vis_dir", override="/from/option") == "/from/option"


def test_environment_beats_file(site_toml, monkeypatch):
    monkeypatch.setenv("CASM_VIS_DIR", "/from/env")
    assert site.site_path("vis_dir") == site.Path("/from/env")


def test_file_value_keeps_its_type(site_toml):
    assert site.site_path("vis_dir") == site.Path("/srv/vis")
    assert site.site_value("hosts") == ["a", "b"]


def test_missing_value_says_how_to_set_it(site_toml):
    with pytest.raises(site.SiteValueMissing, match="CASM_BEAM_DIR"):
        site.site_value("beam_dir")


def test_no_site_file_is_not_an_error_until_a_value_is_needed(tmp_path, monkeypatch):
    monkeypatch.setenv("CASM_SITE_CONFIG", str(tmp_path / "absent.toml"))
    site._read.cache_clear()
    assert site.site_value("vis_dir", override="/x") == "/x"
    with pytest.raises(site.SiteValueMissing):
        site.site_value("vis_dir")
