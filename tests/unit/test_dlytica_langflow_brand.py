"""DataNature branding of Langflow's compiled frontend."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path("scripts/dlytica_langflow_brand.py")

BUNDLE = (
    'const eFe="https://github.com/langflow-ai/langflow",Jje="https://discord.com/invite/EqksyE2EX9",'
    'YYr="https://x.com/langflow_ai",b6n="https://docs.langflow.org";'
    "const n$i=()=>{const{t:e}=st(),{stars:t,discordCount:n}=BYn();return t},k=1;"
)

INDEX = """<!doctype html><html><head>
<link rel="icon" href="./favicon.ico" />
<title>Langflow</title>
<script type="module" crossorigin src="./assets/index-ABC_1.js"></script>
</head><body></body></html>"""


def _load():
    spec = importlib.util.spec_from_file_location("dlytica_langflow_brand", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_js_hides_social_header_and_replaces_community_links():
    brand = _load()
    out = brand.brand_js(BUNDLE)
    assert "n$i=()=>null,n$i_orig=()=>{const{t:e}=st(),{stars:t,discordCount:n}=BYn()" in out
    assert "github.com/langflow-ai" not in out
    assert "discord.com" not in out and "x.com/langflow_ai" not in out
    assert '"https://docs.langflow.org"' in out  # product docs stay
    assert brand.brand_js(out) == out


def test_js_refuses_an_unrecognised_bundle():
    brand = _load()
    with pytest.raises(brand.BrandError):
        brand.brand_js('const eFe="https://github.com/langflow-ai/langflow";')


def test_html_title_icon_and_stylesheet(tmp_path):
    brand = _load()
    out = brand.brand_html(INDEX)
    assert "<title>DataNature Flows</title>" in out
    assert 'href="./datanature-icon.svg"' in out and "favicon.ico" not in out
    assert out.count("dlytica-brand.css") == 1
    assert brand.brand_html(out) == out


def test_brand_frontend_end_to_end(tmp_path):
    brand = _load()
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text(INDEX)
    (tmp_path / "assets" / "index-ABC_1.js").write_text(BUNDLE)
    brand.brand_frontend(tmp_path)
    assert (tmp_path / "dlytica-brand.css").exists()
    assert (tmp_path / "datanature-icon.svg").exists()
    assert "n$i=()=>null" in (tmp_path / "assets" / "index-ABC_1.js").read_text()
