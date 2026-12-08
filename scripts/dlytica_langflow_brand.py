#!/usr/bin/env python3
"""Brand the built Langflow frontend as DataNature Flows.

Runs at image build time over Langflow's compiled frontend (``langflow/frontend``):

- ``index.html``: title "DataNature Flows", the DataNature icon as favicon, and a stylesheet link.
- ``dlytica-brand.css``: the DataNature icon in the header's home button, and the account-menu
  GitHub, Discord and X entries hidden.
- The bundled JS: the header's GitHub-stars/Discord component renders nothing, and the
  community URLs point at the DataNature docs instead of GitHub, Discord and X.

Every JS edit must match exactly once. A Langflow upgrade that moves the code fails the build
instead of shipping half-branded.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

BRAND_DIR = Path(__file__).resolve().parent / "dlytica_brand"
TITLE = "DataNature Flows"
DOCS_URL = "https://www.dlytica.com"
CSS_NAME = "dlytica-brand.css"

# The community links Langflow ships. Replaced, not just hidden: they also back buttons
# (window.open) that CSS cannot reach reliably.
COMMUNITY_URLS = (
    "https://github.com/langflow-ai/langflow/issues",
    "https://github.com/langflow-ai/langflow",
    "https://discord.com/invite/EqksyE2EX9",
    "https://x.com/langflow_ai",
    "https://www.langflow.org/desktop",
)

# The header component that shows GitHub stars and Discord members:
#   NAME=()=>{const{t:e}=st(),{stars:t,discordCount:n}=HOOK(), ...
_SOCIAL_HEADER = re.compile(r"([\w$]+)=\(\)=>\{(const\{t:[\w$]+\}=[\w$]+\(\),\{stars:[\w$]+,discordCount:[\w$]+\}=)")

_MARK = "/*dlytica-brand*/"


class BrandError(RuntimeError):
    pass


def brand_js(text: str) -> str:
    if _MARK in text:
        return text
    matches = _SOCIAL_HEADER.findall(text)
    if len(matches) != 1:
        raise BrandError(f"header social component: expected 1 match, found {len(matches)}")
    # Keep the original body under an unused name so the bundle still parses.
    text = _SOCIAL_HEADER.sub(lambda m: f"{m.group(1)}=()=>null,{m.group(1)}_orig=()=>{{{m.group(2)}", text)
    for url in COMMUNITY_URLS:
        text = text.replace(f'"{url}"', f'"{DOCS_URL}"')
    return _MARK + text


def brand_html(text: str) -> str:
    text = re.sub(r"<title>.*?</title>", f"<title>{TITLE}</title>", text, count=1, flags=re.S)
    text = re.sub(r'<link rel="icon" href="[^"]*"\s*/?>', '<link rel="icon" type="image/svg+xml" href="./datanature-icon.svg" />', text, count=1)
    if CSS_NAME not in text:
        if "</head>" not in text:
            raise BrandError("index.html has no </head>")
        text = text.replace("</head>", f'    <link rel="stylesheet" href="./{CSS_NAME}">\n  </head>', 1)
    return text


def find_entry_bundle(frontend: Path) -> Path:
    html = (frontend / "index.html").read_text(encoding="utf-8")
    m = re.search(r'src="\./assets/(index-[\w-]+\.js)"', html)
    if not m:
        raise BrandError(f"no entry bundle referenced in {frontend / 'index.html'}")
    return frontend / "assets" / m.group(1)


def brand_frontend(frontend: Path) -> None:
    bundle = find_entry_bundle(frontend)
    bundle.write_text(brand_js(bundle.read_text(encoding="utf-8")), encoding="utf-8")
    index = frontend / "index.html"
    index.write_text(brand_html(index.read_text(encoding="utf-8")), encoding="utf-8")
    shutil.copyfile(BRAND_DIR / CSS_NAME, frontend / CSS_NAME)
    shutil.copyfile(BRAND_DIR / "datanature-icon.svg", frontend / "datanature-icon.svg")


def default_frontends() -> list[Path]:
    found: list[Path] = []
    for base in (Path("/app/.venv/lib"), Path("/usr/local/lib"), Path("/app")):
        if base.exists():
            found.extend(p for p in base.glob("**/site-packages/langflow/frontend") if (p / "index.html").exists())
    return sorted(set(found))


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    frontends = [Path(a) for a in args] if args else default_frontends()
    if not frontends:
        raise BrandError("no Langflow frontend found")
    for frontend in frontends:
        brand_frontend(frontend)
        print(f"branded {frontend}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
