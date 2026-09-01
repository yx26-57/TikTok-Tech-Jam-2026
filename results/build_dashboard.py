"""Inline dashboard_data.json into dashboard.html -> dashboard_built.html.

Kept as a build step (rather than fetching the JSON at runtime) because a
published artifact is a single self-contained page: it cannot fetch a
sibling file. Re-run build_dashboard_data.py first, then this.

Usage: python3 results/build_dashboard.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

data = json.loads((HERE / "dashboard_data.json").read_text())
tpl = (HERE / "dashboard.html").read_text()

# The payload sits inside <script type="application/json">, so the only
# sequence that can break out of it is a literal "</script>". Escaping the
# forward slash keeps the JSON byte-identical to the parser while making
# that sequence impossible.
payload = json.dumps(data, separators=(",", ":"), default=float).replace("</", "<\\/")

out = tpl.replace("__DATA__", payload)
dest = HERE / "dashboard_built.html"
dest.write_text(out)

n_runs = len(data["runs"])
n_iters = sum(len(r["iterations"]) for r in data["runs"])
print(f"wrote {dest}  ({len(out)/1024:.0f} KB, {n_runs} runs, {n_iters} iterations)")
