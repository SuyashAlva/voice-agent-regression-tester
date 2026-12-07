"""Static HTML report: one file next to the run's audio."""
import re
from pathlib import Path

import jinja2
from markupsafe import Markup, escape


def highlight(text: str, patterns: list[str]) -> Markup:
    """Escape text and wrap matches of the given regexes in <mark>."""
    if not patterns:
        return escape(text)
    parts, i = [], 0
    for m in re.finditer("|".join(f"(?:{p})" for p in patterns), text, re.I):
        parts += [escape(text[i:m.start()]), Markup("<mark>") + escape(m.group(0)) + Markup("</mark>")]
        i = m.end()
    return Markup("").join(parts + [escape(text[i:])])


def render(path, meta, summary, calls, regressions, baseline=None):
    for c in calls:
        broken = [k["pattern"] for k in c["checks"] if k.get("pattern") and k["passed"] is False]
        for t in c["turns"]:
            t["html"] = highlight(t["text"], broken if t["role"] == "agent" else [])
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(Path(__file__).parent), autoescape=True)
    html = env.get_template("report.html").render(meta=meta, s=summary, calls=calls,
                                                  regressions=regressions, baseline=baseline)
    Path(path).write_text(html)
