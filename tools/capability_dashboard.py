"""Refresh the standalone dashboard from the reviewed Markdown evidence register."""
import argparse
from html import escape
from pathlib import Path
import re

DOCS = Path(__file__).resolve().parents[1]/"docs"/"agent"
START, END = "<!-- generated start -->", "<!-- generated end -->"


def source(value):
    match = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", value)
    if not match:
        raise ValueError(f"Expected an evidence link in {value}")
    label, href = match.groups()
    target = (DOCS/href.split("#")[0]).resolve()
    if not target.is_relative_to(DOCS.parent) or not target.is_file() or target.suffix != ".md":
        raise ValueError(f"Missing local evidence {href}")
    return f'<a href="{escape(href)}">{escape(label)} <span aria-hidden="true">↗</span></a>'


def table(section, columns):
    lines = [line for line in section.splitlines() if line.startswith("|")]
    for line in lines[2:]:
        values = [v.strip() for v in line.strip("|").split("|")]
        if len(values) != columns or not all(values):
            raise ValueError(f"Invalid dashboard row {line}")
        yield *map(escape, values[:-1]), source(values[-1])


def render(markdown):
    intro, focus, measures, register = markdown.split("\n## ")
    date = escape(intro.splitlines()[2])
    title, goal, status, scope = map(escape, focus.strip().split("\n\n"))
    rows = list(table(register, 7))
    signals = list(table(measures, 5))
    keys = [row[0] for row in rows]
    if (len(signals) != 3 or len(set(keys)) != len(keys)
            or not all(f"B{i:02}" in keys for i in range(1, 13))):
        raise ValueError("Missing signals, duplicate IDs or incomplete driving roadmap")
    yield f'<header><strong><i aria-hidden="true"></i> AV / Engineering</strong><span>{date}</span></header>'
    yield '<h1>Capability dashboard</h1>'
    yield f'<section class="focus"><div><small>Driving priority</small><h2>{title}</h2>'
    yield f'<p>{goal}</p><p>{status}</p></div></section><p class="scope">{scope}</p>'
    yield '<h2>Research signals</h2><section class="signals">'
    for measure, before, after, detail, link in signals:
        yield f'<article><h3>{measure}</h3><div class="metric">{before} → <b>{after}</b></div>'
        yield f'<p>{detail}</p>{link}</article>'
    yield '</section><section class="controls"><h2>Capability register</h2>'
    yield '<div role="group" aria-label="Filter by area">'
    for area in ["All"]+list(dict.fromkeys(row[1] for row in rows)):
        pressed = "true" if area == "All" else "false"
        yield f'<button aria-pressed="{pressed}">{area}</button>'
    yield '</div><input type="search" placeholder="Search capabilities" aria-label="Search capabilities"></section>'
    yield f'<p id="count" aria-live="polite">{len(rows)} capabilities</p>'
    yield '<table aria-label="Capability register"><thead><tr><th>Capability</th><th>Status</th>'
    yield '<th>Evidence and limits</th><th>Next step</th></tr></thead><tbody>'
    for key, area, name, state, proof, step, link in rows:
        yield f'<tr data-area="{area}"><th scope="row"><small>{key} · {area}</small>{name}</th>'
        yield f'<td><span class="badge">{state}</span></td><td>{proof}<br>{link}</td>'
        yield f'<td><strong>Next step</strong>{step}</td></tr>'
    yield '</tbody></table>'


def build(check=False):
    output = DOCS/"capability_dashboard.html"
    current = output.read_text(encoding="utf-8")
    start, tail = current.split(START)
    _, end = tail.split(END)
    body = "\n".join(render((DOCS/"capability_dashboard.md").read_text(encoding="utf-8")))
    result = f"{start}{START}\n{body}\n{END}{end}"
    if result != current:
        if check:
            raise ValueError("Refresh with python -m tools.capability_dashboard")
        output.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    build(parser.parse_args().check)
