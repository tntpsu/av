"""The reviewed snapshot must travel with its browser view and evidence."""
import re

import pytest

from tools import capability_dashboard as dashboard


def test_dashboard_is_in_sync_and_covers_the_roadmap():
    dashboard.build(check=True)
    markup = (dashboard.DOCS/"capability_dashboard.html").read_text()
    roadmap = (dashboard.DOCS/"capability_roadmap.md").read_text()
    expected = re.findall(r"^\| (B\d+) \|", roadmap, re.M)
    assert len(expected) >= 12
    assert set(expected) == set(re.findall(r"<small>(B\d+) · Driving</small>", markup))
    assert "http" not in markup.split("<script>")[1].split("</script>")[0]


@pytest.mark.parametrize("href", ["../unknown.md", "https://example.org/a.md", "../../README.md"])
def test_dashboard_requires_local_docs(href):
    with pytest.raises(ValueError):
        dashboard.source(f"[Evidence]({href})")
