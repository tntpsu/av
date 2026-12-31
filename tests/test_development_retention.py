import os
from pathlib import Path
import pytest
from tools.nightly import development_retention as r


def pair(folder, age=15):
    folder.mkdir()
    fixed, mirror = folder/"kept", folder/"mirror"
    for p in (fixed, mirror):
        p.write_bytes(b"same file")
        os.utime(p, (1, 1))
    return fixed, mirror, age*r.DAY+1


@pytest.mark.parametrize("fault", ["distinct", "source_link", "mirror_link", "young", "preview", "absent", "valid"])
def test_mirror_guards(tmp_path, fault):
    fixed, mirror, now = pair(tmp_path.resolve()/"test", 3 if fault=="young" else 15)
    if fault=="distinct":
        mirror.write_bytes(b"different")
        os.utime(mirror,(1,1))
    if fault=="absent":
        fixed.unlink()
    if fault.endswith("link"):
        p = fixed if fault.startswith("source") else mirror
        other=p.with_suffix(".original")
        p.rename(other)
        p.symlink_to(other)
    before=mirror.read_bytes()
    size = r.relink(mirror, fixed, apply=fault!="preview",now=now)
    assert size == (len(before) if fault in {"valid","preview"} else 0)
    assert mirror.read_bytes()==before
    assert mirror.is_symlink()==(fault in {"valid","mirror_link"})
    if fault=="valid":
        assert mirror.samefile(fixed)
        assert r.relink(mirror,fixed,apply=True,now=now)==0


def test_only_old_successful_duplicate_outside_newest_three(tmp_path, monkeypatch):
    root=tmp_path.resolve()
    rows={}
    for i in range(6):
        work=root/f"unity-{i}"
        raw, extra, _ = pair(work)
        extra.rename(work/"rear_origin-bridge.log")
        side=work/"av_bridge.log"
        side.write_bytes(b"same file")
        os.utime(side,(1,1))
        rows[work]=[(("rear_origin","awake","world","domain"), i+1, work, work, raw, r.sha(raw))]
    def test_rows(work, caps):
        if work.name=="unity-0":
            raise ValueError("ungraded")
        return rows[work]
    monkeypatch.setattr(r,"candidates",test_rows)
    (root/"unity-1"/"kept").write_bytes(b"changed")
    res=r.maintain(root,root,apply=True,now=90*r.DAY)
    assert res["protected_studies"]==1
    assert [p.name for p in rows if (p/"rear_origin-bridge.log").is_symlink()]==["unity-2"]


def test_missing_or_untrusted_results_fail_closed(tmp_path):
    root=tmp_path.resolve()
    study=root/"unity-missing"
    study.mkdir()
    (study/"pair-timing.json").write_text('{"passed":true}')
    mirror=study/"rear_origin-bridge.log"
    mirror.write_text("keep")
    res=r.maintain(root,root,apply=True)
    assert res["protected_studies"]==1
    assert res["workspace_mirrors"]==[]
    assert mirror.read_text()=="keep"
