"""scripts/package_models.py on a stand-in runs directory (a few fake runs; the real RUNS lists
are swapped out): a refused build leaves no archive under the release name."""

from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("package_models",
                                               ROOT / "scripts/package_models.py")
pm = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pm
_spec.loader.exec_module(pm)


def fake_run(runs: Path, name: str, files) -> None:
    for f in files:
        p = runs / name / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"{name}/{f}".encode())


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """runs/ with two finished runs, one stopped run, no planners, clones or shared dirs."""
    monkeypatch.setattr(pm, "RUNS", ["a_seed0", "b_seed0"])
    monkeypatch.setattr(pm, "STOPPED", ["c_seed0"])
    for k in ("PLANNERS", "CLONES", "SHARED"):
        monkeypatch.setattr(pm, k, [])
    d = tmp_path / "runs"
    for r in ("a_seed0", "b_seed0"):
        fake_run(d, r, ["metadata.yaml", "config.yaml", "final_model.zip",
                        "eval/evaluations.npz"])
    fake_run(d, "c_seed0", ["config.yaml", "eval/evaluations.npz"])
    return d


def argv(runs: Path, out: Path) -> list[str]:
    return ["--tag", "v4.2", "--runs-dir", str(runs), "--out-dir", str(out)]


def test_a_build_writes_the_archive_under_its_name_and_nothing_else(runs, tmp_path, capsys):
    out = tmp_path / "dist"
    pm.main(argv(runs, out))
    assert sorted(p.name for p in out.iterdir()) == ["polypanda-models-v4.2.tar.gz"]
    assert "wrote" in capsys.readouterr().out
    with tarfile.open(out / "polypanda-models-v4.2.tar.gz") as t:
        man = json.loads(t.extractfile("runs/MANIFEST.json").read())
        names = t.getnames()
    assert man["tag"] == "v4.2" and len(man["files"]) == 10
    assert "runs/a_seed0/final_model.zip" in names and "runs/c_seed0/config.yaml" in names


@pytest.mark.parametrize("why, gap", [("missing or unfinished run", "b_seed0/metadata.yaml"),
                                      ("no validation history", "c_seed0/eval/evaluations.npz")])
def test_a_refused_build_leaves_no_archive(runs, tmp_path, why, gap):
    """A run missing: exit non-zero, and no file, partial or not, in --out-dir (the release
    rehearsal of 2026-12-19, D3: a 237 MB partial archive was left under the release name)."""
    (runs / gap).unlink()
    out = tmp_path / "dist"
    with pytest.raises(SystemExit, match=why):
        pm.main(argv(runs, out))
    assert list(out.iterdir()) == []


def test_a_refused_build_keeps_an_earlier_archive(runs, tmp_path):
    """An archive already there (an earlier, complete build) is neither replaced nor truncated
    by a refused build."""
    out = tmp_path / "dist"
    pm.main(argv(runs, out))
    arc = out / "polypanda-models-v4.2.tar.gz"
    before = arc.read_bytes()
    (runs / "b_seed0/metadata.yaml").unlink()
    with pytest.raises(SystemExit):
        pm.main(argv(runs, out))
    assert sorted(p.name for p in out.iterdir()) == [arc.name] and arc.read_bytes() == before
