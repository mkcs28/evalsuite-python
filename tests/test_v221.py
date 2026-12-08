"""2.2.1: metric documentation from data, JSON lines with or without orjson, CLI file errors."""

import builtins
import json

import pytest

import evalsuite as es
from evalsuite.cli.main import main
from evalsuite.core import registry
from evalsuite.core.export import json_lines

TEXT = '{"id": 1, "x": 0.1}\n\n{"id": 2, "x": NaN}\n{"id": 3, "big": 123456789012345678901234567890}\n'


def test_json_lines_with_and_without_orjson(monkeypatch):
    expected = [json.loads(line) for line in TEXT.splitlines() if line.strip()]
    got = json_lines(TEXT)
    assert repr(got) == repr(expected)
    real_import = builtins.__import__

    def no_orjson(name, *a, **k):
        if name == "orjson":
            raise ImportError
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_orjson)
    assert repr(json_lines(TEXT)) == repr(expected)


def test_metric_documentation_comes_from_the_catalogue():
    info = es.metric_info("classification.f1")
    doc = registry._docs()["classification.f1"]
    assert (info.name, info.definition, info.formula) == (doc["name"], doc["definition"], doc["formula"])
    assert len(registry._docs()) == len(es.list_metrics())
    with pytest.raises(KeyError):
        registry.metric("classification")(lambda: None)  # no catalogue entry for '<lambda>'


def test_cli_reports_missing_files_without_a_traceback(capsys, tmp_path):
    assert main(["leaderboard", str(tmp_path / "missing.jsonl")]) == 2
    err = capsys.readouterr().err
    assert "No such file" in err and "Traceback" not in err
