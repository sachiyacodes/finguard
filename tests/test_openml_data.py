"""Tests for the OpenML 1597 loader and scripts. A local web server stands in for openml.org."""

import gzip
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest

from finguard import openml_data
from finguard.openml_data import DataError, download, load_openml_1597, synthetic_transactions

ROOT = Path(__file__).resolve().parents[1]


def make_arff(n: int = 3000) -> bytes:
    df = synthetic_transactions(n=n).drop(columns="is_fraud")
    header = "% synthetic test file\n@RELATION creditcard\n\n"
    header += "".join(f"@ATTRIBUTE {c} REAL\n" for c in df.columns if c != "Class")
    header += "@ATTRIBUTE Class {'0','1'}\n\n@DATA\n"
    df["Class"] = "'" + df["Class"] + "'"
    return (header + df.to_csv(index=False, header=False, lineterminator="\n")).encode()


@pytest.fixture
def serve():
    """serve(body, ...) returns the URL of a local server that answers every request that way."""
    servers = []

    def start(body: bytes, status: int = 200, compress: bool = False, claim: int | None = None) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                payload = gzip.compress(body) if compress else body
                self.send_response(status)
                if compress:
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(claim or len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/creditcard.arff"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")


@pytest.mark.parametrize("compress", [False, True])
def test_missing_file_is_downloaded_once_with_time_kept(serve, tmp_path, monkeypatch, compress):
    cache = tmp_path / "cache" / "creditcard.arff.gz"
    url = serve(make_arff(500), compress=compress)
    monkeypatch.setattr(openml_data, "default_cache_path", lambda: cache)
    monkeypatch.setattr(openml_data, "download", lambda dest: download(dest, url))
    df = load_openml_1597()
    original = synthetic_transactions(n=500)
    assert np.allclose(df["Time"], original["Time"])
    assert df["is_fraud"].tolist() == original["is_fraud"].tolist()
    assert [p.name for p in cache.parent.iterdir()] == [cache.name]

    monkeypatch.setattr(openml_data, "download", lambda dest: pytest.fail("downloaded twice"))
    assert len(load_openml_1597()) == 500


@pytest.mark.parametrize(
    "answer",
    [
        {"body": b"blocked", "status": 403},
        {"body": b"<html>Service unavailable</html>"},
        {"body": make_arff(50), "claim": 10_000_000},
    ],
    ids=["http-error", "web-page", "cut-off"],
)
def test_failed_download_explains_and_leaves_nothing_behind(serve, tmp_path, answer):
    dest = tmp_path / "creditcard.arff.gz"
    with pytest.raises(DataError, match="--data PATH") as err:
        download(dest, serve(**answer))
    assert "--demo" in str(err.value)
    assert list(tmp_path.iterdir()) == []


def test_data_option_reads_plain_arff_and_csv(tmp_path):
    arff = tmp_path / "my copy.arff"
    arff.write_bytes(make_arff(200))
    csv = tmp_path / "creditcard.csv"
    synthetic_transactions(n=200).drop(columns="is_fraud").to_csv(csv, index=False)
    a, c = load_openml_1597(arff), load_openml_1597(csv)
    assert np.allclose(a["Time"], c["Time"])
    assert a["is_fraud"].tolist() == c["is_fraud"].tolist()


def test_bad_data_path_and_bad_file_are_explained(tmp_path):
    with pytest.raises(DataError, match="No file at"):
        load_openml_1597(tmp_path / "missing.arff")
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(DataError, match="missing column.*Class, Time"):
        load_openml_1597(bad)


def run_script(name: str, cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args],
                          cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize(
    ("script", "report"),
    [("run_openml_1597.py", "openml_1597_report.json"), ("run_openml_1597_v2.py", "openml_1597_report_v2.json")],
)
def test_scripts_create_the_data_folder(tmp_path, script, report):
    arff = tmp_path / "creditcard.arff"
    arff.write_bytes(make_arff())
    result = run_script(script, tmp_path, "--data", str(arff))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "data" / report).is_file()


def test_demo_needs_no_data_and_is_labelled_synthetic(tmp_path):
    result = run_script("run_openml_1597_v2.py", tmp_path, "--demo")
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("SYNTHETIC DEMO")
    assert [p.name for p in (tmp_path / "data").iterdir()] == ["demo_report_synthetic.json"]
    report = json.loads((tmp_path / "data" / "demo_report_synthetic.json").read_text(encoding="utf-8"))
    assert report["synthetic"] is True
    assert "SYNTHETIC" in report["note"]


def test_script_prints_help_not_a_traceback_when_the_file_is_missing(tmp_path):
    result = run_script("run_openml_1597_v2.py", tmp_path, "--data", "nope.arff")
    assert result.returncode != 0
    assert "--demo" in result.stderr
    assert "Traceback" not in result.stderr
