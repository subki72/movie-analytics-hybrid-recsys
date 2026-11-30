"""CLI tests for health verification, offline demo, query mode, and serve entrypoint."""

from __future__ import annotations

import json

import pytest

from main import main


def test_cli_health_flag_outputs_json(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `--health` outputs valid JSON readiness status and exits with 0."""
    # Arrange & Act
    exit_code = main(["--health"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    # Assert
    assert exit_code == 0
    assert payload["status"] == "ok"
    assert payload["catalog_source"] == "builtin"
    assert payload["catalog_size"] == 30


def test_cli_demo_flag_outputs_eda_and_samples(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `--demo` runs offline and produces EDA summary plus sample recommendations."""
    # Arrange & Act
    exit_code = main(["--demo", "--top-k", "3"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    # Assert
    assert exit_code == 0
    assert payload["eda_summary"]["total_movies"] == 30
    assert len(payload["sample_recommendations"]["Toy Story (user_id=1)"]) == 3
    assert len(payload["sample_recommendations"]["Inception (cold_start)"]) == 3


def test_cli_title_query_and_invalid_title_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `--title` returns recommendations for known titles and exit 1 for unknown ones."""
    # Arrange & Act
    ok_code = main(["--title", "Inception", "--top-k", "2", "--alpha", "0.7"])
    ok_out = json.loads(capsys.readouterr().out)

    err_code = main(["--title", "NonExistentFilm999"])
    err_out = capsys.readouterr().err

    # Assert
    assert ok_code == 0
    assert len(ok_out["recommendations"]) == 2
    assert err_code == 1
    assert "Error:" in err_out


def test_cli_serve_invokes_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--serve` passes host and port arguments to uvicorn.run."""
    # Arrange
    recorded: dict[str, object] = {}

    def _fake_uvicorn_run(app_target: str, host: str, port: int, reload: bool) -> None:
        recorded["app"] = app_target
        recorded["host"] = host
        recorded["port"] = port
        recorded["reload"] = reload

    monkeypatch.setattr("uvicorn.run", _fake_uvicorn_run)

    # Act
    exit_code = main(["--serve", "--host", "127.0.0.1", "--port", "9001"])

    # Assert
    assert exit_code == 0
    assert recorded == {
        "app": "movie_recsys.api:app",
        "host": "127.0.0.1",
        "port": 9001,
        "reload": False,
    }
