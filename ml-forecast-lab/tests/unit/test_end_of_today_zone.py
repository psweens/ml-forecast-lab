"""Where the end-of-today total ends its day (v2.65.0).

Defect up to v2.64.0, pinned end to end in
``test_audit_totals_and_accuracy.py``: the total of a daily-reset counter
ran to midnight in the app's ``timezone`` setting, which ships as UTC. The
counter resets at Home Assistant's midnight, so with the setting left alone
the day was cut hours early or late anywhere far from Greenwich, and nothing
said so, although the app reads Home Assistant's zone at start.

Pinned here:

- with the setting at UTC and Home Assistant in another zone, that zone is
  used for the total, and one warning at start names it;
- a setting that was made is kept, as is UTC where Home Assistant is on UTC
  all year;
- with ``load_subtract`` the day stays on the setting, because today's use
  after subtraction is kept by the setting's day.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import ml_forecast_lab.main as main_module
from ml_forecast_lab.config import AppConfig
from ml_forecast_lab.main import MLForecastLabApp
from tests.unit.test_audit_totals_and_accuracy import (
    _Clock, _StubHA, _app, _exp, _steady_level,
)


def _zone_app(setting, ha_zone):
    app = MLForecastLabApp()
    app.config = AppConfig(**({"timezone": setting} if setting else {}))
    app.web_app = SimpleNamespace(
        state=SimpleNamespace(appstate=SimpleNamespace(ha_time_zone=ha_zone)),
    )
    return app


class TestWhichZone:
    @pytest.mark.parametrize("ha_zone", [
        "Australia/Sydney", "America/Los_Angeles", "Europe/London", "Asia/Kolkata",
    ])
    def test_setting_left_at_utc_follows_home_assistant(self, ha_zone):
        assert _zone_app(None, ha_zone)._ha_zone_for_unset_timezone() == ha_zone
        assert _zone_app("UTC", ha_zone)._ha_zone_for_unset_timezone() == ha_zone

    def test_a_setting_that_was_made_is_kept(self):
        app = _zone_app("Europe/Paris", "Australia/Sydney")
        assert app._ha_zone_for_unset_timezone() is None

    @pytest.mark.parametrize("ha_zone", ["UTC", "Etc/UTC", "Atlantic/Reykjavik"])
    def test_home_assistant_on_utc_all_year(self, ha_zone):
        assert _zone_app(None, ha_zone)._ha_zone_for_unset_timezone() is None

    @pytest.mark.parametrize("ha_zone", [None, "", "Mars/Olympus_Mons"])
    def test_zone_unknown_or_unreadable(self, ha_zone):
        assert _zone_app(None, ha_zone)._ha_zone_for_unset_timezone() is None

    def test_before_the_web_server_has_started(self):
        app = MLForecastLabApp()
        app.config = AppConfig()
        assert app._ha_zone_for_unset_timezone() is None


class TestWarningAtStart:
    @staticmethod
    def _start(monkeypatch, caplog, setting, ha_zone):
        clock = _Clock(main_module.datetime(
            2026, 11, 9, 19, 0, tzinfo=main_module.timezone.utc,
        )).install(monkeypatch)
        ha = _StubHA(clock, _steady_level(ha_zone), time_zone=ha_zone)
        app = _app(_exp(source_is_cumulative=True, reset_daily=True), ha, tz=setting)

        async def _served(self, sockets=None):
            return None

        monkeypatch.setattr(main_module.uvicorn.Server, "serve", _served)
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            asyncio.run(app.start_web_server())
        return [
            r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING and "timezone" in r.getMessage()
        ]

    def test_names_the_zone_and_the_setting(self, monkeypatch, caplog):
        warnings = self._start(monkeypatch, caplog, None, "Australia/Sydney")
        assert len(warnings) == 1
        assert "timezone: Australia/Sydney" in warnings[0]
        assert "mlfl.yaml" in warnings[0]

    def test_silent_when_the_setting_was_made(self, monkeypatch, caplog):
        assert self._start(
            monkeypatch, caplog, "Australia/Sydney", "Australia/Sydney",
        ) == []

    def test_silent_when_home_assistant_is_on_utc(self, monkeypatch, caplog):
        assert self._start(monkeypatch, caplog, None, "UTC") == []


def test_load_subtract_keeps_the_settings_day():
    """Source contract: the seed of a ``load_subtract`` total is today's use
    by the setting's day, so the day it runs to is not moved."""
    source = (
        Path(__file__).resolve().parents[2] / "ml_forecast_lab" / "main.py"
    ).read_text()
    assert (
        'if not getattr(exp_cfg, "load_subtract", None):\n'
        '                    tz_name = self._ha_zone_for_unset_timezone() or tz_name'
    ) in source
