"""v2.63.0: Stop Training stops every job of the experiment.

Two jobs can be live for one experiment: a scheduled retrain started by
``_retrain_queue_consumer`` (registered in ``_running_tasks``, run while
the consumer holds ``_training_lock``; for a lab experiment it is a
benchmark) and a UI benchmark from the training queue (registered in
``appstate._pipeline_tasks``, waiting on that lock). The stop callback
cancelled only one task, the scheduled one first. The lock was released
and passed to the benchmark the user had just stopped, which then ran.

``MLForecastLabApp._stop_training`` now cancels every live task before
awaiting any (so a task waiting on the lock is cancelled before the lock is
released), clears the running flag, publishes one ``pipeline_end`` and
returns whether it stopped anything. The scheduled side runs through the
real ``_retrain_queue_consumer``.

Defects the same review found, also pinned here:

- In the mirror order (the UI benchmark holds the lock, the scheduled
  retrain waits) the consumer had already taken the entry off the queue but
  registered it only once it held the lock, so Stop could not see it and
  the scheduled run started right after Stop. The consumer now records the
  entry it holds; Stop marks it stopped and the consumer skips it.
- Retrain (and the routes that retrain), tuning, Tune all and covariate
  analysis were started from the web UI and registered nowhere, so Stop
  left them running. It also set the experiment's one cooperative cancel
  flag, which belonged to whichever run had created it last: a neural
  retrain it left running died at its next epoch. These jobs are now
  registered per experiment and cancelled with the rest; each run's flag
  is tied to its task and set only when Stop cancels that task. A
  cancelled tuning or covariate analysis is marked failed, not left
  "running", and its executor thread stops at the next epoch.
- A cancelled scheduled retrain that had dropped the previous model
  (production model changed) left the experiment with no model until the
  next retrain; the v2.52.7 restore ran on failure only.

The final review added two more:

- A scheduled retrain of X still on ``_retrain_queue`` (queued behind
  another experiment's while the consumer was busy) was left there and
  started once the lock was free: for a lab experiment, a whole benchmark
  of the experiment just stopped. Stop now removes X's entries, every mode,
  keeping the others' order and marking each removed entry done; the
  retrain timer is not reset, so that period is skipped.
- Tuning's baseline fit ran on the event-loop thread, so no Stop was
  served until it ended. v2.62.0 runs it in the executor; pinned here that
  Stop is served mid-baseline, stops its thread through the run's cancel
  flag and leaves the tuning result failed.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import types
from unittest import mock

import httpx
import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.config import AppConfig, ExperimentCfg
from ml_forecast_lab.main import MLForecastLabApp
from ml_forecast_lab.models.base import ForecastModel
from ml_forecast_lab.models.registry import ModelRegistry
from ml_forecast_lab.training_events import TrainingEventBus
from ml_forecast_lab.web.app import AppState, CovariateAnalysisResult, TuningResult

NAME = "stop_all_jobs_exp"
OTHER = "stop_all_jobs_other"


def _exp(name: str = NAME) -> ExperimentCfg:
    return ExperimentCfg(
        name=name, target_entity=f"sensor.{name}", days_history=4,
        interval_minutes=30, models_enabled=["lightgbm"], future_periods=4,
        publish_prefix="mlfl_", publish_name=name, mode="lab",
    )


def _prod(name: str = NAME) -> ExperimentCfg:
    """A production experiment whose pinned model differs from the cached
    one in the tests that need a replacement retrain."""
    return ExperimentCfg(
        name=name, target_entity=f"sensor.{name}", days_history=4,
        interval_minutes=30, models_enabled=["lightgbm", "xgboost"],
        future_periods=4, publish_prefix="mlfl_", publish_name=name,
        mode="production", production_model="xgboost",
    )


def _make_app(with_web: bool = True):
    app = MLForecastLabApp()
    app.config = AppConfig(experiments=[_exp(), _exp(OTHER)], timezone="UTC")
    appstate = AppState() if with_web else None
    if with_web:
        app.web_app = types.SimpleNamespace(state=types.SimpleNamespace(appstate=appstate))
        app.web_app.state.appstate.stop_training_callback = app._stop_training
    return app, appstate


async def _turns(n: int = 20):
    """Let the loop run: a task handed the lock would start here."""
    for _ in range(n):
        await asyncio.sleep(0)


class _Scheduled:
    """Stand-in for ``_retrain_single`` of a lab experiment: its benchmark
    sets the running flag, then trains until cancelled. With ``flag`` it
    creates its cooperative cancel flag as the real runs do."""

    def __init__(self, app, appstate, flag: bool = False):
        self.app = app
        self.appstate = appstate
        self.flag = flag
        self.flags: dict = {}
        self.started: dict = {}
        self.cancelled: list = []
        self.event_set_at_cancel: list = []
        self.finished: list = []

    def started_event(self, name) -> asyncio.Event:
        return self.started.setdefault(name, asyncio.Event())

    async def run(self, exp_cfg):
        name = exp_cfg.name
        if self.flag:
            self.flags[name] = self.app._new_cancel_event(name)
        if self.appstate is not None:
            self.appstate.start_benchmark(name)
        self.started_event(name).set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            ev = self.flags.get(name)
            self.event_set_at_cancel.append(ev is not None and ev.is_set())
            self.cancelled.append(name)
            raise
        self.finished.append(name)


async def _start_scheduled(app, sched, name=NAME) -> asyncio.Task:
    """Run ``name`` through the real retrain consumer; return the consumer
    once the scheduled run holds the lock."""
    app._retrain_single = sched.run
    await app._retrain_queue.put(_exp(name))
    consumer = asyncio.create_task(app._retrain_queue_consumer())
    await asyncio.wait_for(sched.started_event(name).wait(), 2)
    assert app._training_lock.locked()
    assert not app._running_tasks[name].done()
    return consumer


class _Pipeline:
    """Stand-in for ``_process_training_queue`` → ``_run_pipeline`` →
    ``_benchmark_trigger``: the flag is set before the task starts, the
    body runs under the training lock, the flag clears in ``finally``."""

    def __init__(self, app, appstate):
        self.app = app
        self.appstate = appstate
        self.waiting = asyncio.Event()
        self.body_started: list = []
        self.body_finished: list = []

    def start(self, name=NAME) -> asyncio.Task:
        self.appstate.start_benchmark(name)

        async def _run_pipeline():
            try:
                self.waiting.set()
                async with self.app._training_lock:
                    self.body_started.append(name)
                    await asyncio.sleep(3600)
                    self.body_finished.append(name)
            finally:
                self.appstate.end_benchmark(name)

        task = asyncio.create_task(_run_pipeline())
        self.appstate._pipeline_tasks[name] = task
        task.add_done_callback(
            lambda t, n=name: self.appstate._pipeline_tasks.pop(n, None)
        )
        return task


def _pipeline_ends(name=NAME) -> int:
    return sum(
        1 for ev in TrainingEventBus.get_instance().get_history(name)
        if ev.event_type == "pipeline_end"
    )


def _stop_lines(caplog) -> list:
    return [r.getMessage() for r in caplog.records
            if "Cancelled training for" in r.getMessage()]


@pytest.fixture(autouse=True)
def _clean_bus():
    for n in (NAME, OTHER):
        TrainingEventBus.get_instance().clear_history(n)
    yield
    for n in (NAME, OTHER):
        TrainingEventBus.get_instance().clear_history(n)


class TestBothJobs:
    def test_scheduled_run_and_waiting_benchmark_are_both_stopped(self, caplog):
        async def scenario():
            app, appstate = _make_app()
            sched = _Scheduled(app, appstate)
            consumer = await _start_scheduled(app, sched)
            pipe = _Pipeline(app, appstate)
            pipe_task = pipe.start()
            await pipe.waiting.wait()
            await _turns()
            assert pipe.body_started == []  # queued on the lock
            sched_task = app._running_tasks[NAME]

            with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                stopped = await app._stop_training(NAME)
            await asyncio.wait_for(consumer, 2)
            await _turns()

            assert stopped is True
            assert sched_task.cancelled() and pipe_task.cancelled()
            assert sched.cancelled == [NAME] and sched.finished == []
            # The benchmark the user stopped never got the lock.
            assert pipe.body_started == []
            assert not appstate.is_benchmark_running(NAME)
            assert NAME not in app._running_tasks
            assert NAME not in appstate._pipeline_tasks
            assert not app._training_lock.locked()
            assert _pipeline_ends() == 1
            assert _stop_lines(caplog) == [
                f"Cancelled training for {NAME}: scheduled retrain and benchmark pipeline"
            ]

        asyncio.run(scenario())

    def test_the_lock_passes_to_the_next_experiment(self):
        """The stopped experiment's jobs are gone; a different experiment's
        benchmark waiting behind them still runs."""
        async def scenario():
            app, appstate = _make_app()
            sched = _Scheduled(app, appstate)
            consumer = await _start_scheduled(app, sched)
            mine = _Pipeline(app, appstate)
            mine_task = mine.start(NAME)
            await mine.waiting.wait()
            other = _Pipeline(app, appstate)
            other_task = other.start(OTHER)
            await other.waiting.wait()
            await _turns()

            assert await app._stop_training(NAME) is True
            await asyncio.wait_for(consumer, 2)
            await _turns()

            assert mine_task.cancelled() and mine.body_started == []
            assert other.body_started == [OTHER] and not other_task.done()
            assert appstate.is_benchmark_running(OTHER)
            other_task.cancel()
            await asyncio.gather(other_task, return_exceptions=True)

        asyncio.run(scenario())


class TestOneJob:
    def test_only_the_pipeline_task(self):
        async def scenario():
            app, appstate = _make_app()
            pipe = _Pipeline(app, appstate)
            task = pipe.start()
            await pipe.waiting.wait()
            await _turns()
            assert pipe.body_started == [NAME] and app._training_lock.locked()

            assert await app._stop_training(NAME) is True
            assert task.cancelled()
            assert pipe.body_finished == []
            assert not appstate.is_benchmark_running(NAME)
            assert NAME not in appstate._pipeline_tasks
            assert not app._training_lock.locked()
            assert _pipeline_ends() == 1

        asyncio.run(scenario())

    def test_only_the_scheduled_task(self):
        async def scenario():
            app, appstate = _make_app()
            sched = _Scheduled(app, appstate)
            consumer = await _start_scheduled(app, sched)
            task = app._running_tasks[NAME]

            assert await app._stop_training(NAME) is True
            await asyncio.wait_for(consumer, 2)
            assert task.cancelled()
            assert sched.cancelled == [NAME] and sched.finished == []
            assert not appstate.is_benchmark_running(NAME)
            assert NAME not in app._running_tasks
            assert not app._training_lock.locked()
            assert _pipeline_ends() == 1

        asyncio.run(scenario())

    def test_same_task_in_both_registries_is_stopped_once(self):
        async def scenario():
            app, appstate = _make_app()
            pipe = _Pipeline(app, appstate)
            task = pipe.start()
            app._running_tasks[NAME] = task
            await pipe.waiting.wait()
            await _turns()

            assert await app._stop_training(NAME) is True
            assert task.cancelled() and pipe.body_finished == []
            assert _pipeline_ends() == 1

        asyncio.run(scenario())

    def test_without_the_web_app(self):
        async def scenario():
            app, _ = _make_app(with_web=False)
            sched = _Scheduled(app, None)
            consumer = await _start_scheduled(app, sched)
            task = app._running_tasks[NAME]

            assert await app._stop_training(NAME) is True
            await asyncio.wait_for(consumer, 2)
            assert task.cancelled() and not app._training_lock.locked()

        asyncio.run(scenario())


class TestNothingToStop:
    def test_no_task_returns_false(self):
        async def scenario():
            app, appstate = _make_app()
            assert await app._stop_training(NAME) is False
            assert _pipeline_ends() == 0

        asyncio.run(scenario())

    def test_finished_tasks_are_not_stopped(self):
        async def scenario():
            app, appstate = _make_app()
            done = asyncio.create_task(asyncio.sleep(0))
            await done
            app._running_tasks[NAME] = done
            appstate._pipeline_tasks[NAME] = done
            assert await app._stop_training(NAME) is False
            assert _pipeline_ends() == 0

        asyncio.run(scenario())

    def test_without_the_web_app(self):
        async def scenario():
            app, _ = _make_app(with_web=False)
            assert await app._stop_training(NAME) is False

        asyncio.run(scenario())


# --- the scheduled retrain waiting on the lock (mirror order) -------------


async def _consumer_waiting(app, sched, name=NAME) -> asyncio.Task:
    """Queue ``name`` and start the real consumer while the lock is held:
    it takes the entry off the queue and waits on the lock."""
    app._retrain_single = sched.run
    await app._retrain_queue.put(_exp(name))
    consumer = asyncio.create_task(app._retrain_queue_consumer())
    await _turns()
    assert app._retrain_queue.empty() and not consumer.done()
    assert not sched.started_event(name).is_set()
    return consumer


async def _finish(app, consumer):
    for task in list(app._running_tasks.values()):
        task.cancel()
    await asyncio.wait_for(consumer, 2)


class TestWaitingScheduledRetrain:
    """The UI benchmark of X holds the lock and X's scheduled retrain waits
    behind it. The scheduler's guard checks ``_running_tasks`` only, which a
    UI benchmark is never in, so X's retrain timer does queue it."""

    def test_scheduled_run_waiting_behind_the_ui_benchmark_never_starts(self, caplog):
        async def scenario():
            app, appstate = _make_app()
            pipe = _Pipeline(app, appstate)
            pipe_task = pipe.start(NAME)
            await pipe.waiting.wait()
            await _turns()
            assert NAME not in app._running_tasks
            sched = _Scheduled(app, appstate)
            consumer = await _consumer_waiting(app, sched)

            with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                assert await app._stop_training(NAME) is True
                await _turns()
                try:
                    assert pipe_task.cancelled()
                    assert not sched.started_event(NAME).is_set(), (
                        "scheduled run of X started after Stop"
                    )
                finally:
                    await _finish(app, consumer)

            assert not appstate.is_benchmark_running(NAME)
            assert not app._training_lock.locked()
            assert app._retrain_waiting is None
            assert app._retrain_queue._unfinished_tasks == 0
            assert _pipeline_ends() == 1
            assert _stop_lines(caplog) == [
                f"Cancelled training for {NAME}: "
                f"benchmark pipeline and waiting scheduled retrain"
            ]
            assert any(
                r.levelno == logging.INFO
                and r.getMessage().startswith(f"Scheduled retrain for {NAME} skipped")
                for r in caplog.records
            )

        asyncio.run(scenario())

    def test_the_mark_does_not_reach_a_later_retrain(self):
        async def scenario():
            app, appstate = _make_app()
            pipe = _Pipeline(app, appstate)
            pipe.start(NAME)
            await pipe.waiting.wait()
            sched = _Scheduled(app, appstate)
            consumer = await _consumer_waiting(app, sched)
            assert await app._stop_training(NAME) is True
            await asyncio.wait_for(consumer, 2)
            assert not sched.started_event(NAME).is_set()

            # The next retrain period: nothing holds the lock, it runs.
            await app._retrain_queue.put(_exp(NAME))
            consumer = asyncio.create_task(app._retrain_queue_consumer())
            await asyncio.wait_for(sched.started_event(NAME).wait(), 2)
            assert not app._running_tasks[NAME].done()
            await _finish(app, consumer)

        asyncio.run(scenario())

    def test_waiting_behind_another_experiment_counts_as_stopped(self, caplog):
        """Stop on X with only X's waiting retrain: it is skipped and Stop
        reports it; the other experiment's benchmark is left running."""
        async def scenario():
            app, appstate = _make_app()
            theirs = _Pipeline(app, appstate)
            theirs_task = theirs.start(OTHER)
            await theirs.waiting.wait()
            sched = _Scheduled(app, appstate)
            consumer = await _consumer_waiting(app, sched)

            with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                assert await app._stop_training(NAME) is True
            assert _stop_lines(caplog) == [
                f"Cancelled training for {NAME}: waiting scheduled retrain"
            ]
            assert not theirs_task.done() and theirs.body_started == [OTHER]

            theirs_task.cancel()
            await asyncio.wait_for(consumer, 2)
            await _turns()
            assert not sched.started_event(NAME).is_set()
            # A second Stop finds nothing left to stop.
            assert await app._stop_training(NAME) is False

        asyncio.run(scenario())

    def test_a_stop_of_another_experiment_leaves_it_waiting(self):
        async def scenario():
            app, appstate = _make_app()
            theirs = _Pipeline(app, appstate)
            theirs_task = theirs.start(OTHER)
            await theirs.waiting.wait()
            sched = _Scheduled(app, appstate)
            consumer = await _consumer_waiting(app, sched)

            assert await app._stop_training(OTHER) is True
            assert theirs_task.cancelled()
            # The lock passed to NAME's scheduled run, which runs.
            await asyncio.wait_for(sched.started_event(NAME).wait(), 2)
            assert not app._running_tasks[NAME].done()
            await _finish(app, consumer)

        asyncio.run(scenario())


# --- a cancelled replacement retrain keeps the previous model -------------


class TestReplacementRetrain:
    """The real ``_retrain_single``: production model changed, so it drops
    the cached model before training the replacement."""

    @staticmethod
    async def _start(app, train):
        app._retrain_and_cache = train
        await app._retrain_queue.put(_prod(NAME))
        return asyncio.create_task(app._retrain_queue_consumer())

    def test_stop_keeps_the_previous_model(self, caplog):
        async def scenario():
            app, appstate = _make_app()
            prev = {"model_name": "lightgbm", "model": object()}
            app._cached_models[NAME] = prev
            started = asyncio.Event()

            async def _train(exp_cfg):
                assert NAME not in app._cached_models  # dropped first
                started.set()
                await asyncio.sleep(3600)

            consumer = await self._start(app, _train)
            await asyncio.wait_for(started.wait(), 2)
            pipe = _Pipeline(app, appstate)
            pipe.start()
            await pipe.waiting.wait()

            with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
                assert await app._stop_training(NAME) is True
                await asyncio.wait_for(consumer, 2)
            await _turns()

            assert app._cached_models.get(NAME) is prev, "no model left to forecast with"
            assert any(
                "Keeping the previous lightgbm" in r.getMessage()
                for r in caplog.records
            )
            assert not app._update_running

        asyncio.run(scenario())

    def test_a_finished_replacement_is_kept(self):
        async def scenario():
            app, _ = _make_app()
            app._cached_models[NAME] = {"model_name": "lightgbm"}
            new = {"model_name": "xgboost"}

            async def _train(exp_cfg):
                app._cached_models[NAME] = new

            consumer = await self._start(app, _train)
            await asyncio.wait_for(consumer, 2)
            assert app._cached_models[NAME] is new

        asyncio.run(scenario())


# --- cooperative cancel flags --------------------------------------------


class TestCooperativeCancel:
    def test_event_is_set_before_the_tasks_are_cancelled(self):
        async def scenario():
            app, appstate = _make_app()
            sched = _Scheduled(app, appstate, flag=True)
            consumer = await _start_scheduled(app, sched)
            pipe = _Pipeline(app, appstate)
            pipe.start()
            await pipe.waiting.wait()

            assert await app._stop_training(NAME) is True
            await asyncio.wait_for(consumer, 2)
            assert sched.flags[NAME].is_set()
            assert sched.event_set_at_cancel == [True]

        asyncio.run(scenario())

    def test_other_experiments_event_is_left_alone(self):
        async def scenario():
            app, appstate = _make_app()
            sched = _Scheduled(app, appstate, flag=True)
            consumer = await _start_scheduled(app, sched)
            theirs = _Pipeline(app, appstate)
            theirs_task = theirs.start(OTHER)
            await theirs.waiting.wait()
            ready = asyncio.Event()

            async def _their_run():
                # A run of OTHER's that creates its flag, as the real ones do.
                flag = app._new_cancel_event(OTHER)
                ready.set()
                await asyncio.sleep(3600)
                return flag

            their_run = asyncio.create_task(_their_run())
            app._running_tasks[OTHER] = their_run
            await ready.wait()
            their_flag = app._cancel_events[OTHER][-1][1]

            await app._stop_training(NAME)
            await asyncio.wait_for(consumer, 2)
            assert sched.flags[NAME].is_set() and not their_flag.is_set()
            assert not their_run.done() and not theirs_task.done()
            for t in (their_run, theirs_task):
                t.cancel()
            await asyncio.gather(their_run, theirs_task, return_exceptions=True)

        asyncio.run(scenario())

    def test_a_new_run_in_the_same_task_replaces_its_flag(self):
        async def scenario():
            app, _ = _make_app()
            first = app._new_cancel_event(NAME)
            second = app._new_cancel_event(NAME)
            assert app._cancel_events[NAME] == [(asyncio.current_task(), second)]
            assert first is not second

        asyncio.run(scenario())


# --- real start_web_server callbacks and routes ---------------------------


class _NoServer:
    def __init__(self, *a, **k):
        pass

    async def serve(self):
        return None


async def _noop(*a, **k):
    return None


async def _with_web(*experiments):
    """The app with the real start_web_server callbacks and routes; the
    HTTP server, config reloads and HA posts stubbed out."""
    app = MLForecastLabApp()
    app.config = AppConfig(experiments=list(experiments), timezone="UTC")
    app.history_db = None
    with mock.patch("uvicorn.Server", _NoServer):
        await app.start_web_server()
    app.load_config = _noop
    app._publish_benchmark_outcome = _noop
    app._publish_lifecycle_sensor = _noop
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app.web_app), base_url="http://t",
    )
    return app, app.web_app.state.appstate, client


async def _teardown(app, st, client):
    tasks = list(app._running_tasks.values()) + list(st._pipeline_tasks.values())
    for jobs in getattr(app, "_ui_jobs", {}).values():
        tasks += list(jobs)
    tasks += list(app._background_tasks) + list(st._background_tasks)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await client.aclose()


def _stub_benchmark(app, rec):
    async def _run_benchmark(exp_cfg):
        rec.setdefault("bench", []).append(exp_cfg.name)
        await asyncio.sleep(3600)
        return True
    app._run_benchmark = _run_benchmark


# A backend whose fit runs in the executor and reports epochs, so the tests
# can press Stop mid-fit and see whether the thread stops.

EPOCHS = 50


class _Epochs(ForecastModel):
    """A tabular backend that reports each of its ``EPOCHS`` epochs through
    ``epoch_callback``, as the real backends do. In an executor thread its
    fit first waits for ``release``, so a test can press Stop mid-fit."""

    entered: threading.Event = threading.Event()
    release: threading.Event = threading.Event()
    worker_epochs: list = []
    level = 0.0

    @property
    def name(self):
        return "epochs_stub"

    def get_params(self):
        return {"level": self.level}

    def set_params(self, **kw):
        self.level = kw.get("level", self.level)

    def save(self, path):
        with open(path, "wb") as fh:
            fh.write(b"stub")

    def load(self, path):
        pass

    def fit(self, X, y, **kw):
        cb = kw.get("epoch_callback")
        worker = threading.current_thread() is not threading.main_thread()
        n = 0
        try:
            if worker:
                type(self).entered.set()
                type(self).release.wait(10)
            for i in range(EPOCHS):
                self._emit_epoch(cb, model_name=self.name, epoch=i + 1,
                                 total_epochs=EPOCHS, train_loss=0.0, val_loss=0.0)
                n += 1
        finally:
            if worker:
                type(self).worker_epochs.append(n)
        self._mean = float(np.nanmean(y)) + self.level
        self._is_fitted = True
        return {}

    def predict(self, X):
        return np.full(len(X), self._mean, dtype=np.float32)


@pytest.fixture
def epochs_stub(tmp_path, monkeypatch):
    monkeypatch.setattr(
        MLForecastLabApp, "_cached_model_dir",
        staticmethod(lambda name: tmp_path / "models" / name),
    )
    _Epochs.entered = threading.Event()
    _Epochs.release = threading.Event()
    _Epochs.worker_epochs = []
    yield _Epochs
    _Epochs.release.set()


def _stub_exp(name: str = NAME, mode: str = "lab") -> ExperimentCfg:
    return ExperimentCfg(
        name=name, target_entity=f"sensor.{name}", days_history=10,
        interval_minutes=30, models_enabled=["epochs_stub"], future_periods=4,
        publish_prefix="mlfl_", publish_name=name, mode=mode,
        production_model="epochs_stub" if mode == "production" else None,
    )


async def _with_stub_model(model_cls, *experiments):
    """``_with_web`` with ``model_cls`` registered and ten days of a daily
    cycle as every experiment's history; forecasts are not published."""
    app, st, client = await _with_web(*(experiments or (_stub_exp(),)))
    app.model_registry = ModelRegistry()
    app.model_registry.register("epochs_stub", model_cls)
    idx = pd.date_range("2026-03-01", periods=10 * 48, freq="30min", tz="UTC")
    frame = pd.DataFrame({"y": 1.0 + np.sin(2 * np.pi * np.arange(len(idx)) / 48)}, index=idx)

    async def _fetch(exp_cfg, **kw):
        return frame.copy()
    app._fetch_and_preprocess = _fetch
    app._forecast_with_cached = _noop
    return app, st, client


async def _until(flag: threading.Event, timeout: float = 5.0):
    """Wait, letting the loop run, until an executor thread sets ``flag``."""
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not flag.is_set():
        assert loop.time() < end, "the fit never started"
        await asyncio.sleep(0.01)


async def _threads_done():
    """Wait for the executor threads to wind down."""
    await asyncio.get_running_loop().shutdown_default_executor()


async def _stop_mid_fit(app, model_cls, task):
    await _until(model_cls.entered)
    assert not task.done(), task
    assert await app._stop_training(NAME) is True
    assert task.cancelled()
    model_cls.release.set()
    await _threads_done()


class TestThroughTheRoutes:
    def test_mirror_order_scheduled_lab_run_does_not_start_after_stop(self):
        """Run Benchmark on X holds the lock; X's retrain timer fires and
        the consumer waits on the lock with X in hand; Stop Training."""
        async def scenario():
            app, st, client = await _with_web(_exp(NAME), _exp(OTHER))
            rec: dict = {}
            _stub_benchmark(app, rec)
            try:
                assert (await client.post(f"/experiment/{NAME}/run-benchmark")).status_code == 202
                await _turns()
                assert rec["bench"] == [NAME] and app._training_lock.locked()
                assert NAME not in app._running_tasks
                await app._retrain_queue.put(_exp(NAME))
                app._spawn(app._retrain_queue_consumer())
                await _turns()
                assert app._retrain_queue.empty()

                r = (await client.post(f"/experiment/{NAME}/stop-training")).json()
                await _turns(40)
                assert r == {"success": True}, r
                assert rec["bench"] == [NAME], (
                    f"benchmark of {NAME} started again right after Stop: {rec['bench']}"
                )
                assert not st.is_benchmark_running(NAME)
                assert not app._training_lock.locked()
            finally:
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_retrain_button_job_and_waiting_benchmark_are_both_stopped(
        self, epochs_stub, caplog,
    ):
        """Retrain (the real ``_retrain_and_cache``) is mid-fit holding the
        lock and a Run Benchmark of X waits: the card shows Stop Training.
        Stop stops the retrain too: the lock is free, the fit stops at its
        next epoch and the cached model is left as it was."""
        async def scenario():
            app, st, client = await _with_stub_model(
                epochs_stub, _stub_exp(NAME, "production"),
            )
            rec: dict = {}
            _stub_benchmark(app, rec)
            prev = {"model_name": "epochs_stub", "model": object()}
            app._cached_models[NAME] = prev
            try:
                assert (await client.post(f"/experiment/{NAME}/retrain")).json() == {"success": True}
                await _until(epochs_stub.entered)
                assert app._training_lock.locked()
                [retrain] = [
                    t for t in st._background_tasks
                    if "_retrain_trigger" in repr(t.get_coro())
                ]
                assert (await client.post(f"/experiment/{NAME}/run-benchmark")).status_code == 202
                await _turns()
                assert st.is_benchmark_running(NAME) and "bench" not in rec

                with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                    r = (await client.post(f"/experiment/{NAME}/stop-training")).json()
                await _turns()
                assert r == {"success": True}, r
                assert retrain.cancelled(), "the retrain was left running"
                assert not app._training_lock.locked()
                assert "bench" not in rec and not st.is_benchmark_running(NAME)
                epochs_stub.release.set()
                await _threads_done()
                assert epochs_stub.worker_epochs == [0]
                assert app._cached_models[NAME] is prev
                assert NAME not in app._ui_jobs
                assert _stop_lines(caplog) == [
                    f"Cancelled training for {NAME}: benchmark pipeline and retrain"
                ]
            finally:
                epochs_stub.release.set()
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_a_run_stop_does_not_track_is_not_aborted(self, epochs_stub):
        """A retrain of X in a task no registry holds (the legacy update
        cycles run like this) is mid-fit when Stop stops X's benchmark. Its
        cancel flag must stay clear: set, the fit died at its next epoch
        while the run it belonged to carried on."""
        async def scenario():
            app, st, client = await _with_stub_model(
                epochs_stub, _stub_exp(NAME, "production"),
            )
            rec: dict = {}
            _stub_benchmark(app, rec)
            run = asyncio.create_task(app._retrain_and_cache(_stub_exp(NAME, "production")))
            try:
                await _until(epochs_stub.entered)
                assert (await client.post(f"/experiment/{NAME}/run-benchmark")).status_code == 202
                await _turns()
                assert rec["bench"] == [NAME]

                r = (await client.post(f"/experiment/{NAME}/stop-training")).json()
                await _turns()
                assert r == {"success": True}, r
                assert not st.is_benchmark_running(NAME) and not run.done()
                epochs_stub.release.set()
                await asyncio.wait_for(run, 5)
                assert epochs_stub.worker_epochs == [EPOCHS]
                assert app._cached_models[NAME]["model_name"] == "epochs_stub"
            finally:
                epochs_stub.release.set()
                run.cancel()
                await asyncio.gather(run, return_exceptions=True)
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_tuning_is_stopped_and_can_run_again(self, caplog):
        async def scenario():
            app, st, client = await _with_web(_prod(NAME))
            runs: list = []

            async def _run_tuning(name, model_name, n_trials=30, strategy="tpe",
                                  param_schema=None):
                st.tuning_results[name] = TuningResult(
                    experiment_name=name, model_name=model_name,
                    timestamp="t", status="running",
                )
                runs.append(model_name)
                await asyncio.sleep(3600)
            app._run_tuning = _run_tuning
            body = {"model_name": "lightgbm", "n_trials": 3}
            try:
                assert (await client.post(f"/experiment/{NAME}/run-tuning", json=body)).status_code == 202
                await _turns()
                assert runs == ["lightgbm"] and app._training_lock.locked()

                with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                    assert await app._stop_training(NAME) is True
                tr = st.tuning_results[NAME]
                assert tr.status == "failed"
                assert tr.error_message == "Stopped with Stop Training"
                assert not app._training_lock.locked()
                assert _stop_lines(caplog) == [f"Cancelled training for {NAME}: tuning"]
                # Left "running", the route refused every later run (409).
                assert (await client.post(f"/experiment/{NAME}/run-tuning", json=body)).status_code == 202
                await _turns()
                assert runs == ["lightgbm", "lightgbm"]
            finally:
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_tuning_waiting_on_the_lock_leaves_the_last_result(self):
        """Cancelled before it made a result of its own: the previous
        result is not touched."""
        async def scenario():
            app, st, client = await _with_web(_prod(NAME))
            rec: dict = {}
            _stub_benchmark(app, rec)
            done = TuningResult(experiment_name=NAME, model_name="lightgbm",
                                timestamp="t", status="completed")
            st.tuning_results[NAME] = done
            ran: list = []

            async def _run_tuning(*a, **k):
                ran.append(a)
            app._run_tuning = _run_tuning
            try:
                assert (await client.post(f"/experiment/{NAME}/run-benchmark")).status_code == 202
                await _turns()
                body = {"model_name": "lightgbm"}
                assert (await client.post(f"/experiment/{NAME}/run-tuning", json=body)).status_code == 202
                await _turns()
                assert await app._stop_training(NAME) is True
                await _turns()
                assert ran == [] and st.tuning_results[NAME] is done
                assert done.status == "completed"
            finally:
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_tune_all_is_stopped(self, caplog):
        async def scenario():
            app, st, client = await _with_web(_prod(NAME))
            runs: list = []

            async def _run_tuning(name, model_name, n_trials=30, strategy="tpe",
                                  param_schema=None):
                st.tuning_results[name] = TuningResult(
                    experiment_name=name, model_name=model_name,
                    timestamp="t", status="running",
                )
                runs.append(model_name)
                await asyncio.sleep(3600)
            app._run_tuning = _run_tuning
            try:
                assert (await client.post(f"/experiment/{NAME}/run-tuning-all", json={})).status_code == 202
                await _turns()
                assert runs == ["lightgbm"]

                with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                    assert await app._stop_training(NAME) is True
                await _turns()
                # The sweep ends: the next model is never tuned.
                assert runs == ["lightgbm"]
                assert st.tuning_results[NAME].status == "failed"
                assert st.tune_all_results[NAME] == []
                assert not app._training_lock.locked()
                assert _stop_lines(caplog) == [f"Cancelled training for {NAME}: Tune all"]
            finally:
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_covariate_analysis_is_stopped_and_can_run_again(self, caplog):
        async def scenario():
            app, st, client = await _with_web(_prod(NAME))
            runs: list = []

            async def _run_cov(exp_cfg, selected_model="all"):
                st.covariate_analysis_results[exp_cfg.name] = CovariateAnalysisResult(
                    experiment_name=exp_cfg.name, timestamp="t", status="running",
                    baseline_label="All covariates", covariate_labels=[],
                    model_names=[], results={}, recommendations=[],
                )
                runs.append(selected_model)
                await asyncio.sleep(3600)
            app._run_covariate_analysis = _run_cov
            try:
                assert (await client.post(f"/experiment/{NAME}/run-covariate-analysis", json={})).status_code == 202
                await _turns()
                assert runs == ["all"]

                with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                    assert await app._stop_training(NAME) is True
                assert st.covariate_analysis_results[NAME].status == "failed"
                assert not app._training_lock.locked()
                assert _stop_lines(caplog) == [
                    f"Cancelled training for {NAME}: covariate analysis"
                ]
                assert (await client.post(f"/experiment/{NAME}/run-covariate-analysis", json={})).status_code == 202
                await _turns()
                assert runs == ["all", "all"]
            finally:
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_run_pipeline_covariate_step_is_marked_failed(self):
        """Run Pipeline awaits covariate analysis inside its own task,
        which Stop already cancelled; the result was left "running"."""
        async def scenario():
            app, st, client = await _with_web(_prod(NAME))

            async def _run_cov(exp_cfg, selected_model="all"):
                st.covariate_analysis_results[exp_cfg.name] = CovariateAnalysisResult(
                    experiment_name=exp_cfg.name, timestamp="t", status="running",
                    baseline_label="All covariates", covariate_labels=[],
                    model_names=[], results={}, recommendations=[],
                )
                await asyncio.sleep(3600)
            app._run_covariate_analysis = _run_cov
            try:
                r = await client.post(f"/experiment/{NAME}/run-pipeline",
                                      json={"steps": ["covariate_analysis"]})
                assert r.status_code == 202, r.text
                await _turns()
                assert st.covariate_analysis_results[NAME].status == "running"
                r = (await client.post(f"/experiment/{NAME}/stop-training")).json()
                assert r == {"success": True}, r
                assert st.covariate_analysis_results[NAME].status == "failed"
                assert not st.is_benchmark_running(NAME)
            finally:
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_another_experiments_jobs_are_untouched(self, epochs_stub):
        """Stop on X while X's tuning holds the lock and OTHER's Retrain
        (the real ``_retrain_and_cache``) waits: OTHER's retrain then gets
        the lock and trains to the end, its flag clear."""
        async def scenario():
            app, st, client = await _with_stub_model(
                epochs_stub, _stub_exp(NAME, "production"),
                _stub_exp(OTHER, "production"),
            )

            async def _run_tuning(name, *a, **k):
                st.tuning_results[name] = TuningResult(
                    experiment_name=name, model_name="lightgbm",
                    timestamp="t", status="running",
                )
                await asyncio.sleep(3600)
            app._run_tuning = _run_tuning
            try:
                body = {"model_name": "lightgbm"}
                assert (await client.post(f"/experiment/{NAME}/run-tuning", json=body)).status_code == 202
                await _turns()
                assert (await client.post(f"/experiment/{OTHER}/retrain")).json() == {"success": True}
                await _turns()
                assert not epochs_stub.entered.is_set()  # waiting on the lock
                [theirs] = [
                    t for t in st._background_tasks
                    if "_retrain_trigger" in repr(t.get_coro())
                ]

                assert await app._stop_training(NAME) is True
                assert st.tuning_results[NAME].status == "failed"
                await _until(epochs_stub.entered)
                assert not theirs.done()
                assert app._ui_jobs[OTHER] == {theirs: "retrain"}
                assert NAME not in app._ui_jobs
                epochs_stub.release.set()
                await asyncio.wait_for(theirs, 5)
                assert not theirs.cancelled()
                assert epochs_stub.worker_epochs == [EPOCHS]
                assert app._cached_models[OTHER]["model_name"] == "epochs_stub"
            finally:
                epochs_stub.release.set()
                await _teardown(app, st, client)

        asyncio.run(scenario())


# --- a scheduled retrain still on the retrain queue -----------------------


class TestQueuedScheduledRetrain:
    """X's retrain timer fired while the consumer was busy, so X's entry is
    still on ``_retrain_queue``, not yet taken. Left there, it started once
    the lock was free: for a lab experiment, a whole benchmark of the
    experiment the user had just stopped (final review, stop-0)."""

    def test_queued_lab_benchmark_does_not_run_after_stop(self, caplog):
        """The reviewer's probe, through the real routes, consumer and
        ``_retrain_single``: Run Benchmark on X holds the lock, the
        consumer holds OTHER's scheduled retrain waiting on it, and X's
        timer queues X behind OTHER. Then Stop Training on X."""
        async def scenario():
            app, st, client = await _with_web(_exp(NAME), _exp(OTHER))
            rec: dict = {}
            _stub_benchmark(app, rec)
            scheduled: list = []
            real_single = app._retrain_single

            async def _single(exp_cfg):
                scheduled.append(exp_cfg.name)
                if exp_cfg.name == OTHER:
                    return None
                return await real_single(exp_cfg)
            app._retrain_single = _single
            due = pd.Timestamp("2026-12-25 18:00", tz="UTC").to_pydatetime()
            app._next_retrain_per_exp[NAME] = due
            try:
                assert (await client.post(f"/experiment/{NAME}/run-benchmark")).status_code == 202
                await _turns()
                assert rec["bench"] == [NAME] and app._training_lock.locked()
                await app._retrain_queue.put(_exp(OTHER))
                app._spawn(app._retrain_queue_consumer())
                await _turns()
                assert app._retrain_waiting["name"] == OTHER
                assert NAME not in app._running_tasks
                await app._retrain_queue.put(_exp(NAME))   # X's timer fires

                with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                    r = (await client.post(f"/experiment/{NAME}/stop-training")).json()
                    await _turns(80)
                assert r == {"success": True}, r
                assert rec["bench"] == [NAME], (
                    f"a benchmark of {NAME} started after Stop: {rec['bench']}"
                )
                # OTHER's retrain, ahead of it, still ran; the queue drained.
                assert scheduled == [OTHER]
                assert app._retrain_queue.empty()
                assert app._retrain_queue._unfinished_tasks == 0
                assert not app._retrain_consumer_running
                assert not st.is_benchmark_running(NAME)
                assert not app._training_lock.locked()
                # The timer is not reset: this retrain period is skipped.
                assert app._next_retrain_per_exp[NAME] is due
                assert _stop_lines(caplog) == [
                    f"Cancelled training for {NAME}: "
                    f"benchmark pipeline and queued scheduled retrain"
                ]
            finally:
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_only_its_entries_are_removed_in_order(self, caplog):
        """Every mode; the other entries keep their order and each removed
        entry is marked done once, so the queue still joins."""
        async def scenario():
            app, _ = _make_app()
            third = "stop_all_jobs_third"
            for cfg in (_exp(OTHER), _prod(NAME), _exp(third), _exp(NAME)):
                await app._retrain_queue.put(cfg)

            with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                assert await app._stop_training(NAME) is True
            assert [c.name for c in app._retrain_queue._queue] == [OTHER, third]
            assert app._retrain_queue._unfinished_tasks == 2
            assert _stop_lines(caplog) == [
                f"Cancelled training for {NAME}: queued scheduled retrain (2)"
            ]
            # Nothing of NAME's left: a second Stop finds nothing to stop.
            assert await app._stop_training(NAME) is False
            assert app._retrain_queue._unfinished_tasks == 2

            ran: list = []

            async def _single(exp_cfg):
                ran.append(exp_cfg.name)
            app._retrain_single = _single
            consumer = asyncio.create_task(app._retrain_queue_consumer())
            await asyncio.wait_for(app._retrain_queue.join(), 2)
            await asyncio.wait_for(consumer, 2)
            assert ran == [OTHER, third]

        asyncio.run(scenario())


class TestJobRegistry:
    def test_a_finished_job_removes_only_itself(self, caplog):
        async def scenario():
            app, _ = _make_app()
            release = asyncio.Event()

            async def _job(wait):
                app._track_ui_job(NAME, "retrain")
                if wait:
                    await asyncio.sleep(3600)
                else:
                    await release.wait()

            first = asyncio.create_task(_job(False))
            second = asyncio.create_task(_job(True))
            third = asyncio.create_task(_job(True))
            await _turns()
            assert set(app._ui_jobs[NAME]) == {first, second, third}
            release.set()
            await first
            await _turns()
            assert set(app._ui_jobs[NAME]) == {second, third}

            with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                assert await app._stop_training(NAME) is True
            await _turns()
            assert second.cancelled() and third.cancelled()
            assert NAME not in app._ui_jobs
            assert _stop_lines(caplog) == [f"Cancelled training for {NAME}: retrain (2)"]

        asyncio.run(scenario())


# --- the executor thread stops too (real _run_tuning / covariate analysis) -


class TestExecutorThread:
    def test_a_stopped_tuning_study_starts_no_further_trial(self, epochs_stub):
        async def scenario():
            app, st, client = await _with_stub_model(epochs_stub)
            schema = {"level": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0}}
            try:
                task = st.spawn(st.tuning_callback(NAME, "epochs_stub", 4, "random", schema))
                await _stop_mid_fit(app, epochs_stub, task)
                # One trial was under way: it stopped at its first epoch,
                # and no other trial ran outside the training lock.
                assert epochs_stub.worker_epochs == [0]
                tr = st.tuning_results[NAME]
                assert tr.status == "failed" and tr.trials == []
            finally:
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_stop_during_the_baseline_fit_stops_it(self, epochs_stub, caplog):
        """Tuning's default-parameter (baseline) fit ran on the event-loop
        thread before v2.62.0, so no Stop (nor any other request) was
        served until it ended (final review, stop-2). It now runs in the
        executor, and the run's cancel flag exists before it, so Stop is
        served mid-fit and reaches the baseline's thread too."""
        on_loop: list = []

        class _Baseline(epochs_stub):
            def fit(self, X, y, **kw):
                on_loop.append(threading.current_thread() is threading.main_thread())
                return super().fit(X, y, **kw)

        async def scenario():
            app, st, client = await _with_stub_model(_Baseline)
            schema = {"level": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.0}}
            try:
                with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
                    task = st.spawn(st.tuning_callback(NAME, "epochs_stub", 4, "random", schema))
                    # Stop returns while the baseline's thread is still held.
                    await _stop_mid_fit(app, epochs_stub, task)
                # The one fit was the baseline, in a worker thread, and it
                # stopped at its first epoch; no trial started.
                assert on_loop == [False]
                assert epochs_stub.worker_epochs == [0]
                assert not any("starting: params=" in r.getMessage() for r in caplog.records)
                tr = st.tuning_results[NAME]
                assert tr.status == "failed"
                assert tr.error_message == "Stopped with Stop Training"
                assert tr.default_objective is None and tr.trials == []
                assert not app._training_lock.locked()
            finally:
                await _teardown(app, st, client)

        asyncio.run(scenario())

    def test_a_stopped_covariate_analysis_cell_stops_its_fit(self, epochs_stub):
        async def scenario():
            app, st, client = await _with_stub_model(epochs_stub)
            try:
                task = st.spawn(st.covariate_analysis_callback(NAME, "all"))
                await _stop_mid_fit(app, epochs_stub, task)
                assert epochs_stub.worker_epochs == [0]
                ca = st.covariate_analysis_results[NAME]
                assert ca.status == "failed" and ca.completed_runs == 0
            finally:
                await _teardown(app, st, client)

        asyncio.run(scenario())


def test_registered_as_the_stop_callback():
    """Source contract: start_web_server wires the method, not a closure."""
    import inspect
    src = inspect.getsource(MLForecastLabApp.start_web_server)
    assert "stop_training_callback = self._stop_training" in src
    assert "_stop_training_trigger" not in src


def test_ui_jobs_register_themselves():
    """Source contract: each callback the routes spawn registers its task
    before it waits on anything, so Stop Training reaches it."""
    import inspect
    src = inspect.getsource(MLForecastLabApp.start_web_server)
    for label in ("covariate analysis", "tuning", "Tune all", "retrain"):
        assert f'self._track_ui_job(experiment_name, "{label}")' in src
