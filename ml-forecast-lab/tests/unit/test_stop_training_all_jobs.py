"""v2.60.0: Stop Training stops every job of the experiment.

Two jobs can be live for one experiment: a scheduled retrain started by
``_retrain_queue_consumer`` (registered in ``_running_tasks``, run while
the consumer holds ``_training_lock``; for a lab experiment it is a
benchmark) and a UI benchmark from the training queue (registered in
``appstate._pipeline_tasks``, waiting on that lock). The stop callback
cancelled only one task, the scheduled one first. The lock was released
and passed to the benchmark the user had just stopped, which then ran.

``MLForecastLabApp._stop_training`` now sets the cooperative cancel event,
cancels every live task before awaiting any (so a task waiting on the lock
is cancelled before the lock is released), clears the running flag,
publishes one ``pipeline_end`` and returns whether it cancelled anything.
The scheduled side runs through the real ``_retrain_queue_consumer``.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import types

import pytest

from ml_forecast_lab.config import AppConfig, ExperimentCfg
from ml_forecast_lab.main import MLForecastLabApp
from ml_forecast_lab.training_events import TrainingEventBus
from ml_forecast_lab.web.app import AppState

NAME = "stop_all_jobs_exp"
OTHER = "stop_all_jobs_other"


def _exp(name: str = NAME) -> ExperimentCfg:
    return ExperimentCfg(
        name=name, target_entity=f"sensor.{name}", days_history=4,
        interval_minutes=30, models_enabled=["lightgbm"], future_periods=4,
        publish_prefix="mlfl_", publish_name=name, mode="lab",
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
    sets the running flag, then trains until cancelled."""

    def __init__(self, app, appstate):
        self.app = app
        self.appstate = appstate
        self.started: dict = {}
        self.cancelled: list = []
        self.event_set_at_cancel: list = []
        self.finished: list = []

    def started_event(self, name) -> asyncio.Event:
        return self.started.setdefault(name, asyncio.Event())

    async def run(self, exp_cfg):
        name = exp_cfg.name
        if self.appstate is not None:
            self.appstate.start_benchmark(name)
        self.started_event(name).set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            ev = self.app._cancel_events.get(name)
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
            msgs = [r.getMessage() for r in caplog.records
                    if "Cancelled training for" in r.getMessage()]
            assert msgs == [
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


class TestCooperativeCancel:
    def test_event_is_set_with_no_task(self):
        async def scenario():
            app, _ = _make_app()
            ev = threading.Event()
            app._cancel_events[NAME] = ev
            assert await app._stop_training(NAME) is False
            assert ev.is_set()

        asyncio.run(scenario())

    def test_event_is_set_before_the_tasks_are_cancelled(self):
        async def scenario():
            app, appstate = _make_app()
            sched = _Scheduled(app, appstate)
            consumer = await _start_scheduled(app, sched)
            ev = threading.Event()
            app._cancel_events[NAME] = ev
            pipe = _Pipeline(app, appstate)
            pipe.start()
            await pipe.waiting.wait()

            assert await app._stop_training(NAME) is True
            await asyncio.wait_for(consumer, 2)
            assert ev.is_set()
            assert sched.event_set_at_cancel == [True]

        asyncio.run(scenario())

    def test_other_experiments_event_is_left_alone(self):
        async def scenario():
            app, _ = _make_app()
            mine, theirs = threading.Event(), threading.Event()
            app._cancel_events[NAME] = mine
            app._cancel_events[OTHER] = theirs
            await app._stop_training(NAME)
            assert mine.is_set() and not theirs.is_set()

        asyncio.run(scenario())


def test_registered_as_the_stop_callback():
    """Source contract: start_web_server wires the method, not a closure."""
    import inspect
    src = inspect.getsource(MLForecastLabApp.start_web_server)
    assert "stop_training_callback = self._stop_training" in src
    assert "_stop_training_trigger" not in src
