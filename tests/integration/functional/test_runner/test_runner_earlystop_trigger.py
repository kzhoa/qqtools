"""
Test cases for early stopping trigger timing in train_runner
"""

import argparse
import logging
import tempfile

import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.runner.runner_utils.best_model import BestModelTracker
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.earlystop import EarlyStopper
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

from .conftest import SimpleModel, SimpleTask


@pytest.mark.parametrize("key", ["best_model_state_dict", "earlystop_state_dict"])
def test_null_tracker_rejected_before_model_restore(tmp_path, key):
    model = nn.Linear(1, 1, bias=False)
    path = tmp_path / "null_tracker.pt"
    torch.save(
        {
            "model_state_dict": {"weight": torch.ones_like(model.weight)},
            "optimizer_state_dict": None,
            "scheduler_state_dict": None,
            "optim_runtime_kind": "bound",
            "qqtools_version": "1.6.0",
            "global_step": 0,
            "state": {"epoch": 0, "global_step": 0, "batch_idx_in_epoch": 0},
            key: None,
        },
        path,
    )
    with torch.no_grad():
        model.weight.fill_(99)
    with pytest.raises(ValueError, match=f"'{key}' must be a mapping"):
        CheckpointManager(str(tmp_path)).load(
            str(path),
            torch.device("cpu"),
            model,
            SimpleTask(),
            best_model_tracker=BestModelTracker(),
            early_stopper=EarlyStopper(),
        )
    assert model.weight.item() == 99


class DummyTask(SimpleTask):
    """A task that produces a fixed validation metric sequence for early stop simulation."""

    def __init__(self, val_metric_seq, num_samples=50, num_features=10):
        super().__init__(num_samples=num_samples, num_features=num_features)
        self._val_metric_seq = val_metric_seq
        self._eval_count = 0

    def post_metrics_to_value(self, result):
        # 根据当前 epoch 返回对应的 val_metric_seq 值，避免提前停滞
        epoch = getattr(self, "_last_epoch", 0)
        # 尝试从 result 或 RunningState 获取当前 epoch
        if "epoch" in result:
            epoch = result["epoch"]
        elif hasattr(self, "state") and hasattr(self.state, "epoch"):
            epoch = self.state.epoch
        # 取序列值
        if epoch < len(self._val_metric_seq):
            val = self._val_metric_seq[epoch]
        else:
            val = self._val_metric_seq[-1]
        self._last_epoch = epoch + 1
        return val


class TestEarlyStopTrigger:
    def setup_method(self):
        """Create a temporary directory before each test."""
        self.tmpdir = tempfile.TemporaryDirectory()

    def teardown_method(self, method):
        """Cleanup logging and the temporary directory after each test."""
        # Shutdown logging BEFORE cleaning up the temp dir
        logging.shutdown()
        self.tmpdir.cleanup()

    @staticmethod
    def _make_args():
        return argparse.Namespace(
            device=torch.device("cpu"),
            rank=0,
            distributed=False,
            runner=argparse.Namespace(
                checkpoint={},
                early_stop={},
                log_granularity=["eval"],
            ),
            ckp_file=None,
            init_file=None,
            render_type="plain",
        )

    def test_trigger_on_patience(self):
        """Should trigger early stop when metric doesn't improve for patience steps."""
        # Simulate val_metric: [1.0, 0.9, 0.9, 0.9, 0.9] (patience=2, mode=min)
        val_metric_seq = [1.0, 0.9, 0.9, 0.9, 0.9]
        tmpdir = self.tmpdir.name
        args = self._make_args()
        args.runner.early_stop = {
            "target": "val_metric",
            "patience": 2,
            "mode": "min",
            "min_delta": 0.0,
        }
        model = SimpleModel(input_dim=10)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        task = DummyTask(val_metric_seq)
        result = train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            args=args,
            max_epochs=10,
            eval_interval=1,
            save_dir=tmpdir,
        )
        assert result["early_stopped"] is True
        # Should stop after patience epochs without improvement
        assert result["final_epoch"] <= 5

    def test_no_trigger_if_improving(self):
        """Should not trigger early stop if metric keeps improving."""
        val_metric_seq = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        max_epochs = len(val_metric_seq)
        patience = max_epochs + 1
        tmpdir = self.tmpdir.name
        args = self._make_args()
        args.runner.early_stop = {
            "target": "val_metric",
            "patience": patience,
            "mode": "min",
            "min_delta": 0.0,
        }
        model = SimpleModel(input_dim=10)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        task = DummyTask(val_metric_seq)
        result = train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            args=args,
            max_epochs=max_epochs,
            eval_interval=1,
            save_dir=tmpdir,
        )
        assert result["early_stopped"] is False
        assert result["final_epoch"] == max_epochs

    def test_trigger_with_min_delta(self):
        """Should trigger early stop only if improvement < min_delta."""
        val_metric_seq = [1.0, 0.95, 0.94, 0.93, 0.92]
        tmpdir = self.tmpdir.name
        args = self._make_args()
        args.runner.early_stop = {
            "target": "val_metric",
            "patience": 2,
            "mode": "min",
            "min_delta": 0.05,
        }
        model = SimpleModel(input_dim=10)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        task = DummyTask(val_metric_seq)
        result = train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            args=args,
            max_epochs=10,
            eval_interval=1,
            save_dir=tmpdir,
        )
        assert result["early_stopped"] is True
        assert result["final_epoch"] <= 5

    def test_trigger_max_mode(self):
        """Should trigger early stop in max mode when metric doesn't increase."""
        val_metric_seq = [0.5, 0.6, 0.6, 0.6, 0.6]
        tmpdir = self.tmpdir.name
        args = self._make_args()
        args.runner.early_stop = {
            "target": "val_metric",
            "patience": 2,
            "mode": "max",
            "min_delta": 0.0,
        }
        model = SimpleModel(input_dim=10)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        task = DummyTask(val_metric_seq)
        result = train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            args=args,
            max_epochs=10,
            eval_interval=1,
            save_dir=tmpdir,
        )
        assert result["early_stopped"] is True
        assert result["final_epoch"] <= 5

    def test_trigger_custom_target(self):
        """Should trigger early stop on custom metric target."""

        class CustomTask(DummyTask):
            def post_metrics_to_value(self, result):
                # Use train_metric sequence for early stop
                if self._eval_count < len(self._val_metric_seq):
                    val = self._val_metric_seq[self._eval_count]
                else:
                    val = self._val_metric_seq[-1]
                self._eval_count += 1
                result["train_metric"] = val
                return val

        train_metric_seq = [0.5, 0.6, 0.6, 0.6, 0.6]
        tmpdir = self.tmpdir.name
        args = self._make_args()
        args.runner.early_stop = {
            "target": "train_metric",
            "patience": 2,
            "mode": "max",
            "min_delta": 0.0,
        }
        model = SimpleModel(input_dim=10)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        task = CustomTask(train_metric_seq)
        result = train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            args=args,
            max_epochs=10,
            eval_interval=1,
            save_dir=tmpdir,
        )
        assert result["early_stopped"] is True
        assert result["final_epoch"] <= 5

    def test_earlystop_patience_zero(self):
        """Test early stopping with patience=0 should raise ValueError."""
        val_metric_seq = [1.0, 1.0, 1.0]
        tmpdir = self.tmpdir.name
        args = self._make_args()
        args.runner.early_stop = {
            "target": "val_metric",
            "patience": 0,
            "mode": "min",
            "min_delta": 0.0,
        }
        model = SimpleModel(input_dim=10)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        task = DummyTask(val_metric_seq)
        with pytest.raises(ValueError, match="Patience for val_metric must be positive integer"):
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=args,
                max_epochs=5,
                eval_interval=1,
                save_dir=tmpdir,
            )

    def test_earlystop_negative_min_delta_raises_error(self):
        """Test early stopping with min_delta < 0 should raise a ValueError."""
        val_metric_seq = [1.0, 0.99, 0.98, 0.97]
        tmpdir = self.tmpdir.name
        args = self._make_args()
        args.runner.early_stop = {
            "target": "val_metric",
            "patience": 2,
            "mode": "min",
            "min_delta": -0.1,
        }
        model = SimpleModel(input_dim=10)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        task = DummyTask(val_metric_seq)

        with pytest.raises(ValueError, match="Delta must be non-negative"):
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=args,
                max_epochs=4,
                eval_interval=1,
                save_dir=tmpdir,
            )

    def test_validation_metric_none_skips_control_consumers(self):
        """An unavailable stage score skips control updates without aborting training."""

        class NoneMetricTask(DummyTask):
            def post_metrics_to_value(self, result):
                return None

        tmpdir = self.tmpdir.name
        args = self._make_args()
        args.runner.early_stop = {
            "target": "val_metric",
            "patience": 2,
            "mode": "min",
            "min_delta": 0.0,
        }
        model = SimpleModel(input_dim=10)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        task = NoneMetricTask([None] * 5)
        result = train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            args=args,
            max_epochs=5,
            eval_interval=1,
            save_dir=tmpdir,
        )
        assert result["early_stopped"] is False
        assert result["final_epoch"] == 5

    def test_earlystop_metric_missing(self):
        """Test early stopping when metric is missing from eval_results should not trigger early stop."""

        class MissingMetricTask(DummyTask):
            def post_metrics_to_value(self, result):
                return 0.5

        tmpdir = self.tmpdir.name
        args = self._make_args()
        args.runner.early_stop = {
            "target": "not_exist_metric",
            "patience": 2,
            "mode": "min",
            "min_delta": 0.0,
        }
        model = SimpleModel(input_dim=10)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        task = MissingMetricTask([0.5] * 5)
        with pytest.raises(ValueError, match="Unsupported score target"):
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=args,
                max_epochs=5,
                eval_interval=1,
                save_dir=tmpdir,
            )

    def test_earlystop_resume_count(self):
        """Test early stopping counter continuity across a real checkpoint resume."""
        from pathlib import Path

        from qqtools.plugins.qpipeline.types import Stage

        class StageAwareSequenceTask(SimpleTask):
            def __init__(self, val_seq):
                super().__init__(num_samples=50, num_features=10)
                self._val_seq = list(val_seq)
                self._val_calls = 0

            def post_metrics_to_value(self, result, *, stage: Stage):
                if stage is Stage.VAL:
                    idx = min(self._val_calls, len(self._val_seq) - 1)
                    self._val_calls += 1
                    return self._val_seq[idx]
                return 0.5

            def state_dict(self):
                return {"val_calls": self._val_calls}

            def load_state_dict(self, d):
                self._val_calls = int(d["val_calls"])

        # Epochs 0..3 val scores: 1.0 (best), 0.9 (best), 0.9 (counter=1), 0.9 (counter=2 -> stop at epoch 3 -> final_epoch=4)
        val_metric_seq = [1.0, 0.9, 0.9, 0.9, 0.9]
        root = Path(self.tmpdir.name)

        # Uninterrupted reference run
        ref_args = self._make_args()
        ref_args.runner.early_stop = {"target": "val_metric", "patience": 2, "mode": "min", "min_delta": 0.0}
        ref_model = SimpleModel(input_dim=10)
        ref_result = train_runner(
            model=ref_model,
            task=StageAwareSequenceTask(val_metric_seq),
            loss_fn=nn.MSELoss(),
            optimizer=optim.Adam(ref_model.parameters(), lr=0.001),
            args=ref_args,
            max_epochs=6,
            eval_interval=1,
            save_dir=str(root / "ref"),
        )
        assert ref_result["early_stopped"] is True
        assert ref_result["final_epoch"] == 4

        # Interrupted run stops at epoch 3 (after epoch 2 -> counter=1 saved in regular checkpoint epoch2_step*.pt)
        part1_dir = root / "part1"
        args1 = self._make_args()
        args1.runner.checkpoint = {
            "target": "val_metric",
            "mode": "min",
            "min_delta": 0.0,
            "regular_latest_only": False,
        }
        args1.runner.early_stop = {"target": "val_metric", "patience": 2, "mode": "min", "min_delta": 0.0}
        model1 = SimpleModel(input_dim=10)
        result1 = train_runner(
            model=model1,
            task=StageAwareSequenceTask(val_metric_seq),
            loss_fn=nn.MSELoss(),
            optimizer=optim.Adam(model1.parameters(), lr=0.001),
            args=args1,
            max_epochs=3,
            eval_interval=1,
            save_interval=1,
            save_dir=str(part1_dir),
        )
        assert result1["early_stopped"] is False
        assert result1["final_epoch"] == 3

        regular_ckps = sorted(part1_dir.glob("epoch2_step*.pt"))
        assert len(regular_ckps) == 1
        saved = torch.load(regular_ckps[0], map_location="cpu", weights_only=True)
        assert saved["earlystop_state_dict"]["counters"] == {"val_metric": 1}

        # Resumed run from actual checkpoint with fresh model, optimizer, and task triggers stop on next epoch
        args2 = self._make_args()
        args2.ckp_file = str(regular_ckps[0])
        args2.runner.checkpoint = {
            "target": "val_metric",
            "mode": "min",
            "min_delta": 0.0,
            "regular_latest_only": False,
        }
        args2.runner.early_stop = {"target": "val_metric", "patience": 2, "mode": "min", "min_delta": 0.0}
        model2 = SimpleModel(input_dim=10)
        result2 = train_runner(
            model=model2,
            task=StageAwareSequenceTask(val_metric_seq),
            loss_fn=nn.MSELoss(),
            optimizer=optim.Adam(model2.parameters(), lr=0.001),
            args=args2,
            max_epochs=6,
            eval_interval=1,
            save_interval=1,
            save_dir=str(part1_dir),
        )
        assert result2["early_stopped"] is True
        assert result2["final_epoch"] == ref_result["final_epoch"] == 4

        # Mismatched checkpoint target/mode/min_delta on resume fails fast before mutating state
        for bad_ckp_cfg in (
            {"target": "test_metric", "mode": "min", "min_delta": 0.0},
            {"target": "val_metric", "mode": "max", "min_delta": 0.0},
            {"target": "val_metric", "mode": "min", "min_delta": 0.1},
        ):
            bad_args = self._make_args()
            bad_args.ckp_file = str(regular_ckps[0])
            bad_args.runner.checkpoint = bad_ckp_cfg
            bad_args.runner.early_stop = {"target": "val_metric", "patience": 2, "mode": "min", "min_delta": 0.0}
            bad_model = SimpleModel(input_dim=10)
            with pytest.raises(ValueError, match="best-model policy mismatch on resume"):
                train_runner(
                    model=bad_model,
                    task=StageAwareSequenceTask(val_metric_seq),
                    loss_fn=nn.MSELoss(),
                    optimizer=optim.Adam(bad_model.parameters(), lr=0.001),
                    args=bad_args,
                    max_epochs=6,
                    eval_interval=1,
                    save_dir=str(part1_dir),
                )

        # Mismatched early-stop target on resume fails fast instead of crashing with KeyError later
        bad_es_args = self._make_args()
        bad_es_args.ckp_file = str(regular_ckps[0])
        bad_es_args.runner.checkpoint = {"target": "val_metric", "mode": "min", "min_delta": 0.0}
        bad_es_args.runner.early_stop = {"target": "test_metric", "patience": 2, "mode": "min", "min_delta": 0.0}
        bad_es_model = SimpleModel(input_dim=10)
        with pytest.raises(ValueError, match="early-stop target mismatch on resume"):
            train_runner(
                model=bad_es_model,
                task=StageAwareSequenceTask(val_metric_seq),
                loss_fn=nn.MSELoss(),
                optimizer=optim.Adam(bad_es_model.parameters(), lr=0.001),
                args=bad_es_args,
                max_epochs=6,
                eval_interval=1,
                save_dir=str(part1_dir),
            )

        # Contradictory state vs best_model_state_dict fails fast in preflight
        contradict_path = root / "contradict.pt"
        contradict_payload = torch.load(regular_ckps[0], map_location="cpu", weights_only=True)
        contradict_payload["state"]["best_monitored_metric"] = 999.0
        torch.save(contradict_payload, contradict_path)
        contra_args = self._make_args()
        contra_args.ckp_file = str(contradict_path)
        contra_args.runner.checkpoint = {"target": "val_metric", "mode": "min", "min_delta": 0.0}
        contra_args.runner.early_stop = {"target": "val_metric", "patience": 2, "mode": "min", "min_delta": 0.0}
        contra_model = SimpleModel(input_dim=10)
        with pytest.raises(ValueError, match="contradict best_model_state_dict"):
            train_runner(
                model=contra_model,
                task=StageAwareSequenceTask(val_metric_seq),
                loss_fn=nn.MSELoss(),
                optimizer=optim.Adam(contra_model.parameters(), lr=0.001),
                args=contra_args,
                max_epochs=6,
                eval_interval=1,
                save_dir=str(root / "contra_out"),
            )

        # Fork allows changing checkpoint and early-stop targets cleanly
        fork_args = self._make_args()
        fork_args.ckp_file = str(regular_ckps[0])
        fork_args.runner.resume_mode = "fork"
        fork_args.runner.checkpoint = {"target": "test_metric", "mode": "max", "min_delta": 0.0}
        fork_args.runner.early_stop = {"target": "test_metric", "patience": 5, "mode": "max", "min_delta": 0.0}
        fork_model = SimpleModel(input_dim=10)
        fork_result = train_runner(
            model=fork_model,
            task=StageAwareSequenceTask(val_metric_seq),
            loss_fn=nn.MSELoss(),
            optimizer=optim.Adam(fork_model.parameters(), lr=0.001),
            args=fork_args,
            max_epochs=4,
            eval_interval=1,
            save_dir=str(root / "fork_child"),
        )
        assert fork_result["best_monitored_key"] == "test_metric"
        assert fork_result["early_stopped"] is False

        # Absent best_model_state_dict on resume projects authoritative fresh tracker onto state so re-save is resumable.
        no_tracker_path = root / "no_tracker.pt"
        no_tracker_payload = torch.load(regular_ckps[0], map_location="cpu", weights_only=True)
        no_tracker_payload.pop("best_model_state_dict", None)
        no_tracker_payload["state"]["best_monitored_metric"] = 0.3
        no_tracker_payload["state"]["best_monitored_key"] = "val_metric"
        no_tracker_payload["state"]["best_model_metrics_snapshot"] = {"val_metric": 0.3}
        no_tracker_payload["state"]["best_ckp_file"] = "best_epoch3_step12.pt"
        torch.save(no_tracker_payload, no_tracker_path)

        nt_mgr = CheckpointManager(str(root / "nt_out"))
        nt_model = SimpleModel(input_dim=10)
        nt_opt = optim.Adam(nt_model.parameters(), lr=0.001)
        nt_state = RunningState()
        nt_tracker = BestModelTracker(target="val_metric", mode="min", min_delta=0.0)
        nt_mgr.load(
            str(no_tracker_path),
            torch.device("cpu"),
            nt_model,
            StageAwareSequenceTask(val_metric_seq),
            optimizer=nt_opt,
            state=nt_state,
            best_model_tracker=nt_tracker,
        )
        assert nt_state.best_monitored_metric is None
        assert nt_state.best_monitored_key is None
        assert nt_state.best_model_metrics_snapshot == {}
        assert nt_state.best_ckp_file is None
        resaved = nt_mgr.save(
            nt_state, nt_model, StageAwareSequenceTask(val_metric_seq), optimizer=nt_opt, best_model_tracker=nt_tracker
        )
        previous_file = nt_mgr.save_dir / "best_epoch3_step12.pt"
        previous_file.write_bytes(b"unowned checkpoint")
        nt_mgr.save(nt_state, nt_model, StageAwareSequenceTask(val_metric_seq), is_best=True)
        assert previous_file.read_bytes() == b"unowned checkpoint"
        resaved_model = SimpleModel(input_dim=10)
        nt_mgr.load(
            resaved,
            torch.device("cpu"),
            resaved_model,
            StageAwareSequenceTask(val_metric_seq),
            optimizer=optim.Adam(resaved_model.parameters(), lr=0.001),
            state=RunningState(),
            best_model_tracker=BestModelTracker(target="val_metric", mode="min", min_delta=0.0),
        )

        # Incomplete best_model_state_dict fails in preflight BEFORE mutating model weights.
        incomplete_path = root / "incomplete_best.pt"
        incomplete_payload = torch.load(regular_ckps[0], map_location="cpu", weights_only=True)
        incomplete_payload["best_model_state_dict"].pop("best_step")
        torch.save(incomplete_payload, incomplete_path)
        untouched_model = SimpleModel(input_dim=10)
        before_weights = {k: v.clone() for k, v in untouched_model.state_dict().items()}
        with pytest.raises(ValueError, match="missing required key"):
            nt_mgr.load(
                str(incomplete_path),
                torch.device("cpu"),
                untouched_model,
                StageAwareSequenceTask(val_metric_seq),
                optimizer=optim.Adam(untouched_model.parameters(), lr=0.001),
                state=RunningState(),
                best_model_tracker=BestModelTracker(target="val_metric", mode="min", min_delta=0.0),
            )
        for k, v in untouched_model.state_dict().items():
            torch.testing.assert_close(v, before_weights[k], rtol=0, atol=0)

        # Contradictory null key, fresh-tracker nonzero step, and bool-for-int all fail in preflight.
        for label, mutate in (
            ("null_key", lambda p: p["state"].__setitem__("best_monitored_key", None)),
            (
                "fresh_nonzero_step",
                lambda p: (
                    p["best_model_state_dict"].update({"best_metric": None, "best_epoch": 0, "best_step": 0}),
                    p["state"].update(
                        {"best_monitored_metric": None, "best_monitored_key": None, "best_epoch": 0, "best_step": 5}
                    ),
                ),
            ),
            ("bool_step", lambda p: p["state"].__setitem__("best_step", True)),
        ):
            bad_p = torch.load(regular_ckps[0], map_location="cpu", weights_only=True)
            mutate(bad_p)
            bad_file = root / f"bad_{label}.pt"
            torch.save(bad_p, bad_file)
            bad_m = SimpleModel(input_dim=10)
            with pytest.raises(ValueError, match="contradict best_model_state_dict"):
                nt_mgr.load(
                    str(bad_file),
                    torch.device("cpu"),
                    bad_m,
                    StageAwareSequenceTask(val_metric_seq),
                    optimizer=optim.Adam(bad_m.parameters(), lr=0.001),
                    state=RunningState(),
                    best_model_tracker=BestModelTracker(target="val_metric", mode="min", min_delta=0.0),
                )

        # Matching saved NaN best_metric resumes cleanly; NaN vs finite is rejected.
        nan_p = torch.load(regular_ckps[0], map_location="cpu", weights_only=True)
        nan_p["best_model_state_dict"]["best_metric"] = float("nan")
        nan_p["state"]["best_monitored_metric"] = float("nan")
        nan_file = root / "nan_match.pt"
        torch.save(nan_p, nan_file)
        nan_tracker = BestModelTracker(target="val_metric", mode="min", min_delta=0.0)
        nan_state = RunningState()
        nan_m = SimpleModel(input_dim=10)
        nt_mgr.load(
            str(nan_file),
            torch.device("cpu"),
            nan_m,
            StageAwareSequenceTask(val_metric_seq),
            optimizer=optim.Adam(nan_m.parameters(), lr=0.001),
            state=nan_state,
            best_model_tracker=nan_tracker,
        )
        assert nan_tracker.best_metric != nan_tracker.best_metric  # NaN preserved
        assert nan_state.best_monitored_metric != nan_state.best_monitored_metric

        nan_p["state"]["best_monitored_metric"] = 0.5
        nan_mismatch_file = root / "nan_mismatch.pt"
        torch.save(nan_p, nan_mismatch_file)
        nan_bad_m = SimpleModel(input_dim=10)
        with pytest.raises(ValueError, match="contradict best_model_state_dict"):
            nt_mgr.load(
                str(nan_mismatch_file),
                torch.device("cpu"),
                nan_bad_m,
                StageAwareSequenceTask(val_metric_seq),
                optimizer=optim.Adam(nan_bad_m.parameters(), lr=0.001),
                state=RunningState(),
                best_model_tracker=BestModelTracker(target="val_metric", mode="min", min_delta=0.0),
            )

        # Nested malformed tracker values (null/negative/bool counters or coordinates, non-numeric metric/extremum)
        # fail fast in preflight before mutating model weights, while extremum=None remains valid.
        from qqtools.plugins.qpipeline.runner.runner_utils.earlystop import EarlyStopper

        for label, mutate, match in (
            (
                "null_counter",
                lambda p: p["earlystop_state_dict"]["counters"].__setitem__("val_metric", None),
                "counters",
            ),
            ("neg_counter", lambda p: p["earlystop_state_dict"]["counters"].__setitem__("val_metric", -1), "counters"),
            (
                "bool_counter",
                lambda p: p["earlystop_state_dict"]["counters"].__setitem__("val_metric", True),
                "counters",
            ),
            (
                "str_extremum",
                lambda p: p["earlystop_state_dict"]["extremums"].__setitem__("val_metric", "bad"),
                "extremums",
            ),
            ("neg_best_step", lambda p: p["best_model_state_dict"].__setitem__("best_step", -1), "best_step"),
            ("str_best_metric", lambda p: p["best_model_state_dict"].__setitem__("best_metric", "bad"), "best_metric"),
        ):
            bad_nested = torch.load(regular_ckps[0], map_location="cpu", weights_only=True)
            mutate(bad_nested)
            bad_nested_file = root / f"nested_{label}.pt"
            torch.save(bad_nested, bad_nested_file)
            guarded_model = SimpleModel(input_dim=10)
            weights_before = {k: v.clone() for k, v in guarded_model.state_dict().items()}
            with pytest.raises(ValueError, match=match):
                nt_mgr.load(
                    str(bad_nested_file),
                    torch.device("cpu"),
                    guarded_model,
                    StageAwareSequenceTask(val_metric_seq),
                    optimizer=optim.Adam(guarded_model.parameters(), lr=0.001),
                    state=RunningState(),
                    early_stopper=EarlyStopper(
                        patiences={"val_metric": 2}, mode={"val_metric": "min"}, min_delta={"val_metric": 0.0}
                    ),
                    best_model_tracker=BestModelTracker(target="val_metric", mode="min", min_delta=0.0),
                )
            for k, v in guarded_model.state_dict().items():
                torch.testing.assert_close(v, weights_before[k], rtol=0, atol=0)

        # Legitimate initial extremum=None with counter=0 resumes cleanly.
        init_es_payload = torch.load(regular_ckps[0], map_location="cpu", weights_only=True)
        init_es_payload["earlystop_state_dict"]["counters"]["val_metric"] = 0
        init_es_payload["earlystop_state_dict"]["extremums"]["val_metric"] = None
        init_es_file = root / "init_extremum_none.pt"
        torch.save(init_es_payload, init_es_file)
        init_es_stopper = EarlyStopper(
            patiences={"val_metric": 2}, mode={"val_metric": "min"}, min_delta={"val_metric": 0.0}
        )
        init_es_model = SimpleModel(input_dim=10)
        nt_mgr.load(
            str(init_es_file),
            torch.device("cpu"),
            init_es_model,
            StageAwareSequenceTask(val_metric_seq),
            optimizer=optim.Adam(init_es_model.parameters(), lr=0.001),
            state=RunningState(),
            early_stopper=init_es_stopper,
            best_model_tracker=BestModelTracker(target="val_metric", mode="min", min_delta=0.0),
        )
        assert init_es_stopper.counters == {"val_metric": 0}
        assert init_es_stopper.extremums == {"val_metric": None}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
