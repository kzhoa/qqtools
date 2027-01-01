import tempfile
from pathlib import Path

import pytest
import torch
import torch.optim as optim

from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

from .conftest import SimpleModel, SimpleTask


class TestCheckpointManager:
    def setup_method(self):
        """Setup reusable components for each test."""
        self.model = SimpleModel(input_dim=10)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.task = SimpleTask(num_samples=10, num_features=10)
        self.state = RunningState(epoch=5, global_step=100)
        self.state.best_monitored_key = "ema_val_metric"
        self.state.best_monitored_metric = 0.321
        self.state.best_model_metrics_snapshot = {
            "val_metric": 0.456,
            "ema_val_metric": 0.321,
            "ema_test_metric": 0.222,
        }
        self.device = torch.device("cpu")

        # Optional components, kept as None for this test
        self.scheduler = None
        self.ema_model = None
        self.early_stopper = None
        self.best_model_manager = None

    def test_save_and_load_checkpoint(self):
        """
        Tests the core functionality of CheckpointManager: saving and loading a checkpoint.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Initialize manager and save the initial state
            manager = CheckpointManager(save_dir=tmpdir)

            # Manually advance the optimizer to create some state
            self.optimizer.step()

            ckp_path = manager.save(
                self.state,
                self.model,
                self.task,
                self.optimizer,
                self.scheduler,
                self.ema_model,
                self.early_stopper,
                self.best_model_manager,
                is_best=False,
            )

            # Verify that the checkpoint file was created
            assert Path(ckp_path).exists(), "Checkpoint file was not created."

            # 2. Create new, empty objects to load the state into
            model2 = SimpleModel(input_dim=10)
            optimizer2 = optim.Adam(model2.parameters(), lr=0.001)
            state2 = RunningState()  # Initial state (epoch=0, step=0)
            task2 = SimpleTask(num_samples=10, num_features=10)

            # Ensure the new model's weights are different from the original's
            assert not torch.equal(self.model.fc1.weight, model2.fc1.weight)
            assert state2.epoch == 0

            # 3. Load the checkpoint into the new objects
            manager.load(
                ckp_path,
                self.device,
                model2,
                task2,
                optimizer2,
                self.scheduler,
                self.ema_model,
                state2,
                self.early_stopper,
                self.best_model_manager,
            )

            # 4. Assert that the states of the new objects match the original ones
            assert state2.epoch == self.state.epoch, "Epoch was not loaded correctly."
            assert state2.global_step == self.state.global_step, "Global step was not loaded correctly."
            assert state2.best_monitored_key == self.state.best_monitored_key
            assert state2.best_monitored_metric == self.state.best_monitored_metric
            assert state2.best_model_metrics_snapshot == self.state.best_model_metrics_snapshot
            assert torch.equal(self.model.fc1.weight, model2.fc1.weight), "Model state was not loaded correctly."
            assert self.optimizer.state_dict() == optimizer2.state_dict(), "Optimizer state was not loaded correctly."

    def test_state_from_legacy_checkpoint_dict(self):
        """Loading legacy checkpoint state should keep new fields at defaults."""
        state = RunningState()
        legacy_state = {
            "epoch": 3,
            "global_step": 12,
            "best_epoch": 2,
            "best_step": 10,
            "best_ckp_file": "best_epoch2_step10.pt",
            "batch_idx_in_epoch": 4,
            "best_val_metric": 0.5,  # legacy field, should be ignored
        }
        state.from_dict(legacy_state)

        assert state.epoch == 3
        assert state.global_step == 12
        assert state.best_epoch == 2
        assert state.best_step == 10
        assert state.best_ckp_file == "best_epoch2_step10.pt"
        assert state.batch_idx_in_epoch == 4
        assert state.best_monitored_key is None
        assert state.best_monitored_metric is None
        assert state.best_model_metrics_snapshot == {}

    def test_best_checkpoint_records_its_own_filename_without_mutating_input_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(save_dir=tmpdir)
            self.state.best_ckp_file = "best_epoch4_step80.pt"
            previous_path = Path(tmpdir) / self.state.best_ckp_file
            previous_path.touch()

            checkpoint_path = manager.save(
                self.state,
                self.model,
                self.task,
                self.optimizer,
                self.scheduler,
                self.ema_model,
                self.early_stopper,
                self.best_model_manager,
                is_best=True,
            )

            checkpoint = torch.load(checkpoint_path)
            assert self.state.best_ckp_file == "best_epoch4_step80.pt"
            assert checkpoint["state"]["best_ckp_file"] == Path(checkpoint_path).name
            assert not previous_path.exists()

    def test_keep_only_latest_regular_deletes_previous_regular_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(save_dir=tmpdir, keep_only_latest_regular=True)

            self.optimizer.step()
            first_path = manager.save(
                self.state,
                self.model,
                self.task,
                self.optimizer,
                self.scheduler,
                self.ema_model,
                self.early_stopper,
                self.best_model_manager,
                is_best=False,
            )

            next_state = RunningState(epoch=6, global_step=120)
            second_path = manager.save(
                next_state,
                self.model,
                self.task,
                self.optimizer,
                self.scheduler,
                self.ema_model,
                self.early_stopper,
                self.best_model_manager,
                is_best=False,
            )

            assert not Path(first_path).exists()
            assert Path(second_path).exists()

    def test_keep_only_latest_regular_false_keeps_multiple_regular_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(save_dir=tmpdir, keep_only_latest_regular=False)

            first_path = manager.save(
                self.state,
                self.model,
                self.task,
                self.optimizer,
                self.scheduler,
                self.ema_model,
                self.early_stopper,
                self.best_model_manager,
                is_best=False,
            )

            next_state = RunningState(epoch=6, global_step=120)
            second_path = manager.save(
                next_state,
                self.model,
                self.task,
                self.optimizer,
                self.scheduler,
                self.ema_model,
                self.early_stopper,
                self.best_model_manager,
                is_best=False,
            )

            assert Path(first_path).exists()
            assert Path(second_path).exists()

    def test_load_raises_when_ema_enabled_but_checkpoint_lacks_ema_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(save_dir=tmpdir)
            ckp_path = manager.save(
                self.state,
                self.model,
                self.task,
                self.optimizer,
                self.scheduler,
                ema_model=None,
                early_stopper=self.early_stopper,
                best_model_manager=self.best_model_manager,
                is_best=False,
            )

            model2 = SimpleModel(input_dim=10)
            original_weight = model2.fc1.weight.detach().clone()
            ema_model2 = qEMA(model2, decay=0.99, device=self.device)
            state2 = RunningState()
            task2 = SimpleTask(num_samples=10, num_features=10)

            with pytest.raises(ValueError, match="ema_state_dict"):
                manager.load(
                    ckp_path,
                    self.device,
                    model2,
                    task2,
                    optimizer=None,
                    scheduler=None,
                    ema_model=ema_model2,
                    state=state2,
                )

            assert torch.equal(model2.fc1.weight, original_weight)
            assert state2.epoch == 0

    def test_load_raises_when_ema_state_dict_is_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(save_dir=tmpdir)
            ckp_path = manager.save(
                self.state,
                self.model,
                self.task,
                self.optimizer,
                self.scheduler,
                ema_model=None,
                early_stopper=self.early_stopper,
                best_model_manager=self.best_model_manager,
                is_best=False,
            )
            payload = torch.load(ckp_path)
            payload["ema_state_dict"] = None
            torch.save(payload, ckp_path)

            model2 = SimpleModel(input_dim=10)
            ema_model2 = qEMA(model2, decay=0.99, device=self.device)
            task2 = SimpleTask(num_samples=10, num_features=10)

            with pytest.raises(ValueError, match="ema_state_dict"):
                manager.load(
                    ckp_path,
                    self.device,
                    model2,
                    task2,
                    ema_model=ema_model2,
                )

    def test_save_and_load_checkpoint_with_ema(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(save_dir=tmpdir)
            ema_model = qEMA(self.model, decay=0.9, device=self.device)
            with torch.no_grad():
                self.model.fc1.weight.add_(1.0)
            ema_model.update()
            ema_model.update()

            ckp_path = manager.save(
                self.state,
                self.model,
                self.task,
                self.optimizer,
                self.scheduler,
                ema_model=ema_model,
                early_stopper=self.early_stopper,
                best_model_manager=self.best_model_manager,
                is_best=False,
            )

            model2 = SimpleModel(input_dim=10)
            ema_model2 = qEMA(model2, decay=0.9, device=self.device)
            task2 = SimpleTask(num_samples=10, num_features=10)

            manager.load(
                ckp_path,
                self.device,
                model2,
                task2,
                ema_model=ema_model2,
            )

            assert torch.equal(self.model.fc1.weight, model2.fc1.weight)
            assert torch.equal(ema_model.module.fc1.weight, ema_model2.module.fc1.weight)
            assert torch.equal(ema_model.n_averaged, ema_model2.n_averaged)

    def test_atomic_save_preserves_existing_file_and_cleans_staging_on_failure(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            manager = CheckpointManager(save_dir=tmpdir, keep_only_latest_regular=True)
            first_path = Path(
                manager.save(
                    self.state,
                    self.model,
                    self.task,
                    self.optimizer,
                    is_best=False,
                )
            )
            original_bytes = first_path.read_bytes()

            # 1. Partial serialization failure overwrites same target without corrupting it.
            def partial_save(obj, f, *args, **kwargs):
                f.write(b"corrupted-partial")
                raise OSError("disk full")

            monkeypatch.setattr(torch, "save", partial_save)
            with pytest.raises(OSError, match="disk full"):
                manager.save(self.state, self.model, self.task, self.optimizer, is_best=False)
            assert first_path.read_bytes() == original_bytes
            assert manager.latest_regular_ckp_file == first_path.name
            assert list(tmp_path.iterdir()) == [first_path]

            # 2. Failed replacement on next step keeps previous regular checkpoint unrotated.
            monkeypatch.undo()
            real_replace = Path.replace

            def fail_replace(self_path, target):
                if self_path.name == "payload":
                    raise OSError("replace failed")
                return real_replace(self_path, target)

            monkeypatch.setattr(Path, "replace", fail_replace)
            next_state = RunningState(epoch=6, global_step=120)
            with pytest.raises(OSError, match="replace failed"):
                manager.save(next_state, self.model, self.task, self.optimizer, is_best=False)
            assert first_path.exists()
            assert manager.latest_regular_ckp_file == first_path.name
            assert list(tmp_path.iterdir()) == [first_path]

    def test_post_publish_rotation_error_does_not_fail_save_or_leave_stale_ref(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(save_dir=tmpdir, keep_only_latest_regular=True)
            first_path = Path(manager.save(self.state, self.model, self.task, self.optimizer, is_best=False))
            real_resolve = Path.resolve

            def fail_old_resolve(self_path, *args, **kwargs):
                if self_path.name == first_path.name:
                    raise OSError("resolve failed")
                return real_resolve(self_path, *args, **kwargs)

            monkeypatch.setattr(Path, "resolve", fail_old_resolve)
            next_state = RunningState(epoch=6, global_step=120)
            second_path = Path(manager.save(next_state, self.model, self.task, self.optimizer, is_best=False))
            assert second_path.is_file()
            assert manager.latest_regular_ckp_file == second_path.name

    @pytest.mark.parametrize("bad_input", ["", "missing.pt", "."])
    def test_load_rejects_missing_empty_or_directory_path(self, tmp_path, bad_input):
        manager = CheckpointManager(save_dir=str(tmp_path))
        target = str(tmp_path) if bad_input == "." else (str(tmp_path / bad_input) if bad_input else "")
        with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
            manager.load(target, self.device, self.model, self.task)

    def test_standard_checkpoint_validates_optimizer_param_group_layout_without_mutation(self, tmp_path):
        class SymmetricModel(torch.nn.Module):
            def __init__(self, fill_a: float, fill_b: float):
                super().__init__()
                self.a = torch.nn.Parameter(torch.full((4,), fill_a))
                self.b = torch.nn.Parameter(torch.full((4,), fill_b))

        save_dir = tmp_path / "src"
        manager = CheckpointManager(save_dir=str(save_dir))
        src_model = SymmetricModel(2.0, 5.0)
        src_opt = optim.AdamW(
            [
                {"params": [src_model.a], "weight_decay": 0.01},
                {"params": [src_model.b], "weight_decay": 0.0},
            ],
            lr=0.01,
        )
        (src_model.a.sum() * 3.0 + src_model.b.sum()).backward()
        src_opt.step()

        ckp_path = manager.save(self.state, src_model, self.task, src_opt, is_best=False)
        saved_payload = torch.load(ckp_path, map_location="cpu", weights_only=True)
        assert isinstance(saved_payload.get("optimizer_param_group_names_hash"), str)
        assert len(saved_payload["optimizer_param_group_names_hash"]) == 64

        # 1. Matching layout restores cleanly.
        ok_model = SymmetricModel(-1.0, -2.0)
        ok_opt = optim.AdamW(
            [
                {"params": [ok_model.a], "weight_decay": 0.01},
                {"params": [ok_model.b], "weight_decay": 0.0},
            ],
            lr=0.01,
        )
        ok_state = RunningState()
        manager.load(ckp_path, self.device, ok_model, self.task, ok_opt, state=ok_state)
        assert torch.equal(ok_model.a, src_model.a)
        assert torch.equal(ok_model.b, src_model.b)
        assert ok_state.global_step == self.state.global_step

        # 2. Swapped same-shape parameters across groups reject fail-fast before mutating model/optimizer/state.
        for mode in ("resume", "fork"):
            bad_dir = tmp_path / f"swapped_{mode}"
            bad_manager = CheckpointManager(save_dir=str(bad_dir))
            bad_model = SymmetricModel(-3.0, -4.0)
            bad_opt = optim.AdamW(
                [
                    {"params": [bad_model.b], "weight_decay": 0.01},
                    {"params": [bad_model.a], "weight_decay": 0.0},
                ],
                lr=0.01,
            )
            bad_state = RunningState(epoch=1, global_step=7)
            a_before, b_before = bad_model.a.detach().clone(), bad_model.b.detach().clone()
            with pytest.raises(ValueError, match="parameter-group layout mismatch"):
                bad_manager.load(
                    ckp_path,
                    self.device,
                    bad_model,
                    self.task,
                    bad_opt,
                    state=bad_state,
                    resume_mode=mode,
                )
            assert torch.equal(bad_model.a, a_before)
            assert torch.equal(bad_model.b, b_before)
            assert bad_opt.state_dict()["state"] == {}
            assert bad_state.epoch == 1 and bad_state.global_step == 7

        # 3. Corrupted hash rejects fail-fast before mutating model.
        for bad_hash in ("", None, 123):
            corrupt_path = tmp_path / f"corrupt_{bad_hash!r}.pt"
            corrupt = dict(saved_payload)
            corrupt["optimizer_param_group_names_hash"] = bad_hash
            torch.save(corrupt, corrupt_path)
            c_model = SymmetricModel(-5.0, -6.0)
            c_opt = optim.AdamW([{"params": [c_model.a]}, {"params": [c_model.b]}], lr=0.01)
            a_before = c_model.a.detach().clone()
            with pytest.raises(ValueError, match="optimizer_param_group_names_hash"):
                manager.load(str(corrupt_path), self.device, c_model, self.task, c_opt)
            assert torch.equal(c_model.a, a_before)

        # 4. External-parameter optimizer: saving omits hash and reloads cleanly; loading hashed ckp rejects.
        ext_param = torch.nn.Parameter(torch.ones(2))
        ext_model = SymmetricModel(1.0, 2.0)
        ext_opt = optim.AdamW([{"params": [ext_model.a, ext_model.b, ext_param]}], lr=0.01)
        ext_ckp = CheckpointManager(save_dir=str(tmp_path / "ext")).save(
            self.state, ext_model, self.task, ext_opt, is_best=False
        )
        assert "optimizer_param_group_names_hash" not in torch.load(ext_ckp, map_location="cpu", weights_only=True)
        CheckpointManager(save_dir=str(tmp_path / "ext")).load(ext_ckp, self.device, ext_model, self.task, ext_opt)

        ext_mismatch_model = SymmetricModel(-9.0, -10.0)
        ext_mismatch_opt = optim.AdamW(
            [{"params": [ext_mismatch_model.a]}, {"params": [ext_mismatch_model.b, ext_param]}], lr=0.01
        )
        a_before = ext_mismatch_model.a.detach().clone()
        with pytest.raises(ValueError, match=r"param_groups\[1\] has 1 params, expected 2"):
            manager.load(ckp_path, self.device, ext_mismatch_model, self.task, ext_mismatch_opt)
        assert torch.equal(ext_mismatch_model.a, a_before)

    def test_standard_checkpoint_detects_single_group_reordering(self, tmp_path):
        class SymmetricModel(torch.nn.Module):
            def __init__(self, fill_a: float, fill_b: float):
                super().__init__()
                self.a = torch.nn.Parameter(torch.full((4,), fill_a))
                self.b = torch.nn.Parameter(torch.full((4,), fill_b))

        manager = CheckpointManager(save_dir=str(tmp_path))
        src_model = SymmetricModel(2.0, 5.0)
        src_opt = optim.AdamW([{"params": [src_model.a, src_model.b]}], lr=0.01)
        (src_model.a.sum() + src_model.b.sum()).backward()
        src_opt.step()
        ckp_path = manager.save(self.state, src_model, self.task, src_opt, is_best=False)

        reordered_model = SymmetricModel(-1.0, -2.0)
        reordered_opt = optim.AdamW([{"params": [reordered_model.b, reordered_model.a]}], lr=0.01)
        a_before = reordered_model.a.detach().clone()
        with pytest.raises(ValueError, match="parameter-group layout mismatch"):
            manager.load(ckp_path, self.device, reordered_model, self.task, reordered_opt)
        assert torch.equal(reordered_model.a, a_before)

    def test_standard_checkpoint_save_skips_hash_for_spec_mock_optimizer(self, tmp_path):
        from unittest.mock import MagicMock, Mock

        for mock_cls in (Mock, MagicMock):
            mock_opt = mock_cls(spec=optim.Optimizer)
            mock_opt.state_dict.return_value = {"state": {}, "param_groups": []}
            manager = CheckpointManager(save_dir=str(tmp_path / mock_cls.__name__))
            ckp_path = manager.save(self.state, self.model, self.task, mock_opt, is_best=False)
            payload = torch.load(ckp_path, map_location="cpu", weights_only=True)
            assert "optimizer_param_group_names_hash" not in payload

    def test_standard_checkpoint_rejects_swapped_equal_shape_adam_param_ids(self, tmp_path):
        class SymmetricModel(torch.nn.Module):
            def __init__(self, fill_a: float, fill_b: float):
                super().__init__()
                self.a = torch.nn.Parameter(torch.full((4,), fill_a))
                self.b = torch.nn.Parameter(torch.full((4,), fill_b))

        manager = CheckpointManager(save_dir=str(tmp_path))
        src_model = SymmetricModel(2.0, 5.0)
        src_opt = optim.Adam([{"params": [src_model.a, src_model.b]}], lr=0.01)
        (src_model.a.sum() + 2.0 * src_model.b.sum()).backward()
        src_opt.step()
        ckp_path = manager.save(self.state, src_model, self.task, src_opt, is_best=False)

        tampered = torch.load(ckp_path, map_location="cpu", weights_only=True)
        tampered["optimizer_state_dict"]["param_groups"][0]["params"] = [1, 0]
        tampered_path = tmp_path / "swapped_ids.pt"
        torch.save(tampered, tampered_path)

        tgt_model = SymmetricModel(-1.0, -2.0)
        tgt_opt = optim.Adam([{"params": [tgt_model.a, tgt_model.b]}], lr=0.01)
        tgt_state = RunningState(epoch=1, global_step=9, batch_idx_in_epoch=3)
        a_before, b_before = tgt_model.a.detach().clone(), tgt_model.b.detach().clone()
        with pytest.raises(ValueError, match="sequential integer parameter ID"):
            manager.load(str(tampered_path), self.device, tgt_model, self.task, tgt_opt, state=tgt_state)
        assert torch.equal(tgt_model.a, a_before)
        assert torch.equal(tgt_model.b, b_before)
        assert tgt_opt.state_dict()["state"] == {}
        assert (tgt_state.epoch, tgt_state.global_step, tgt_state.batch_idx_in_epoch) == (1, 9, 3)
