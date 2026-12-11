from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState


class TestRunningState:
    """Test RunningState class"""

    def test_running_state_initialization(self):
        """Test RunningState initialization"""
        state = RunningState()
        assert state.epoch == 0
        assert state.global_step == 0
        assert state.best_epoch == 0
        assert state.best_monitored_key is None
        assert state.best_monitored_metric is None
        assert state.best_model_metrics_snapshot == {}
        assert state.epoch_result_val_metric_source == "missing"
        assert state.epoch_result_test_metric_source == "missing"

    def test_running_state_to_dict(self):
        """Test RunningState to_dict"""
        state = RunningState()
        state.epoch = 5
        state.global_step = 100
        state.best_monitored_key = "val_metric"
        state.best_monitored_metric = 0.5
        state.best_model_metrics_snapshot = {"val_metric": 0.5, "val_mse": 0.5}

        state_dict = state.to_dict()
        assert state_dict["epoch"] == 5
        assert state_dict["global_step"] == 100
        assert state_dict["best_monitored_key"] == "val_metric"
        assert state_dict["best_monitored_metric"] == 0.5
        assert state_dict["best_model_metrics_snapshot"]["val_metric"] == 0.5
        # Early stopper is managed separately, not in state dict
        assert "early_stop_counter" not in state_dict

    def test_running_state_refresh_epoch_result_metric_sources(self):
        state = RunningState()

        state.current_val_metric = 0.3
        state.current_test_metric = 0.4
        state.mark_epoch_end_eval_trigger(eval_triggered=True)
        state.refresh_epoch_result_metric_sources()

        assert state.epoch_result_val_metric_source == "current_eval"
        assert state.epoch_result_test_metric_source == "current_eval"

        state.mark_epoch_end_eval_trigger(eval_triggered=False)
        state.refresh_epoch_result_metric_sources()

        assert state.epoch_result_val_metric_source == "latest_eval_reuse"
        assert state.epoch_result_test_metric_source == "latest_eval_reuse"

        state.current_val_metric = None
        state.current_test_metric = None
        state.refresh_epoch_result_metric_sources()

        assert state.epoch_result_val_metric_source == "missing"
        assert state.epoch_result_test_metric_source == "missing"
