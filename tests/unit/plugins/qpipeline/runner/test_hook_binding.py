import functools
from unittest.mock import Mock

import pytest

from qqtools.plugins.qpipeline import OptimPhaseInfo, Stage, TrainBatchContext
from qqtools.plugins.qpipeline.runner.runner_utils.hook_binding import (
    HookCallContract,
    bind_post_metrics_to_value,
    resolve_batch_loss_accepts_ctx,
)


class _Task:
    pass


def test_hook_call_contract_accepts_unique_non_empty_names():
    contract = HookCallContract("hook", ("result",), ("stage",))
    assert contract.parameter_names == frozenset({"result", "stage"})


@pytest.mark.parametrize(
    ("hook_name", "core_parameters", "injectable_parameters"),
    [
        ("", ("result",), ("stage",)),
        ("hook", ("",), ("stage",)),
        ("hook", ("result",), ("result",)),
    ],
)
def test_hook_call_contract_rejects_invalid_registration(hook_name, core_parameters, injectable_parameters):
    with pytest.raises(ValueError):
        HookCallContract(hook_name, core_parameters, injectable_parameters)


@pytest.mark.parametrize(
    "method",
    [
        lambda result: result["metric"],
        lambda result, stage: (result["metric"], stage),
        lambda stage, result: (result["metric"], stage),
        lambda result, *, stage: (result["metric"], stage),
        lambda *, stage, result: (result["metric"], stage),
        lambda result, stage=None: (result["metric"], stage),
    ],
)
def test_bind_post_metrics_to_value_supports_declared_signatures(method):
    task = _Task()
    task.post_metrics_to_value = method

    resolver = bind_post_metrics_to_value(task)
    result = resolver(result={"metric": 1.5}, stage=Stage.VAL)

    assert result in (1.5, (1.5, Stage.VAL))


@pytest.mark.parametrize(
    ("method", "reason"),
    [
        (lambda: 0.0, "missing required parameter"),
        (lambda metrics: 0.0, "unknown parameter 'metrics'"),
        (lambda other=None: 0.0, "unknown parameter 'other'"),
        (lambda result, stgae=None: 0.0, "unknown parameter 'stgae'"),
        (lambda result, /: 0.0, "positional-only parameter 'result'"),
        (lambda result, *args: 0.0, r"\*args is unsupported"),
        (lambda result, **kwargs: 0.0, r"\*\*kwargs is unsupported"),
    ],
)
def test_bind_post_metrics_to_value_rejects_unsupported_signatures(method, reason):
    task = _Task()
    task.post_metrics_to_value = method

    with pytest.raises(ValueError, match=reason):
        bind_post_metrics_to_value(task)


def test_bound_resolver_does_not_reinspect_or_retry_user_type_error(monkeypatch):
    import qqtools.plugins.qpipeline.runner.runner_utils.hook_binding as hook_binding

    calls = 0
    original_signature = hook_binding.inspect.signature

    def counted_signature(method):
        nonlocal calls
        calls += 1
        return original_signature(method)

    class TypeErrorTask:
        def post_metrics_to_value(self, result, *, stage):
            raise TypeError("user hook failure")

    monkeypatch.setattr(hook_binding.inspect, "signature", counted_signature)
    resolver = bind_post_metrics_to_value(TypeErrorTask())

    with pytest.raises(TypeError, match="user hook failure"):
        resolver(result={}, stage=Stage.VAL)

    assert calls == 1


def test_stage_is_shared_by_task_runner_and_root_export():
    from qqtools.plugins.qpipeline import Stage as exported_stage
    from qqtools.plugins.qpipeline.runner.agent import Stage as agent_stage
    from qqtools.plugins.qpipeline.task.qtask import Stage as task_stage

    assert exported_stage is Stage
    assert task_stage is Stage
    assert agent_stage is Stage


def test_train_batch_context_types_are_frozen_and_exported():
    from qqtools.plugins.qpipeline.types import OptimPhaseInfo as raw_phase_info
    from qqtools.plugins.qpipeline.types import TrainBatchContext as raw_batch_ctx

    assert OptimPhaseInfo is raw_phase_info
    assert TrainBatchContext is raw_batch_ctx

    phase = OptimPhaseInfo(index=1, name="decay")
    ctx = TrainBatchContext(epoch=0, global_step=10, batch_index=2, total_batches=8, optim_phase=phase)
    assert ctx.optim_phase == OptimPhaseInfo(index=1, name="decay")
    with pytest.raises(AttributeError):
        phase.name = "other"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        ctx.global_step = 11  # type: ignore[misc]


@pytest.mark.parametrize(
    "method",
    [
        lambda out, batch_data, loss_fn: {},
        lambda output, batch, criterion=None: {},
        lambda out, batch_data, loss_fn, **meta: {},
        lambda out, batch_data, loss_fn, **ctx: {},
        lambda out, batch_data, loss_fn, *, context=None: {},
        lambda out, batch_data, ctx, /: {},
    ],
)
def test_resolve_batch_loss_accepts_ctx_returns_false_for_legacy_signatures(method):
    task = _Task()
    task.batch_loss = method
    assert resolve_batch_loss_accepts_ctx(task) is False


@pytest.mark.parametrize(
    "method",
    [
        lambda out, batch_data, loss_fn, *, ctx: {},
        lambda out, batch_data, loss_fn, *, ctx=None: {},
        lambda out, batch_data, loss_fn, ctx: {},
        lambda out, batch_data, loss_fn, ctx=None: {},
        lambda out, batch_data, loss_fn, *, ctx, **meta: {},
        lambda output, batch, criterion=None, *, ctx: {},
    ],
)
def test_resolve_batch_loss_accepts_ctx_returns_true_for_explicit_ctx(method):
    task = _Task()
    task.batch_loss = method
    assert resolve_batch_loss_accepts_ctx(task) is True


def test_resolve_batch_loss_accepts_ctx_supports_partial_and_uninspectable_mocks():
    def _with_extra(out, batch_data, loss_fn, *, ctx, scale=1.0):
        return {}

    partial_task = _Task()
    partial_task.batch_loss = functools.partial(_with_extra, scale=2.0)
    assert resolve_batch_loss_accepts_ctx(partial_task) is True

    def _legacy(out, batch_data, loss_fn):
        return {}

    spec_mock_task = _Task()
    spec_mock_task.batch_loss = Mock(spec=_legacy)
    assert resolve_batch_loss_accepts_ctx(spec_mock_task) is False


def _nested_prebound_ctx_partial():
    inner = functools.partial(lambda out, batch_data, loss_fn, *, ctx=None, scale=1.0: {}, ctx="bound")
    inner.tag = "prevent_flatten"
    return functools.partial(inner, scale=2.0)


@pytest.mark.parametrize(
    ("method", "match"),
    [
        (lambda out, batch_data: {}, "too many positional arguments"),
        (lambda out, batch_data, ctx: {}, "multiple values for argument 'ctx'"),
        (lambda out, batch_data, loss_fn, extra: {}, "missing a required argument: 'extra'"),
        (lambda out, batch_data, loss_fn, *, context: {}, "missing a required keyword-only argument: 'context'"),
        (lambda out, batch_data, loss_fn, ctx=None, /: {}, "positional-only parameter 'ctx'"),
        (
            functools.partial(lambda out, batch_data, loss_fn, *, ctx=None: {}, ctx="bound"),
            "already pre-bound via functools.partial",
        ),
        (
            functools.partial(lambda out, batch_data, loss_fn, **kwargs: {}, ctx="bound"),
            "already pre-bound via functools.partial",
        ),
        (
            functools.partial(lambda out, batch_data, loss_fn: {}, ctx="bound"),
            "already pre-bound via functools.partial",
        ),
        (_nested_prebound_ctx_partial(), "already pre-bound via functools.partial"),
    ],
)
def test_resolve_batch_loss_accepts_ctx_rejects_invalid_signatures(method, match):
    task = _Task()
    task.batch_loss = method
    with pytest.raises(ValueError, match=match):
        resolve_batch_loss_accepts_ctx(task)


def test_resolve_batch_loss_accepts_ctx_rejects_non_callable():
    task = _Task()
    task.batch_loss = "not_callable"
    with pytest.raises(ValueError, match="must be callable"):
        resolve_batch_loss_accepts_ctx(task)
