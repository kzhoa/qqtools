import dataclasses
import functools
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import qqtools.plugins.qpipeline as qpipeline_pkg
import qqtools.plugins.qpipeline.types as qpipeline_types
from qqtools.plugins.qpipeline import BatchContext, OptimPhaseInfo, Stage
from qqtools.plugins.qpipeline.runner.runner_utils.common import forward_batch
from qqtools.plugins.qpipeline.runner.runner_utils.evaluation import validate_eval_stage
from qqtools.plugins.qpipeline.runner.runner_utils.hook_binding import (
    BatchContextUsage,
    HookCallContract,
    bind_post_metrics_to_value,
    resolve_batch_context_usage,
    resolve_batch_forward_accepts_ctx,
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


def test_batch_context_types_are_frozen_and_exported():
    from qqtools.plugins.qpipeline.types import BatchContext as raw_batch_ctx
    from qqtools.plugins.qpipeline.types import OptimPhaseInfo as raw_phase_info

    assert OptimPhaseInfo is raw_phase_info
    assert BatchContext is raw_batch_ctx
    assert Stage.INFER == "infer"
    assert not hasattr(qpipeline_pkg, "TrainBatchContext")
    assert not hasattr(qpipeline_types, "TrainBatchContext")

    phase = OptimPhaseInfo(index=1, name="decay")
    ctx = BatchContext(
        stage=Stage.TRAIN,
        epoch=0,
        global_step=10,
        batch_index=2,
        total_batches=8,
        optim_phase=phase,
    )
    assert ctx.stage is Stage.TRAIN
    assert ctx.optim_phase == OptimPhaseInfo(index=1, name="decay")
    with pytest.raises(AttributeError):
        phase.name = "other"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        ctx.global_step = 11  # type: ignore[misc]

    eval_ctx = BatchContext(stage=Stage.VAL, batch_index=0, total_batches=None)
    assert eval_ctx.epoch is None
    assert eval_ctx.global_step is None
    assert eval_ctx.optim_phase is None
    with pytest.raises(TypeError):
        BatchContext(stage=Stage.VAL, batch_index=0)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("raw_stage", "expected"),
    [
        (Stage.VAL, Stage.VAL),
        (Stage.TEST, Stage.TEST),
        ("val", Stage.VAL),
        ("test", Stage.TEST),
    ],
)
def test_validate_eval_stage_accepts_val_and_test(raw_stage, expected):
    result = validate_eval_stage(raw_stage)
    assert result is expected


@pytest.mark.parametrize(
    "raw_stage",
    [
        Stage.TRAIN,
        Stage.INFER,
        "train",
        "infer",
        "unknown",
        None,
        123,
        np.array(["val"]),
        np.array([["test"]]),
        ["val"],
    ],
)
def test_validate_eval_stage_rejects_invalid_stages(raw_stage):
    with pytest.raises(ValueError, match="Unsupported evaluation stage"):
        validate_eval_stage(raw_stage)


def test_forward_batch_runs_hooks_and_injects_optional_ctx():
    events: list[tuple] = []
    ctx = BatchContext(stage=Stage.INFER, batch_index=3, total_batches=None)

    class _NoCtxTask:
        def pre_batch_forward(self, batch_data):
            events.append(("pre", batch_data))
            return {"x": batch_data["x"] + 1}

        def batch_forward(self, model, batch_data):
            events.append(("fwd", model, batch_data))
            return {"y": batch_data["x"] * 2}

        def post_batch_forward(self, out, batch_data):
            events.append(("post", out, batch_data))
            return {"y": out["y"] + 10}

    out, prepared = forward_batch(_NoCtxTask(), "model", {"x": 1})
    assert prepared == {"x": 2}
    assert out == {"y": 14}
    assert [e[0] for e in events] == ["pre", "fwd", "post"]

    events.clear()

    class _CtxTask(_NoCtxTask):
        def batch_forward(self, model, batch_data, *, ctx):
            events.append(("fwd", model, batch_data, ctx))
            return {"y": batch_data["x"] * 3}

    out, prepared = forward_batch(_CtxTask(), "model", {"x": 2}, ctx=ctx)
    assert prepared == {"x": 3}
    assert out == {"y": 19}
    assert events[1] == ("fwd", "model", {"x": 3}, ctx)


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


def _nested_prebound_fwd_ctx_partial():
    inner = functools.partial(lambda model, batch_data, *, ctx=None, scale=1.0: {}, ctx="bound")
    inner.tag = "prevent_flatten"
    return functools.partial(inner, scale=2.0)


def _alternating_prebound_fwd_wrapper():
    inner = functools.partial(lambda cls, model, batch_data, *, ctx=None, scale=1.0: {}, ctx="bound")
    inner.tag = "prevent_flatten"
    return staticmethod(classmethod(functools.partial(inner, scale=2.0)))


def test_resolve_batch_forward_accepts_ctx_rejects_descriptor_wrapped_prebound_partial():
    def _explicit_fwd(model, batch_data, *, ctx=None):
        return {}

    def _variadic_fwd(model, batch_data, **kwargs):
        return {}

    def _legacy_fwd(model, batch_data):
        return {}

    for wrapped in (
        staticmethod(functools.partial(_explicit_fwd, ctx="bound")),
        staticmethod(functools.partial(_variadic_fwd, ctx="bound")),
        _alternating_prebound_fwd_wrapper(),
    ):
        task = _Task()
        task.batch_forward = wrapped
        with pytest.raises(ValueError, match="already pre-bound via functools.partial"):
            resolve_batch_forward_accepts_ctx(task)

    class _ClassMethodPreboundTask:
        batch_forward = classmethod(functools.partial(_explicit_fwd, ctx="bound"))

    with pytest.raises(ValueError, match="already pre-bound via functools.partial"):
        resolve_batch_forward_accepts_ctx(_ClassMethodPreboundTask())

    # middleware_bspm_support-style instance-level staticmethod without prebound ctx still returns False.
    plain_task = _Task()
    plain_task.batch_forward = staticmethod(_legacy_fwd)
    assert resolve_batch_forward_accepts_ctx(plain_task) is False


@pytest.mark.parametrize(
    "method",
    [
        lambda model, batch_data: {},
        lambda m, b: {},
        lambda model, batch_data, **meta: {},
        lambda model, batch_data, **ctx: {},
        lambda model, batch_data, *, context=None: {},
        lambda model, ctx, /: {},
    ],
)
def test_resolve_batch_forward_accepts_ctx_returns_false_for_legacy_signatures(method):
    task = _Task()
    task.batch_forward = method
    assert resolve_batch_forward_accepts_ctx(task) is False


@pytest.mark.parametrize(
    "method",
    [
        lambda model, batch_data, *, ctx: {},
        lambda model, batch_data, *, ctx=None: {},
        lambda model, batch_data, ctx: {},
        lambda model, batch_data, ctx=None: {},
        lambda model, batch_data, *, ctx, **meta: {},
        lambda m, b, *, ctx: {},
    ],
)
def test_resolve_batch_forward_accepts_ctx_returns_true_for_explicit_ctx(method):
    task = _Task()
    task.batch_forward = method
    assert resolve_batch_forward_accepts_ctx(task) is True


def test_resolve_batch_forward_accepts_ctx_supports_descriptors_callables_partial_and_mocks():
    class _StaticTask:
        @staticmethod
        def batch_forward(model, batch_data, *, ctx):
            return {}

    class _ClassMethodTask:
        @classmethod
        def batch_forward(cls, model, batch_data, *, ctx):
            return {}

    class _CallableObj:
        def __call__(self, model, batch_data, *, ctx):
            return {}

    assert resolve_batch_forward_accepts_ctx(_StaticTask()) is True
    assert resolve_batch_forward_accepts_ctx(_ClassMethodTask()) is True

    callable_task = _Task()
    callable_task.batch_forward = _CallableObj()
    assert resolve_batch_forward_accepts_ctx(callable_task) is True

    def _with_extra(model, batch_data, *, ctx, scale=1.0):
        return {}

    partial_task = _Task()
    partial_task.batch_forward = functools.partial(_with_extra, scale=2.0)
    assert resolve_batch_forward_accepts_ctx(partial_task) is True

    monkey_task = _StaticTask()
    monkey_task.batch_forward = lambda model, batch_data: {}
    assert resolve_batch_forward_accepts_ctx(monkey_task) is False

    def _legacy(model, batch_data):
        return {}

    spec_mock_task = _Task()
    spec_mock_task.batch_forward = Mock(spec=_legacy)
    assert resolve_batch_forward_accepts_ctx(spec_mock_task) is False


@pytest.mark.parametrize(
    ("method", "match"),
    [
        (lambda model: {}, "too many positional arguments"),
        (lambda model, ctx: {}, "multiple values for argument 'ctx'"),
        (lambda model, batch_data, extra: {}, "missing a required argument: 'extra'"),
        (lambda model, batch_data, *, context: {}, "missing a required keyword-only argument: 'context'"),
        (lambda model, batch_data, ctx=None, /: {}, "positional-only parameter 'ctx'"),
        (
            functools.partial(lambda model, batch_data, *, ctx=None: {}, ctx="bound"),
            "already pre-bound via functools.partial",
        ),
        (
            functools.partial(lambda model, batch_data, **kwargs: {}, ctx="bound"),
            "already pre-bound via functools.partial",
        ),
        (
            functools.partial(lambda model, batch_data: {}, ctx="bound"),
            "already pre-bound via functools.partial",
        ),
        (_nested_prebound_fwd_ctx_partial(), "already pre-bound via functools.partial"),
    ],
)
def test_resolve_batch_forward_accepts_ctx_rejects_invalid_signatures(method, match):
    task = _Task()
    task.batch_forward = method
    with pytest.raises(ValueError, match=match):
        resolve_batch_forward_accepts_ctx(task)


def test_resolve_batch_forward_accepts_ctx_rejects_non_callable():
    task = _Task()
    task.batch_forward = "not_callable"
    with pytest.raises(ValueError, match="must be callable"):
        resolve_batch_forward_accepts_ctx(task)


@pytest.mark.parametrize(("fwd_ctx", "loss_ctx"), [(False, False), (True, False), (False, True), (True, True)])
def test_resolve_batch_context_usage_combinations(fwd_ctx, loss_ctx):
    task = _Task()
    task.batch_forward = (lambda m, b, *, ctx: {}) if fwd_ctx else (lambda m, b: {})
    task.batch_loss = (lambda o, b, lf, *, ctx: {}) if loss_ctx else (lambda o, b, lf: {})
    usage = resolve_batch_context_usage(task)
    assert usage == BatchContextUsage(forward=fwd_ctx, loss=loss_ctx)
    assert not hasattr(usage, "any")


def test_resolve_batch_context_usage_include_loss_false_skips_loss_inspection():
    task = _Task()
    task.batch_forward = lambda m, b, *, ctx: {}
    task.batch_loss = "not_callable"
    assert resolve_batch_context_usage(task, include_loss=False) == BatchContextUsage(forward=True, loss=False)


def test_resolve_ctx_hooks_traverse_transparent_wrappers_and_cycles():
    def _explicit_fwd(model, batch_data, *, ctx=None):
        return {}

    def _variadic_fwd(model, batch_data, **kwargs):
        return {}

    def _legacy_fwd(model, batch_data):
        return {}

    def _explicit_loss(out, batch_data, loss_fn, *, ctx=None):
        return {}

    def _wraps_partial(fn):
        @functools.wraps(fn)
        def _inner(*args, **kwargs):
            return fn(*args, **kwargs)

        return _inner

    for wrapped in (
        torch.enable_grad()(functools.partial(_explicit_fwd, ctx="custom")),
        torch.enable_grad()(functools.partial(_variadic_fwd, ctx="custom")),
        _wraps_partial(functools.partial(_explicit_fwd, ctx="custom")),
    ):
        task = _Task()
        task.batch_forward = wrapped
        with pytest.raises(ValueError, match="already pre-bound via functools.partial"):
            resolve_batch_forward_accepts_ctx(task)

    loss_task = _Task()
    loss_task.batch_loss = torch.enable_grad()(functools.partial(_explicit_loss, ctx="custom"))
    with pytest.raises(ValueError, match="already pre-bound via functools.partial"):
        resolve_batch_loss_accepts_ctx(loss_task)

    valid_legacy = _Task()
    valid_legacy.batch_forward = torch.enable_grad()(_legacy_fwd)
    assert resolve_batch_forward_accepts_ctx(valid_legacy) is False

    valid_ctx = _Task()
    valid_ctx.batch_forward = torch.enable_grad()(_explicit_fwd)
    assert resolve_batch_forward_accepts_ctx(valid_ctx) is True

    # Cyclic __wrapped__ terminates safely without infinite recursion.
    class _CyclicCallable:
        def __call__(self, *args, **kwargs):
            return {}

    a, b = _CyclicCallable(), _CyclicCallable()
    a.__wrapped__ = b
    b.__wrapped__ = a
    cyclic_task = _Task()
    cyclic_task.batch_forward = a
    assert resolve_batch_forward_accepts_ctx(cyclic_task) is False

    # Unwrapped Mock() and Mock(spec=fn) stay safe without infinite child-mock creation.
    mock_task = _Task()
    mock_task.batch_forward = Mock()
    assert resolve_batch_forward_accepts_ctx(mock_task) is False
    mock_task.batch_forward = Mock(spec=_legacy_fwd)
    assert resolve_batch_forward_accepts_ctx(mock_task) is False


def test_resolve_ctx_hooks_handle_slotted_property_wrappers_and_partial_spec_mock():
    def _explicit_fwd(model, batch_data, *, ctx=None):
        return {}

    def _variadic_fwd(model, batch_data, **kwargs):
        return {}

    def _legacy_fwd(model, batch_data, scale=1):
        return {}

    def _explicit_loss(out, batch_data, loss_fn, *, ctx=None):
        return {}

    def _variadic_loss(out, batch_data, loss_fn, **kwargs):
        return {}

    @dataclasses.dataclass(slots=True)
    class _SlottedWrapper:
        __wrapped__: object

        def __call__(self, *args, **kwargs):
            return self.__wrapped__(*args, **kwargs)

    class _PropertyWrapper:
        def __init__(self, target):
            self._target = target

        @property
        def __wrapped__(self):
            return self._target

        def __call__(self, *args, **kwargs):
            return self._target(*args, **kwargs)

    class _PartialSubclass(functools.partial):
        pass

    # 1 & 2: slotted and property transparent wrappers around keyword-prebound partial.
    for wrapper_cls in (_SlottedWrapper, _PropertyWrapper):
        for fn in (_explicit_fwd, _variadic_fwd):
            task = _Task()
            task.batch_forward = wrapper_cls(functools.partial(fn, ctx="custom"))
            with pytest.raises(ValueError, match="already pre-bound via functools.partial"):
                resolve_batch_forward_accepts_ctx(task)
        for fn in (_explicit_loss, _variadic_loss):
            task = _Task()
            task.batch_loss = wrapper_cls(functools.partial(fn, ctx="custom"))
            with pytest.raises(ValueError, match="already pre-bound via functools.partial"):
                resolve_batch_loss_accepts_ctx(task)

    # 3: staticmethod -> slotted wrapper -> functools.partial subclass with ctx= prebound.
    sub_task = _Task()
    sub_task.batch_forward = staticmethod(_SlottedWrapper(_PartialSubclass(_explicit_fwd, ctx="custom")))
    with pytest.raises(ValueError, match="already pre-bound via functools.partial"):
        resolve_batch_forward_accepts_ctx(sub_task)

    # 4: valid slotted/property wrappers around unbound callables.
    for wrapper_cls in (_SlottedWrapper, _PropertyWrapper):
        ctx_task = _Task()
        ctx_task.batch_forward = wrapper_cls(_explicit_fwd)
        assert resolve_batch_forward_accepts_ctx(ctx_task) is True

        legacy_task = _Task()
        legacy_task.batch_forward = wrapper_cls(_legacy_fwd)
        assert resolve_batch_forward_accepts_ctx(legacy_task) is False

    # 5: Mock(spec=functools.partial(...)) must not spoof real partial type.
    mock_partial_task = _Task()
    mock_partial_task.batch_forward = Mock(spec=functools.partial(_legacy_fwd, scale=2))
    assert resolve_batch_forward_accepts_ctx(mock_partial_task) is False


def test_forward_batch_propagates_user_type_error_without_retry():
    calls = 0

    class _TypeErrorForwardTask:
        def pre_batch_forward(self, batch_data):
            return batch_data

        def batch_forward(self, model, batch_data, *, ctx):
            nonlocal calls
            calls += 1
            raise TypeError("user batch_forward failure")

    ctx = BatchContext(stage=Stage.INFER, batch_index=0, total_batches=None)
    with pytest.raises(TypeError, match="user batch_forward failure"):
        forward_batch(_TypeErrorForwardTask(), "model", {"x": 1}, ctx=ctx)
    assert calls == 1
