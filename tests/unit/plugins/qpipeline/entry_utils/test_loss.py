"""Unit tests for built-in qpipeline loss catalog, hyperparameters, and FocalLoss safety."""

import warnings

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import qqtools as qt
from qqtools.plugins.qpipeline._loss_catalog import (
    ALIAS_TO_CANONICAL,
    CANONICAL_LOSS_PARAMS,
    COMPOSITE_ALIASES,
    LEAF_LOSS_NAMES,
    is_composite_loss_name,
    resolve_leaf_loss_name,
)
from qqtools.plugins.qpipeline.entry_utils.loss import (
    _REDUCTION_FACTORIES,
    _SUPPORTED_REDUCTION_TYPES,
    ComboLoss,
    DDPMeanReducedLoss,
    FocalLoss,
    bind_training_loss,
    parse_comboloss_params,
    parse_loss_name,
    prepare_loss,
)
from qqtools.plugins.qpipeline.entry_utils.type_qconfig import (
    DataLoaderConfig,
    EarlyStopConfig,
    OptimConfig,
    OptimizerParamsConfig,
    RunnerConfig,
    TaskConfig,
    qConfig,
)


def test_catalog_and_runtime_factories_stay_in_sync():
    assert set(CANONICAL_LOSS_PARAMS) == set(_REDUCTION_FACTORIES) | {"rmse"}
    assert _SUPPORTED_REDUCTION_TYPES == frozenset(_REDUCTION_FACTORIES.values())
    assert set(LEAF_LOSS_NAMES) == set(ALIAS_TO_CANONICAL)
    assert not (set(LEAF_LOSS_NAMES) & set(COMPOSITE_ALIASES))
    for alias in COMPOSITE_ALIASES:
        assert is_composite_loss_name(alias)
        assert is_composite_loss_name(alias.upper())


def test_single_loss_hyperparameters_and_distinguishing_huber_vs_smooth_l1():
    huber = parse_loss_name("Huber", loss_params={"delta": 0.2})
    smooth = parse_loss_name("smooth_l1", loss_params={"beta": 0.25})
    smooth_zero = parse_loss_name("smooth_l1", loss_params={"beta": 0.0})
    ce = parse_loss_name("CROSS_ENTROPY", loss_params={"label_smoothing": 0.1})
    focal = parse_loss_name("FOCAL_LOSS", loss_params={"alpha": 0.25, "gamma": 3.0})

    assert isinstance(huber, nn.HuberLoss) and huber.delta == pytest.approx(0.2)
    assert isinstance(smooth, nn.SmoothL1Loss) and smooth.beta == pytest.approx(0.25)
    assert isinstance(smooth_zero, nn.SmoothL1Loss) and smooth_zero.beta == 0.0
    assert isinstance(ce, nn.CrossEntropyLoss) and ce.label_smoothing == pytest.approx(0.1)
    assert isinstance(focal, FocalLoss)
    assert focal.alpha == pytest.approx(0.25)
    assert focal.gamma == pytest.approx(3.0)

    # Residual 0.5 distinguishes Huber(delta=0.2) from SmoothL1(beta=0.25).
    pred = torch.tensor([0.5], dtype=torch.float64)
    target = torch.tensor([0.0], dtype=torch.float64)
    torch.testing.assert_close(huber(pred, target), nn.HuberLoss(delta=0.2)(pred, target))
    torch.testing.assert_close(smooth(pred, target), nn.SmoothL1Loss(beta=0.25)(pred, target))
    assert not torch.isclose(huber(pred, target), smooth(pred, target))
    torch.testing.assert_close(smooth_zero(pred, target), nn.L1Loss()(pred, target))

    # Standalone DDP retains DDPMeanReducedLoss(sum) with configured params.
    huber_ddp = parse_loss_name("huber", dpp=True, loss_params={"delta": 0.2})
    assert isinstance(huber_ddp, DDPMeanReducedLoss)
    assert isinstance(huber_ddp.loss_fn, nn.HuberLoss)
    assert huber_ddp.loss_fn.reduction == "sum"
    assert huber_ddp.loss_fn.delta == pytest.approx(0.2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_focal_fractional_gamma_saturated_logits_have_finite_gradients(dtype, reduction):
    logits = torch.tensor([[100.0, -100.0], [1.0, 0.0]], dtype=dtype, requires_grad=True)
    targets = torch.tensor([0, 0], dtype=torch.long)

    loss_fn = FocalLoss(alpha=0.5, gamma=0.5, reduction=reduction)
    out = loss_fn(logits, targets)
    scalar = out.sum() if reduction == "none" else out
    assert torch.isfinite(scalar).all()
    grad = torch.autograd.grad(scalar, logits)[0]
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad[0], torch.zeros_like(grad[0]))

    # Ordinary entry matches independent FP64 reference.
    ref_logits = torch.tensor([[1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    ref_ce = F.cross_entropy(ref_logits, torch.tensor([0]), reduction="none")
    ref_val = 0.5 * ref_ce * (1.0 - torch.exp(-ref_ce)).pow(0.5)
    if reduction == "mean":
        ref_val = ref_val / 2.0
    ref_grad = torch.autograd.grad(ref_val.sum(), ref_logits)[0]
    tol = 2e-2 if dtype is torch.bfloat16 else (2e-3 if dtype is torch.float16 else 1e-6)
    torch.testing.assert_close(grad[1].to(torch.float64), ref_grad[0], atol=tol, rtol=tol)


def test_focal_fractional_gamma_tiny_positive_ce_avoids_grad_overflow():
    targets = torch.softmax(torch.tensor([[100.0, 0.0]], dtype=torch.float32), dim=-1)
    standalone = parse_loss_name("focal", dpp=False, loss_params={"alpha": 1.0, "gamma": 0.05})
    local_bound = bind_training_loss(standalone, distributed=False)
    ddp_bound = bind_training_loss(
        parse_loss_name("focal", dpp=True, loss_params={"alpha": 1.0, "gamma": 0.05}),
        distributed=True,
    )

    for loss_fn in (standalone, local_bound, ddp_bound):
        logits = torch.tensor([[20.0, 0.0]], dtype=torch.float32, requires_grad=True)
        out = loss_fn(logits, targets)
        assert torch.isfinite(out).all()
        grad = torch.autograd.grad(out, logits)[0]
        assert torch.isfinite(grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_focal_default_gamma_preserves_legacy_arithmetic(dtype):
    logits = torch.tensor([[3.0, 0.0], [0.2, 0.8]], dtype=dtype, requires_grad=True)
    targets = torch.tensor([0, 1], dtype=torch.long)

    actual = FocalLoss(alpha=1.0, gamma=2.0, reduction="mean")(logits, targets)
    actual_grad = torch.autograd.grad(actual, logits)[0]

    ref_logits = logits.detach().clone().requires_grad_(True)
    ce = F.cross_entropy(ref_logits, targets, reduction="none")
    pt = torch.exp(-ce)
    expected = (1.0 * (1 - pt) ** 2.0 * ce).mean()
    expected_grad = torch.autograd.grad(expected, ref_logits)[0]

    assert torch.equal(actual, expected)
    assert torch.equal(actual_grad, expected_grad)


def test_focal_gamma_zero_includes_ignored_positions_in_mean_denominator():
    logits = torch.tensor([[1.0, 0.0], [0.2, 0.8]], dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0, -100], dtype=torch.long)

    focal = FocalLoss(alpha=0.5, gamma=0.0, reduction="mean")
    expected = (0.5 * F.cross_entropy(logits, targets, reduction="none")).mean()
    torch.testing.assert_close(focal(logits, targets), expected)
    # Distinct from native CE mean (which excludes ignored positions).
    ce_native = 0.5 * nn.CrossEntropyLoss()(logits, targets)
    assert not torch.isclose(focal(logits, targets), ce_native)


def test_comboloss_is_frozen_and_emits_single_future_warning():
    # 1. prepare_loss with comboloss emits exactly 1 FutureWarning (QQTOOLS-COMPAT-0049)
    args = qt.qDict(
        {
            "distributed": False,
            "optim": {
                "loss": "ComboLoss",
                "loss_params": {
                    "dipole": "mae",
                    "energy": ["mse", 1.0],
                    "penalty": ["l1", -0.5],
                    "reduction": ["mse", 0.1],
                },
            },
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        combo = prepare_loss(args)
    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future_warnings) == 1
    assert "1.6.0" in str(future_warnings[0].message)
    assert isinstance(combo, ComboLoss)
    assert isinstance(combo.loss_fns["dipole"], nn.L1Loss)
    assert isinstance(combo.loss_fns["energy"], nn.MSELoss)
    assert combo.loss_weights == {"dipole": 1.0, "energy": 1.0, "penalty": -0.5, "reduction": 0.1}

    # Rebinding an existing ComboLoss via bind_training_loss does not re-emit the deprecation warning.
    with warnings.catch_warnings(record=True) as bind_caught:
        warnings.simplefilter("always")
        bind_training_loss(combo, distributed=False)
    assert not [w for w in bind_caught if issubclass(w.category, FutureWarning)]

    # 2. parse_comboloss_params emits exactly 1 FutureWarning
    with warnings.catch_warnings(record=True) as caught_parse:
        warnings.simplefilter("always")
        parsed = parse_comboloss_params({"a": ["mse", 1.0]})
    assert len([w for w in caught_parse if issubclass(w.category, FutureWarning)]) == 1
    assert isinstance(parsed, ComboLoss)

    # 3. Direct ComboLoss() emits exactly 1 FutureWarning
    with warnings.catch_warnings(record=True) as caught_direct:
        warnings.simplefilter("always")
        ComboLoss({"a": nn.MSELoss()}, {"a": 1.0})
    assert len([w for w in caught_direct if issubclass(w.category, FutureWarning)]) == 1

    # 4. Frozen comboloss does NOT accept structured dict entries
    with pytest.warns(FutureWarning, match="1.6.0"), pytest.raises(TypeError, match="string loss name"):
        parse_comboloss_params({"force": {"name": "huber", "weight": 0.5, "params": {"delta": 0.2}}})

    # 5. Public lazy exports attribute warnings to distinct caller lines under Python's default filter
    import qqtools.plugins.qpipeline as qpipeline

    with warnings.catch_warnings(record=True) as public_caught:
        warnings.simplefilter("default")
        qpipeline.prepare_loss(args)
        qpipeline.prepare_loss(args)
        qpipeline.parse_comboloss_params({"a": ["mse", 1.0]})
        qpipeline.parse_comboloss_params({"a": ["mse", 1.0]})
    public_future = [w for w in public_caught if issubclass(w.category, FutureWarning)]
    assert len(public_future) == 4
    assert all(w.filename == __file__ for w in public_future)
    assert len({w.lineno for w in public_future}) == 4


def test_comboloss_warning_attribution_through_pipeline_and_create_pipeline(monkeypatch):
    import qqtools.plugins.qpipeline as qpipeline
    import qqtools.plugins.qpipeline.entry as pipeline_entry
    import qqtools.plugins.qpipeline.qpipeline as qpipeline_mod
    from qqtools.plugins.qpipeline.task.qtask import qTaskBase

    class _NoopLogger:
        def __init__(self, *args, **kwargs):
            pass

        def info(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

    monkeypatch.setattr(qpipeline_mod.qPipeline, "prepare_env", staticmethod(lambda _args: None))
    monkeypatch.setattr(qpipeline_mod, "ConsoleLogger", _NoopLogger)

    class _DummyTask(qTaskBase):
        def batch_forward(self, model, batch_data):
            return model(batch_data)

        def batch_loss(self, out, batch_data, loss_fn):
            return {}

        def batch_metric(self, out, batch_data):
            return {}

        def post_metrics_to_value(self, result):
            return 0.0

    def _make_args() -> qt.qDict:
        return qt.qDict(
            {
                "seed": 42,
                "log_dir": None,
                "device": "cpu",
                "distributed": False,
                "ddp_detect": False,
                "rank": 0,
                "test": False,
                "optim": {"loss": "comboloss", "loss_params": {"energy": ["mse", 1.0]}},
            }
        )

    class _DummyPipeline(qpipeline.qPipeline):
        @staticmethod
        def prepare_task(args):
            return _DummyTask()

        @staticmethod
        def prepare_model(args):
            return nn.Identity()

    with warnings.catch_warnings(record=True) as pipe_caught:
        warnings.simplefilter("default")
        _DummyPipeline(_make_args(), mode="train")
        _DummyPipeline(_make_args(), mode="train")
    pipe_future = [w for w in pipe_caught if issubclass(w.category, FutureWarning)]
    assert len(pipe_future) == 2
    assert all(w.filename == __file__ for w in pipe_future)
    assert len({w.lineno for w in pipe_future}) == 2

    monkeypatch.setattr(pipeline_entry, "prepare_cmd_args", _make_args)
    with warnings.catch_warnings(record=True) as entry_caught:
        warnings.simplefilter("default")
        qpipeline.create_pipeline(lambda _a: nn.Identity(), lambda _a: _DummyTask())
        qpipeline.create_pipeline(lambda _a: nn.Identity(), lambda _a: _DummyTask())
    entry_future = [w for w in entry_caught if issubclass(w.category, FutureWarning)]
    assert len(entry_future) == 2
    assert all(w.filename == __file__ for w in entry_future)
    assert len({w.lineno for w in entry_future}) == 2


def test_prepare_loss_multihead_dict_and_dataclass_and_strict_qdict():
    strict_args = qt.qDict(
        {
            "distributed": False,
            "optim": {
                "loss": {
                    "energy": "mse",
                    "force": {"name": "smooth_l1", "params": {"beta": 0.25}},
                    "training": "l1",  # plain dict head is not bound by ModuleDict restrictions
                }
            },
        },
        allow_notexist=False,
    )
    losses = prepare_loss(strict_args)
    assert isinstance(losses["energy"], nn.MSELoss)
    assert isinstance(losses["force"], nn.SmoothL1Loss)
    assert losses["force"].beta == pytest.approx(0.25)
    assert isinstance(losses["training"], nn.L1Loss)

    # Works with OptimConfig / qConfig dataclasses as well.
    cfg = qConfig(
        seed=42,
        log_dir="./logs",
        optim=OptimConfig(
            loss="huber",
            loss_params={"delta": 0.3},
            optimizer="adamw",
            optimizer_params=OptimizerParamsConfig(lr=1e-3),
        ),
        runner=RunnerConfig(early_stop=EarlyStopConfig(patience=5)),
        task=TaskConfig(dataset="d", dataloader=DataLoaderConfig(batch_size=8)),
        distributed=False,
    )
    huber = prepare_loss(cfg)
    assert isinstance(huber, nn.HuberLoss) and huber.delta == pytest.approx(0.3)


@pytest.mark.parametrize("reserved", ["reduction", "size_average", "reduce"])
def test_reserved_reduction_keys_rejected_everywhere(reserved):
    with pytest.raises(ValueError, match="framework-managed"):
        parse_loss_name("huber", loss_params={reserved: "sum"})
    args = qt.qDict({"distributed": False, "optim": {"loss": {"force": {"name": "huber", "params": {reserved: 1}}}}})
    with pytest.raises(ValueError, match="framework-managed"):
        prepare_loss(args)


@pytest.mark.parametrize(
    ("name", "params", "exc_type"),
    [
        ("mse", {"delta": 1.0}, ValueError),
        ("ce", {"ignore_index": -1}, ValueError),
        ("huber", {"delta": 0.0}, ValueError),
        ("huber", {"delta": -1.0}, ValueError),
        ("huber", {"delta": True}, ValueError),
        ("huber", {"delta": float("nan")}, ValueError),
        ("huber", {"delta": float("inf")}, ValueError),
        ("smooth_l1", {"beta": -0.1}, ValueError),
        ("ce", {"label_smoothing": -0.1}, ValueError),
        ("ce", {"label_smoothing": 1.1}, ValueError),
        ("focal", {"alpha": 0.0}, ValueError),
        ("focal", {"gamma": -0.5}, ValueError),
        ("huber", [], TypeError),
        ("huber", False, TypeError),
        ("huber", 0, TypeError),
        ("huber", "", TypeError),
        ("rmse", {"delta": 1.0}, ValueError),
    ],
)
def test_invalid_loss_params_fail_fast(name, params, exc_type):
    with pytest.raises(exc_type):
        parse_loss_name(name, loss_params=params)


def test_rmse_invalid_params_vs_ddp_not_implemented():
    with pytest.raises(ValueError, match="Unsupported parameter"):
        parse_loss_name("rmse", dpp=True, loss_params={"delta": 1.0})
    with pytest.raises(NotImplementedError, match="rmse is not supported in DDP"):
        parse_loss_name("rmse", dpp=True)


def test_nested_comboloss_and_malformed_containers_rejected():
    for alias in COMPOSITE_ALIASES:
        with pytest.raises(ValueError, match="cannot nest composite loss"):
            resolve_leaf_loss_name(alias)
        with pytest.warns(FutureWarning, match="1.6.0"), pytest.raises(ValueError, match="cannot nest composite loss"):
            parse_comboloss_params({"a": [alias, 1.0]})
        with pytest.raises(ValueError, match="cannot nest composite loss"):
            prepare_loss(qt.qDict({"distributed": False, "optim": {"loss": {"a": alias}}}))

    # Malformed multi-head dict entries & top-level loss_params conflicts
    for bad_optim in [
        {"loss": {}},
        {"loss": {"a": {"name": "huber", "weight": 0.5}}},
        {"loss": {"a": {"name": "huber", "delta": 0.1}}},
        {"loss": {"a": {"params": {"delta": 0.1}}}},
        {"loss": {"a": "mse"}, "loss_params": {"delta": 0.1}},
        {"loss": {"a": "mse"}, "loss_params": []},
    ]:
        with pytest.raises((ValueError, TypeError)):
            prepare_loss(qt.qDict({"distributed": False, "optim": bad_optim}))

    # Empty dict loss_params or None is accepted for multi-head dict
    ok_empty = prepare_loss(qt.qDict({"distributed": False, "optim": {"loss": {"a": "mse"}, "loss_params": {}}}))
    ok_none = prepare_loss(qt.qDict({"distributed": False, "optim": {"loss": {"a": "mse"}, "loss_params": None}}))
    assert isinstance(ok_empty["a"], nn.MSELoss)
    assert isinstance(ok_none["a"], nn.MSELoss)
