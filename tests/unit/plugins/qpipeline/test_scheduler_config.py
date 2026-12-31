import json
import math

import pytest
import torch

import qqtools as qt
from qqtools.plugins.qpipeline.entry_utils.scheduler import (
    CANONICAL_SCHEDULER_NAMES,
    SCHEDULER_GETTERS,
    NullOptimizer,
    SchedulerConfig,
    WarmupConfig,
    build_null_scheduler,
    get_cosine_annealing_lr,
    get_expr_lr,
    get_lambda_lr,
    get_multi_step_lr,
    get_reduce_lr_on_plateau,
    get_step_lr,
    prepare_scheduler,
    qSafeExprLR,
    qWarmupScheduler,
)
from qqtools.torch.nn import DoNothing


def test_warmup_config_rejects_invalid_factor() -> None:
    with pytest.raises(ValueError):
        WarmupConfig(steps=10, epochs=0, initial_factor=1.2)


def test_scheduler_config_rejects_unknown_name() -> None:
    with pytest.raises(ValueError):
        SchedulerConfig(name="invalid", params={})


def test_get_lambda_lr_rejects_expression_that_cannot_be_evaluated() -> None:
    with pytest.warns(FutureWarning, match=r"1\.6\.0") as record:
        with pytest.raises(ValueError, match="Failed to evaluate lr_lambda string"):
            get_lambda_lr({"lr_lambda": "lambda epoch: ("}, object())

    assert len(record) == 1
    message = str(record[0].message)
    assert "eval()" in message
    assert "trusted inputs" in message


def test_get_lambda_lr_warns_for_string_callable_and_callable_list() -> None:
    model = torch.nn.Linear(2, 1)

    opt_str = torch.optim.SGD(model.parameters(), lr=1.0e-3)
    with pytest.warns(FutureWarning, match=r"1\.6\.0") as rec_str:
        sched_str = get_lambda_lr({"lr_lambda": "lambda epoch: 0.95 ** epoch"}, opt_str)
    assert isinstance(sched_str, torch.optim.lr_scheduler.LambdaLR)
    assert len(rec_str) == 1
    assert "eval()" in str(rec_str[0].message)
    assert "trusted inputs" in str(rec_str[0].message)

    opt_fn = torch.optim.SGD(model.parameters(), lr=1.0e-3)
    with pytest.warns(FutureWarning, match=r"1\.6\.0") as rec_fn:
        sched_fn = get_lambda_lr({"lr_lambda": lambda epoch: 0.95**epoch}, opt_fn)
    assert isinstance(sched_fn, torch.optim.lr_scheduler.LambdaLR)
    assert len(rec_fn) == 1
    assert "eval()" not in str(rec_fn[0].message)
    assert "trusted inputs" not in str(rec_fn[0].message)

    opt_list = torch.optim.SGD(model.parameters(), lr=1.0e-3)
    with pytest.warns(FutureWarning, match=r"1\.6\.0") as rec_list:
        sched_list = get_lambda_lr({"lr_lambda": [lambda epoch: 0.95**epoch]}, opt_list)
    assert isinstance(sched_list, torch.optim.lr_scheduler.LambdaLR)
    assert len(rec_list) == 1
    assert "eval()" not in str(rec_list[0].message)
    assert "trusted inputs" not in str(rec_list[0].message)


def test_get_lambda_lr_does_not_eval_list_of_strings() -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-3)

    with pytest.warns(FutureWarning, match=r"1\.6\.0") as record:
        with pytest.raises((TypeError, ValueError)):
            get_lambda_lr({"lr_lambda": ["lambda epoch: 0.95 ** epoch"]}, optimizer)

    assert len(record) == 1
    message = str(record[0].message)
    assert "eval()" not in message
    assert "trusted inputs" not in message


def test_get_lambda_lr_warns_before_missing_key_error() -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-3)

    with pytest.warns(FutureWarning, match=r"1\.6\.0") as record:
        with pytest.raises(KeyError, match="lr_lambda"):
            get_lambda_lr({}, optimizer)

    assert len(record) == 1
    message = str(record[0].message)
    assert "eval()" not in message
    assert "trusted inputs" not in message


def test_get_lambda_lr_warning_mentions_standard_expr() -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-3)

    with pytest.warns(FutureWarning, match=r"1\.6\.0") as record:
        with pytest.raises(KeyError, match="lr_lambda"):
            get_lambda_lr({}, optimizer)

    message = str(record[0].message)
    assert "scheduler 'expr'" in message
    assert "T_max" in message


def test_get_lambda_lr_does_not_persist_expr_and_preserves_live_restore_descriptor() -> None:
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_setup import build_standard_restore_scheduler_descriptor

    def _make_wrapped(expr: str) -> qWarmupScheduler:
        opt = _make_sgd((1.0,))
        with pytest.warns(FutureWarning, match=r"1\.6\.0"):
            main = get_lambda_lr({"lr_lambda": expr}, opt)
        return qWarmupScheduler(opt, warmup_steps=0, warmup_factor=1.0, main_scheduler=main)

    saved = _make_wrapped("lambda s: 1.0")
    assert not hasattr(saved.main_scheduler, "_qqtools_lr_lambda_expr")
    ckpt_state = saved.state_dict()
    assert "_qqtools_lr_lambda_expr" not in ckpt_state["main"]

    sched_a = _make_wrapped("lambda s: 0.5 ** s")
    sched_b = _make_wrapped("lambda s: 0.9 ** s")
    assert build_standard_restore_scheduler_descriptor(sched_a) != build_standard_restore_scheduler_descriptor(sched_b)

    sched_a.load_state_dict(ckpt_state)
    sched_b.load_state_dict(ckpt_state)
    assert build_standard_restore_scheduler_descriptor(sched_a) != build_standard_restore_scheduler_descriptor(sched_b)


def _make_sgd(lrs=(1.0,)):
    params = [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr} for lr in lrs]
    return torch.optim.SGD(params)


@pytest.mark.parametrize(
    ("expr", "fn"),
    [
        ("1 - sqrt(u)", lambda u: 1.0 - math.sqrt(u)),
        ("1 / sqrt(1 + 9 * u)", lambda u: 1.0 / math.sqrt(1.0 + 9.0 * u)),
        ("exp(-5 * u)", lambda u: math.exp(-5.0 * u)),
    ],
)
def test_safe_expr_lr_exact_steps_and_clamp(expr: str, fn) -> None:
    assert CANONICAL_SCHEDULER_NAMES["expr"] == "qSafeExprLR"
    assert SCHEDULER_GETTERS["expr"] is get_expr_lr

    optimizer = _make_sgd((2.0, 0.5))
    scheduler = get_expr_lr({"expr": expr, "T_max": 4}, optimizer)
    assert isinstance(scheduler, qSafeExprLR)

    for step in range(4):
        u = step / 4.0
        expected = [2.0 * fn(u), 0.5 * fn(u)]
        assert scheduler.get_last_lr() == pytest.approx(expected)
        assert [g["lr"] for g in optimizer.param_groups] == pytest.approx(expected)
        optimizer.step()
        scheduler.step()

    # Step == T_max and step > T_max clamp u = 1.0
    expected_end = [2.0 * fn(1.0), 0.5 * fn(1.0)]
    for _ in range(3):
        assert scheduler.get_last_lr() == pytest.approx(expected_end)
        optimizer.step()
        scheduler.step()


def test_safe_expr_lr_zero_base_lr() -> None:
    optimizer = _make_sgd((0.0,))
    scheduler = get_expr_lr({"expr": "1 - sqrt(u)", "T_max": 3}, optimizer)
    for _ in range(4):
        assert scheduler.get_last_lr() == [0.0]
        optimizer.step()
        scheduler.step()


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"expr": "1 - u"},
        {"T_max": 4},
        {"expr": "1 - u", "T_max": 4, "eta_min": 0.0},
        {"expr": "1 - u", "T_max": 0},
        {"expr": "1 - u", "T_max": -2},
        {"expr": "1 - u", "T_max": True},
        {"expr": "1 - u", "T_max": 4.0},
        {"expr": 123, "T_max": 4},
        {"expr": "", "T_max": 4},
        {"expr": "a" * 129, "T_max": 4},
        {"expr": "__import__('os')", "T_max": 4},
        {"expr": "u - 1", "T_max": 4},
        {"expr": "1 / (u - 0.5)", "T_max": 4},
    ],
)
def test_get_expr_lr_rejects_invalid_params_without_mutating_optimizer(params) -> None:
    optimizer = _make_sgd((1.0e-3,))
    before = [dict(g) for g in optimizer.param_groups]
    with pytest.raises(ValueError):
        get_expr_lr(params, optimizer)
    after = [dict(g) for g in optimizer.param_groups]
    assert after == before


def test_safe_expr_lr_rejects_scaled_overflow_without_mutating_optimizer() -> None:
    optimizer = _make_sgd((1e308,))
    before = [dict(g) for g in optimizer.param_groups]
    with pytest.raises(ValueError, match="optim.scheduler_params.expr"):
        qSafeExprLR(optimizer, expr="100", T_max=2)
    after = [dict(g) for g in optimizer.param_groups]
    assert after == before


def test_safe_expr_lr_runtime_unsampled_singularity_reports_context() -> None:
    optimizer = _make_sgd((1.0,))
    scheduler = qSafeExprLR(optimizer, expr="1 / abs(2 / 3 - u)", T_max=3)
    # step 0 -> 1 -> 2 hits u = 2/3
    optimizer.step()
    scheduler.step()
    optimizer.step()
    with pytest.raises(ValueError, match=r"expr=.*step=2.*T_max=3.*u="):
        scheduler.step()


def test_safe_expr_lr_state_dict_plain_primitives_and_fail_closed_load() -> None:
    optimizer = _make_sgd((2.0, 0.5))
    scheduler = qSafeExprLR(optimizer, expr="1  -  sqrt( u )", T_max=4)
    optimizer.step()
    scheduler.step()
    saved = scheduler.state_dict()
    assert json.loads(json.dumps(saved)) == saved
    assert saved["curve_expr"] == "1.0 - sqrt(u)"
    assert saved["T_max"] == 4
    assert saved["last_epoch"] == 1

    # Round-trip into a fresh scheduler
    opt2 = _make_sgd((2.0, 0.5))
    sched2 = qSafeExprLR(opt2, expr="1.0", T_max=10)
    sched2.load_state_dict(saved)
    assert sched2.curve_expr == saved["curve_expr"]
    assert sched2.T_max == 4
    assert sched2.last_epoch == 1
    assert sched2.get_lr() == pytest.approx(scheduler.get_lr())

    # Fail-closed rejection leaves sched2 untouched
    before = sched2.state_dict()
    bad_states = [
        "not-a-dict",
        {**saved, "curve_expr": "1 - sqrt(u)"},  # non-canonical
        {**saved, "curve_expr": "__import__('os')"},  # unsafe
        {**saved, "curve_expr": "1.0" + " " * 300},  # too long
        {**saved, "T_max": 0},
        {**saved, "T_max": True},
        {**saved, "last_epoch": -2},
        {**saved, "last_epoch": 1.0},
        {**saved, "base_lrs": [1.0]},  # mismatched count
        {**saved, "base_lrs": [-1.0, 0.5]},  # negative
        {**saved, "curve_expr": "100.0", "base_lrs": [1e308, 0.5]},  # scaled overflow
    ]
    for bad in bad_states:
        with pytest.raises(ValueError):
            sched2.load_state_dict(bad)
        assert sched2.state_dict() == before

    # Single-group scheduler checks exact allowlist & internal PyTorch field validation
    opt1 = _make_sgd((1.0,))
    sched1 = qSafeExprLR(opt1, expr="1.0 - sqrt(u)", T_max=4)
    opt1.step()
    sched1.step()
    saved1 = sched1.state_dict()
    before1 = sched1.state_dict()
    bad_single_states = [
        {**saved1, "optimizer": None},
        {**saved1, "get_lr": 1},
        {**saved1, "_step_count": None},
        {k: v for k, v in saved1.items() if k != "_last_lr"},
        {**saved1, "_last_lr": [0.999]},
        {**saved1, "_last_lr": [float("nan")]},
        {**saved1, "_last_lr": [-0.1]},
        {**saved1, "_last_lr": [0.1, 0.2]},
        {
            **saved1,
            "curve_expr": "1.0 / abs(2.0 / 3.0 - u)",
            "T_max": 3,
            "last_epoch": 2,
            "_last_lr": [1.0],
        },
    ]
    for bad in bad_single_states:
        with pytest.raises(ValueError):
            sched1.load_state_dict(bad)
        assert sched1.state_dict() == before1


@pytest.mark.parametrize("step_on", ["optimizer_step", "valid_end"])
def test_qwarmup_scheduler_wraps_safe_expr_lr(step_on: str) -> None:
    optimizer = _make_sgd((1.0,))
    main = get_expr_lr({"expr": "1 - sqrt(u)", "T_max": 4}, optimizer)
    wrapped = qWarmupScheduler(optimizer, warmup_steps=2, warmup_factor=0.5, main_scheduler=main, step_on=step_on)
    assert wrapped.step_on == step_on

    # Warmup steps
    optimizer.step()
    wrapped.step_after_optimizer_update()
    optimizer.step()
    wrapped.step_after_optimizer_update()
    assert wrapped.current_step == 2

    # Main step
    if step_on == "optimizer_step":
        optimizer.step()
        wrapped.step_after_optimizer_update()
        assert main.last_epoch == 1
    else:
        optimizer.step()
        wrapped.step_after_optimizer_update()
        assert main.last_epoch == 0
        wrapped.step_main()
        assert main.last_epoch == 1

    saved = wrapped.state_dict()
    assert json.loads(json.dumps(saved)) == saved

    opt2 = _make_sgd((1.0,))
    main2 = get_expr_lr({"expr": "1 - sqrt(u)", "T_max": 4}, opt2)
    wrapped2 = qWarmupScheduler(opt2, warmup_steps=2, warmup_factor=0.5, main_scheduler=main2, step_on=step_on)
    wrapped2.load_state_dict(saved)
    assert wrapped2.current_step == wrapped.current_step
    assert main2.last_epoch == main.last_epoch

    # Fail-closed rejection when 'main' or wrapper fields are invalid leaves wrapper untouched
    before_step = wrapped2.current_step
    before_step_on = wrapped2.step_on
    before_warmup = wrapped2.warmup_scheduler.state_dict()
    before_main = wrapped2.main_scheduler.state_dict()
    bad_wrapped_states = [
        {k: v for k, v in saved.items() if k != "main"},
        {"main": saved["main"]},
        {**saved, "main": None},
        {**saved, "main": {**saved["main"], "optimizer": None}},
        {**saved, "main": {**saved["main"], "T_max": 0}},
        {**saved, "main": {**saved["main"], "T_max": 20}, "warmup": 42},
        {**saved, "warmup": None},
        {**saved, "warmup": {**saved["warmup"], "optimizer": None}},
        {**saved, "step_on": "batch_end"},
        {**saved, "step_on": None},
        {**saved, "current_step": -1},
        {**saved, "current_step": 99},
        {**saved, "_is_plateau": True},
    ]
    for bad in bad_wrapped_states:
        with pytest.raises(ValueError):
            wrapped2.load_state_dict(bad)
        assert wrapped2.current_step == before_step
        assert wrapped2.step_on == before_step_on
        assert wrapped2.warmup_scheduler.state_dict() == before_warmup
        assert wrapped2.main_scheduler.state_dict() == before_main
        assert wrapped2.main_scheduler.T_max == 4

    # re_init resets base_lr and last_epoch (and emits QQTOOLS-COMPAT-0044 FutureWarning)
    with pytest.warns(FutureWarning, match=r"1\.6\.0") as re_init_rec:
        wrapped2.re_init(0.25)
    assert len(re_init_rec) == 1
    assert main2.base_lrs == [0.25]
    assert main2.last_epoch == 0
    assert opt2.param_groups[0]["lr"] == pytest.approx(0.25)


def test_qwarmup_re_init_safe_expr_lr_rejects_scaled_overflow() -> None:
    optimizer = _make_sgd((0.5,))
    main = qSafeExprLR(optimizer, expr="1 + u", T_max=4)
    wrapped = qWarmupScheduler(optimizer, warmup_steps=1, warmup_factor=0.5, main_scheduler=main)
    before_base_lrs = list(main.base_lrs)
    before_last_epoch = main.last_epoch
    with pytest.warns(FutureWarning, match=r"1\.6\.0") as re_init_rec:
        with pytest.raises(ValueError, match="optim.scheduler_params.expr"):
            wrapped.re_init(1e308)
    assert len(re_init_rec) == 1
    assert main.base_lrs == before_base_lrs
    assert main.last_epoch == before_last_epoch


@pytest.mark.parametrize(("expr", "post_warmup_lr"), [("u", 0.25), ("2 - u", 1.75)])
def test_qwarmup_safe_expr_lr_preserves_base_lr_and_resumes_mid_warmup(expr: str, post_warmup_lr: float) -> None:
    optimizer = _make_sgd((1.0,))
    main = qSafeExprLR(optimizer, expr=expr, T_max=4)
    wrapped = qWarmupScheduler(optimizer, warmup_steps=2, warmup_factor=0.5, main_scheduler=main)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.5)

    optimizer.step()
    wrapped.step_after_optimizer_update()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.75)
    assert wrapped.current_step == 1
    mid_opt_state = optimizer.state_dict()
    mid_state = wrapped.state_dict()

    optimizer.step()
    wrapped.step_after_optimizer_update()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0)
    assert wrapped.get_lr() == pytest.approx([1.0])
    optimizer.step()
    wrapped.step_after_optimizer_update()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(post_warmup_lr)
    assert wrapped.get_lr() == pytest.approx([post_warmup_lr])

    with pytest.warns(FutureWarning, match=r"1\.6\.0"):
        wrapped.re_init(0.25)
    assert wrapped.get_lr() == pytest.approx([optimizer.param_groups[0]["lr"]])

    opt2 = _make_sgd((1.0,))
    main2 = qSafeExprLR(opt2, expr=expr, T_max=4)
    wrapped2 = qWarmupScheduler(opt2, warmup_steps=2, warmup_factor=0.5, main_scheduler=main2)
    opt2.load_state_dict(mid_opt_state)
    wrapped2.load_state_dict(mid_state)
    assert wrapped2.current_step == 1
    assert wrapped2.get_lr()[0] == pytest.approx(0.75)

    # Reject invalid warmup factors and advanced main state while warmup is incomplete
    before_mid_warmup = wrapped2.warmup_scheduler.state_dict()
    before_mid_main = wrapped2.main_scheduler.state_dict()
    for bad in (
        {**mid_state, "warmup": {**mid_state["warmup"], "start_factor": 0.0}},
        {**mid_state, "warmup": {**mid_state["warmup"], "end_factor": 0.0}},
        {**mid_state, "warmup": {**mid_state["warmup"], "start_factor": 2.0}},
        {**mid_state, "main": {**mid_state["main"], "last_epoch": 2}},
    ):
        with pytest.raises(ValueError):
            wrapped2.load_state_dict(bad)
        assert wrapped2.current_step == 1
        assert wrapped2.warmup_scheduler.state_dict() == before_mid_warmup
        assert wrapped2.main_scheduler.state_dict() == before_mid_main

    opt2.step()
    wrapped2.step_after_optimizer_update()
    assert opt2.param_groups[0]["lr"] == pytest.approx(1.0)
    assert wrapped2.get_lr() == pytest.approx([1.0])
    opt2.step()
    wrapped2.step_after_optimizer_update()
    assert opt2.param_groups[0]["lr"] == pytest.approx(post_warmup_lr)
    assert wrapped2.get_lr() == pytest.approx([post_warmup_lr])

    # valid_end handoff matches optimizer LR before and after first step_main()
    opt3 = _make_sgd((1.0,))
    main3 = qSafeExprLR(opt3, expr=expr, T_max=4)
    wrapped3 = qWarmupScheduler(opt3, warmup_steps=2, warmup_factor=0.5, main_scheduler=main3, step_on="valid_end")
    opt3.step()
    wrapped3.step_after_optimizer_update()
    opt3.step()
    wrapped3.step_after_optimizer_update()
    assert wrapped3.get_lr() == pytest.approx([1.0])
    wrapped3.step_main()
    assert wrapped3.get_lr() == pytest.approx([post_warmup_lr])


def test_getter_defaults_and_plateau_threshold_forwarding() -> None:
    opt_cos = _make_sgd((1.0e-2,))
    cos = get_cosine_annealing_lr({"T_max": 10}, opt_cos)
    assert isinstance(cos, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert cos.eta_min == 0.0

    opt_step = _make_sgd((1.0e-2,))
    step = get_step_lr({"step_size": 5}, opt_step)
    assert isinstance(step, torch.optim.lr_scheduler.StepLR)
    assert step.gamma == pytest.approx(0.1)

    opt_ms = _make_sgd((1.0e-2,))
    ms = get_multi_step_lr({"milestones": [2, 4]}, opt_ms)
    assert isinstance(ms, torch.optim.lr_scheduler.MultiStepLR)
    assert ms.gamma == pytest.approx(0.1)

    opt_p = _make_sgd((1.0e-2,))
    plateau = get_reduce_lr_on_plateau({"factor": 0.5, "patience": 2, "threshold": 5e-3}, opt_p)
    assert isinstance(plateau, torch.optim.lr_scheduler.ReduceLROnPlateau)
    assert plateau.threshold == pytest.approx(5e-3)
    assert plateau.min_lrs == [0]

    # Restoring saved plateau checkpoint preserves saved threshold over constructor threshold
    saved = plateau.state_dict()
    opt_p2 = _make_sgd((1.0e-2,))
    plateau2 = get_reduce_lr_on_plateau({"factor": 0.5, "patience": 2, "threshold": 1e-4}, opt_p2)
    plateau2.load_state_dict(saved)
    assert plateau2.threshold == pytest.approx(5e-3)


@pytest.mark.parametrize(
    "kind",
    ["cosine", "step", "multi_step", "plateau", "expr", "lambda", "disabled_none", "disabled_donothing"],
)
def test_qwarmup_lr_getters_consistent_across_lifecycle(kind: str) -> None:
    optimizer = _make_sgd((1.0e-2, 5.0e-3))
    if kind == "cosine":
        main = get_cosine_annealing_lr({"T_max": 4}, optimizer)
    elif kind == "step":
        main = get_step_lr({"step_size": 1, "gamma": 0.5}, optimizer)
    elif kind == "multi_step":
        main = get_multi_step_lr({"milestones": [1], "gamma": 0.5}, optimizer)
    elif kind == "plateau":
        main = get_reduce_lr_on_plateau({"factor": 0.5, "patience": 0, "threshold": 1e-4}, optimizer)
    elif kind == "expr":
        main = get_expr_lr({"expr": "1 - 0.5 * u", "T_max": 4}, optimizer)
    elif kind == "lambda":
        main = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda e: 0.5**e)
    elif kind == "disabled_none":
        main = None
    else:
        main = DoNothing()

    warmup_steps = 0 if kind.startswith("disabled") else 2
    sched = qWarmupScheduler(optimizer, warmup_steps=warmup_steps, warmup_factor=0.5, main_scheduler=main)

    if kind.startswith("disabled"):
        assert sched.main_scheduler is None
        assert sched.warmup_scheduler is None
        assert sched.warming_up is False
    else:
        assert sched.warming_up is True

    def _assert_getters_match() -> None:
        expected = [g["lr"] for g in optimizer.param_groups]
        assert sched.get_lr() == pytest.approx(expected)
        assert sched.get_last_lr() == pytest.approx(expected)
        assert sched.get_current_lr() == pytest.approx(expected)

    _assert_getters_match()
    for _ in range(warmup_steps):
        optimizer.step()
        sched.step_after_optimizer_update()
        _assert_getters_match()
    assert sched.warming_up is False

    # Post-warmup main step
    optimizer.step()
    if sched.is_plateau:
        sched.step_main(metrics=1.0)
        sched.step_main(metrics=1.0)
    else:
        sched.step_after_optimizer_update()
    _assert_getters_match()

    if not kind.startswith("disabled") and kind != "plateau":
        with pytest.warns(FutureWarning, match=r"1\.6\.0") as rec:
            sched.re_init(2.0e-3)
        assert len(rec) == 1
        _assert_getters_match()


def test_warmup_factor_validation_active_vs_inactive() -> None:
    # Inactive accepts [0, 1] and rejects out-of-range / non-finite / bool
    assert WarmupConfig(steps=0, epochs=0, initial_factor=0.0).initial_factor == 0.0
    assert WarmupConfig(steps=0, epochs=0, initial_factor=1.0).initial_factor == 1.0
    for bad in (-0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            WarmupConfig(steps=0, epochs=0, initial_factor=bad)

    # Active requires (0, 1]
    for bad in (0.0, -0.1, 1.1, float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            WarmupConfig(steps=5, epochs=0, initial_factor=bad)
        with pytest.raises(ValueError):
            WarmupConfig(steps=0, epochs=2, initial_factor=bad)

    # Integral float warmup_epochs (e.g. 1.0 / 1e0 from YAML) normalizes to int and restores with qSafeExprLR
    opt_f = _make_sgd((1.0e-2,))
    args_f = qt.qDict(
        {
            "optim": qt.qDict(
                {
                    "scheduler": "expr",
                    "scheduler_params": qt.qDict({"expr": "1 - 0.5 * u", "T_max": 6}),
                    "warmup_params": qt.qDict({"warmup_epochs": 1.0, "warmup_factor": 0.5}),
                }
            )
        }
    )
    sched_f = prepare_scheduler(args_f, opt_f, batches_per_epoch=3)
    assert type(sched_f.warmup_steps) is int and sched_f.warmup_steps == 3
    opt_f.step()
    sched_f.step_after_optimizer_update()
    saved_f = sched_f.state_dict()
    assert type(saved_f["warmup"]["total_iters"]) is int
    opt_f2 = _make_sgd((1.0e-2,))
    sched_f2 = prepare_scheduler(args_f, opt_f2, batches_per_epoch=3)
    sched_f2.load_state_dict(saved_f)
    assert sched_f2.current_step == 1

    # Fractional or bool warmup counts fail cleanly
    for bad_count in (0.5, True, float("nan")):
        with pytest.raises(ValueError, match="must be an integer"):
            WarmupConfig(steps=0, epochs=bad_count, initial_factor=0.5)
        with pytest.raises(ValueError, match="must be an integer"):
            WarmupConfig(steps=bad_count, epochs=0, initial_factor=0.5)

    opt_disabled = _make_sgd((1.0e-3,))
    s = qWarmupScheduler(opt_disabled, warmup_steps=-1, warmup_factor=0.0, main_scheduler=None)
    assert s.warmup_steps == -1
    assert s.warmup_scheduler is None
    assert s.warming_up is False


def test_invalid_configs_fail_before_mutating_optimizer() -> None:
    # 1. Direct qWarmupScheduler with invalid warmup_factor or step_on
    opt1 = _make_sgd((1.0e-3,))
    before1 = [dict(g) for g in opt1.param_groups]
    with pytest.raises(ValueError):
        qWarmupScheduler(opt1, warmup_steps=2, warmup_factor=0.0, main_scheduler=None)
    assert [dict(g) for g in opt1.param_groups] == before1

    with pytest.raises(ValueError):
        qWarmupScheduler(opt1, warmup_steps=2, warmup_factor=0.5, main_scheduler=None, step_on="bad_policy")
    assert [dict(g) for g in opt1.param_groups] == before1

    # 2. prepare_scheduler with invalid scheduler name, step_on, warmup_factor, or missing batches_per_epoch
    bad_optim_configs = [
        {"scheduler": "unknown_sched", "scheduler_params": {}, "warmup_params": {}},
        {"scheduler": True, "scheduler_params": {}, "warmup_params": {}},
        {"scheduler": False, "scheduler_params": {}, "warmup_params": {}},
        {"scheduler": 1, "scheduler_params": {}, "warmup_params": {}},
        {"scheduler": [], "scheduler_params": {}, "warmup_params": {}},
        {
            "scheduler": "plateau",
            "scheduler_params": {"step_on": "optimizer_step"},
            "warmup_params": {},
        },
        {
            "scheduler": "cosine",
            "scheduler_params": {"T_max": 10, "step_on": "invalid"},
            "warmup_params": {"warmup_steps": 2, "warmup_factor": 0.5},
        },
        {
            "scheduler": "cosine",
            "scheduler_params": {"T_max": 10},
            "warmup_params": {"warmup_steps": 2, "warmup_factor": 0.0},
        },
        {
            "scheduler": "cosine",
            "scheduler_params": {"T_max": 10},
            "warmup_params": {"warmup_epochs": 2, "warmup_factor": 0.5},
        },
    ]
    for optim_cfg in bad_optim_configs:
        opt = _make_sgd((1.0e-3,))
        before = [dict(g) for g in opt.param_groups]
        args = qt.qDict({"optim": qt.qDict(optim_cfg)})
        with pytest.raises(ValueError):
            prepare_scheduler(args, opt)
        assert [dict(g) for g in opt.param_groups] == before


def test_qwarmup_native_state_dict_validation_and_legacy_compat() -> None:
    # 1. Fail-closed on corrupt step_on, optimizer overwrite, mismatched _is_plateau
    opt = _make_sgd((1.0e-2,))
    main = get_cosine_annealing_lr({"T_max": 10}, opt)
    sched = qWarmupScheduler(opt, warmup_steps=2, warmup_factor=0.5, main_scheduler=main)
    opt.step()
    sched.step_after_optimizer_update()
    saved = sched.state_dict()
    before = sched.state_dict()

    for bad in (
        "not-a-dict",
        {},
        {k: v for k, v in saved.items() if k != "main"},
        {k: v for k, v in saved.items() if k != "warmup"},
        {k: v for k, v in saved.items() if k != "current_step"},
        {k: v for k, v in saved.items() if k != "_is_plateau"},
        {**saved, "extra_key": 1},
        {**saved, "main": None},
        {**saved, "step_on": "bad"},
        {**saved, "step_on": None},
        {**saved, "_is_plateau": True},
        {**saved, "current_step": -1},
        {**saved, "warmup": {**saved["warmup"], "optimizer": None}},
        {**saved, "main": {**saved["main"], "optimizer": None}},
        {**saved, "warmup": {**saved["warmup"], "last_epoch": -2}},
        {**saved, "main": "bad"},
    ):
        with pytest.raises(ValueError):
            sched.load_state_dict(bad)
        assert sched.state_dict() == before

    # 1b. Nested composite scheduler (ChainedScheduler / SequentialLR) rejects child optimizer overwrite
    for comp_kind in ("chained", "sequential"):
        opt_c = _make_sgd((1.0e-2,))
        s1 = torch.optim.lr_scheduler.StepLR(opt_c, step_size=1, gamma=0.5)
        s2 = torch.optim.lr_scheduler.StepLR(opt_c, step_size=2, gamma=0.5)
        comp = (
            torch.optim.lr_scheduler.ChainedScheduler([s1, s2], optimizer=opt_c)
            if comp_kind == "chained"
            else torch.optim.lr_scheduler.SequentialLR(opt_c, [s1, s2], milestones=[1])
        )
        wrapped_c = qWarmupScheduler(opt_c, warmup_steps=0, warmup_factor=1.0, main_scheduler=comp)
        saved_c = wrapped_c.state_dict()
        tampered_children = [dict(c) for c in saved_c["main"]["_schedulers"]]
        tampered_children[0]["optimizer"] = None
        tampered_c = {**saved_c, "main": {**saved_c["main"], "_schedulers": tampered_children}}
        with pytest.raises(ValueError, match="optimizer"):
            wrapped_c.load_state_dict(tampered_c)
        assert comp._schedulers[0].optimizer is opt_c

        # Missing _schedulers, wrong child count, and invalid nested qSafeExprLR child fail cleanly
        for bad_comp_main in (
            {k: v for k, v in saved_c["main"].items() if k != "_schedulers"},
            {**saved_c["main"], "_schedulers": saved_c["main"]["_schedulers"][:1]},
            {**saved_c["main"], "_schedulers": saved_c["main"]["_schedulers"] + [saved_c["main"]["_schedulers"][0]]},
        ):
            with pytest.raises(ValueError, match="_schedulers"):
                wrapped_c.load_state_dict({**saved_c, "main": bad_comp_main})

    opt_ce = _make_sgd((1.0e-2,))
    ce = torch.optim.lr_scheduler.ChainedScheduler([qSafeExprLR(opt_ce, expr="1 - 0.5 * u", T_max=4)], optimizer=opt_ce)
    w_ce = qWarmupScheduler(opt_ce, warmup_steps=0, warmup_factor=1.0, main_scheduler=ce)
    saved_ce = w_ce.state_dict()
    bad_child = {**saved_ce["main"]["_schedulers"][0], "T_max": 0}
    with pytest.raises(ValueError, match="T_max"):
        w_ce.load_state_dict({**saved_ce, "main": {**saved_ce["main"], "_schedulers": [bad_child]}})

    # 2. Legacy 4-key pre-step_on checkpoint loads cleanly with default step_on
    legacy_4key = {k: v for k, v in saved.items() if k != "step_on"}
    opt2 = _make_sgd((1.0e-2,))
    sched2 = qWarmupScheduler(
        opt2, warmup_steps=2, warmup_factor=0.5, main_scheduler=get_cosine_annealing_lr({"T_max": 10}, opt2)
    )
    sched2.load_state_dict(legacy_4key)
    assert sched2.step_on == "optimizer_step"
    assert sched2.current_step == 1

    # 3. Lossless preservation of v1.5.4 checkpoint with warmup=None, current_step=1
    opt3 = _make_sgd((1.0e-2,))
    sched3 = qWarmupScheduler(
        opt3, warmup_steps=0, warmup_factor=1.0, main_scheduler=get_cosine_annealing_lr({"T_max": 10}, opt3)
    )
    v154_state = {
        "warmup": None,
        "main": sched3.main_scheduler.state_dict(),
        "current_step": 1,
        "_is_plateau": False,
        "step_on": "optimizer_step",
    }
    sched3.load_state_dict(v154_state)
    assert sched3.current_step == 1
    assert sched3.warming_up is False
    assert sched3.state_dict()["current_step"] == 1


def test_deprecation_warnings_for_re_init_and_null_helpers(recwarn) -> None:
    # 1. Disabled prepare_scheduler emits 0 warnings and binds to real optimizer
    opt = _make_sgd((1.0e-3,))
    disabled = prepare_scheduler(
        qt.qDict({"optim": qt.qDict({"scheduler": None, "scheduler_params": None, "warmup_params": None})}), opt
    )
    assert disabled.optimizer is opt
    assert disabled.main_scheduler is None
    assert disabled.get_lr() == pytest.approx([1.0e-3])
    assert len(recwarn) == 0

    # 2. build_null_scheduler emits exactly 1 FutureWarning (QQTOOLS-COMPAT-0045)
    with pytest.warns(FutureWarning, match=r"1\.6\.0") as null_rec:
        null_sched = build_null_scheduler()
    assert len(null_rec) == 1
    assert isinstance(null_sched.optimizer, NullOptimizer)
    assert null_sched.warmup_steps == -1
    assert null_sched.main_scheduler is None

    # 3. Direct NullOptimizer() emits exactly 1 FutureWarning (QQTOOLS-COMPAT-0045)
    with pytest.warns(FutureWarning, match=r"1\.6\.0") as opt_rec:
        null_opt = NullOptimizer()
    assert len(opt_rec) == 1
    assert null_opt.param_groups == []

    # 4. re_init() emits exactly 1 FutureWarning even on failing calls (plateau and disabled)
    opt_p = _make_sgd((1.0e-3,))
    sched_p = qWarmupScheduler(
        opt_p, warmup_steps=0, warmup_factor=1.0, main_scheduler=get_reduce_lr_on_plateau({}, opt_p)
    )
    with pytest.warns(FutureWarning, match=r"1\.6\.0") as p_rec:
        with pytest.raises(AttributeError):
            sched_p.re_init(1.0e-4)
    assert len(p_rec) == 1

    with pytest.warns(FutureWarning, match=r"1\.6\.0") as d_rec:
        with pytest.raises(AttributeError):
            disabled.re_init(1.0e-4)
    assert len(d_rec) == 1
