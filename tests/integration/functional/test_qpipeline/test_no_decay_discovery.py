"""Functional tests for no-weight-decay parameter group auto-discovery."""

import warnings

import pytest
import torch
import torch.nn as nn

from qqtools.plugins.qpipeline.entry_utils.no_decay import build_param_groups, collect_no_decay_params

# ---------------------------------------------------------------------------
# Test Models
# ---------------------------------------------------------------------------


class PlainModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)

    def forward(self, x):
        return self.fc(x)


class NormWithNoDecay(nn.LayerNorm):
    def no_decay(self):
        return ["weight", "bias"]


class ModelWithNoDecayNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.norm = NormWithNoDecay(4)

    def forward(self, x):
        return self.norm(self.fc(x))


class BlockWithPosEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, 4, 8))
        self.norm = NormWithNoDecay(8)
        self.linear = nn.Linear(8, 8)

    def no_decay(self):
        return ["pos_embed"]

    def forward(self, x):
        return self.linear(self.norm(x + self.pos_embed))


class NestedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = BlockWithPosEmbed()
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        return self.head(self.encoder(x))


class DeepDeclareModel(nn.Module):
    """Uses no_decay_deep to stop recursion."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(4, 4)
        self.norm = NormWithNoDecay(4)

    def no_decay_deep(self):
        return ["encoder.bias", "norm.weight"]

    def forward(self, x):
        return self.norm(self.encoder(x))


class BothMethodsModel(nn.Module):
    """Has both no_decay and no_decay_deep — deep wins."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)

    def no_decay(self):
        return ["fc.weight"]

    def no_decay_deep(self):
        return ["fc.bias"]

    def forward(self, x):
        return self.fc(x)


class ChildWithNoDecay(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_a = nn.Parameter(torch.randn(4))

    def no_decay(self):
        return ["param_a"]

    def forward(self, x):
        return x + self.param_a


class ParentDeepStopsChild(nn.Module):
    """Parent uses no_decay_deep — child's no_decay should NOT be visited."""

    def __init__(self):
        super().__init__()
        self.child = ChildWithNoDecay()
        self.fc = nn.Linear(4, 4)

    def no_decay_deep(self):
        return ["fc.bias"]

    def forward(self, x):
        return self.fc(self.child(x))


class ModelWithNoneChild(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self._modules["empty_slot"] = None

    def forward(self, x):
        return self.fc(x)


class ModelWithBogusName(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)

    def no_decay(self):
        return ["nonexistent_param"]

    def forward(self, x):
        return self.fc(x)


class ModelWithFrozenNoDecay(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.frozen_param = nn.Parameter(torch.randn(4), requires_grad=False)

    def no_decay(self):
        return ["frozen_param", "fc.bias"]

    def forward(self, x):
        return self.fc(x) + self.frozen_param


# ---------------------------------------------------------------------------
# TestCollectNoDecayParams
# ---------------------------------------------------------------------------


class TestCollectNoDecayParams:
    def test_plain_model_returns_empty(self):
        model = PlainModel()
        result = collect_no_decay_params(model)
        assert result == set()

    def test_no_decay_collects_local_names(self):
        model = ModelWithNoDecayNorm()
        result = collect_no_decay_params(model)
        assert result == {"norm.weight", "norm.bias"}

    def test_no_decay_continues_recursion(self):
        model = NestedModel()
        result = collect_no_decay_params(model)
        assert "encoder.pos_embed" in result
        assert "encoder.norm.weight" in result
        assert "encoder.norm.bias" in result

    def test_no_decay_deep_stops_recursion(self):
        model = ParentDeepStopsChild()
        result = collect_no_decay_params(model)
        # Parent declares only fc.bias via no_decay_deep
        assert result == {"fc.bias"}
        # Child's no_decay() for param_a is NOT visited
        assert "child.param_a" not in result

    def test_both_methods_deep_wins(self):
        model = BothMethodsModel()
        result = collect_no_decay_params(model)
        assert result == {"fc.bias"}
        assert "fc.weight" not in result

    def test_nested_fully_qualified_names(self):
        model = NestedModel()
        result = collect_no_decay_params(model)
        expected = {"encoder.pos_embed", "encoder.norm.weight", "encoder.norm.bias"}
        assert expected == result

    def test_none_child_no_crash(self):
        model = ModelWithNoneChild()
        result = collect_no_decay_params(model)
        assert result == set()

    def test_deduplication(self):
        """Duplicate names from overlapping declarations are deduplicated."""

        class DuplicatingNorm(nn.LayerNorm):
            def no_decay(self):
                return ["weight", "weight"]  # duplicate in return list

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = DuplicatingNorm(4)

            def forward(self, x):
                return self.norm(x)

        model = M()
        result = collect_no_decay_params(model)
        assert result == {"norm.weight"}


# ---------------------------------------------------------------------------
# TestParamGroupConstruction
# ---------------------------------------------------------------------------


class TestParamGroupConstruction:
    def test_zero_weight_decay_single_group(self):
        model = ModelWithNoDecayNorm()
        params = {"lr": 0.001, "weight_decay": 0.0, "betas": [0.9, 0.999]}
        groups = build_param_groups(model, params)
        assert len(groups) == 1
        assert groups[0]["weight_decay"] == 0.0

    def test_splits_into_two_groups(self):
        model = ModelWithNoDecayNorm()
        params = {"lr": 0.001, "weight_decay": 0.01, "betas": [0.9, 0.999]}
        groups = build_param_groups(model, params)
        assert len(groups) == 2
        assert groups[0]["weight_decay"] == 0.01
        assert groups[1]["weight_decay"] == 0.0

    def test_decay_group_has_correct_params(self):
        model = ModelWithNoDecayNorm()
        params = {"lr": 0.001, "weight_decay": 0.01}
        groups = build_param_groups(model, params)
        # fc.weight + fc.bias = 2 tensors in decay group
        decay_param_count = len(groups[0]["params"])
        no_decay_param_count = len(groups[1]["params"])
        assert decay_param_count == 2  # fc.weight, fc.bias
        assert no_decay_param_count == 2  # norm.weight, norm.bias

    def test_frozen_params_excluded(self):
        model = ModelWithFrozenNoDecay()
        params = {"lr": 0.001, "weight_decay": 0.01}
        groups = build_param_groups(model, params)
        total_in_groups = sum(len(g["params"]) for g in groups)
        trainable_count = sum(1 for p in model.parameters() if p.requires_grad)
        assert total_in_groups == trainable_count

    def test_nonexistent_name_warns(self):
        model = ModelWithBogusName()
        params = {"lr": 0.001, "weight_decay": 0.01}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            groups = build_param_groups(model, params)
            assert len(w) == 1
            assert "nonexistent_param" in str(w[0].message)
        # Single group since no valid no-decay params
        assert len(groups) == 1

    def test_all_hyperparams_shared(self):
        model = ModelWithNoDecayNorm()
        params = {"lr": 0.001, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8}
        groups = build_param_groups(model, params)
        assert groups[0]["lr"] == 0.001
        assert groups[0]["betas"] == [0.9, 0.999]
        assert groups[0]["eps"] == 1e-8
        assert groups[1]["lr"] == 0.001
        assert groups[1]["betas"] == [0.9, 0.999]
        assert groups[1]["eps"] == 1e-8
        assert "weight_decay" not in groups[1] or groups[1]["weight_decay"] == 0.0

    def test_empty_no_decay_single_group(self):
        model = PlainModel()
        params = {"lr": 0.001, "weight_decay": 0.01}
        groups = build_param_groups(model, params)
        assert len(groups) == 1

    def test_no_trainable_params(self):
        model = PlainModel()
        for p in model.parameters():
            p.requires_grad = False
        params = {"lr": 0.001, "weight_decay": 0.01}
        groups = build_param_groups(model, params)
        assert len(groups) == 1
        assert len(groups[0]["params"]) == 0


# ---------------------------------------------------------------------------
# TestPrepareOptimizerIntegration
# ---------------------------------------------------------------------------


class TestPrepareOptimizerIntegration:
    def _make_args(self, weight_decay=0.01):
        import qqtools as qt

        return qt.qDict(
            {
                "optim": {
                    "optimizer": "AdamW",
                    "optimizer_params": {
                        "lr": 0.001,
                        "weight_decay": weight_decay,
                        "betas": [0.9, 0.999],
                        "eps": 1e-8,
                    },
                },
            }
        )

    def test_plain_model_single_group(self, monkeypatch):
        import qqtools as qt
        from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer

        monkeypatch.setattr(qt.qdist, "get_rank", lambda: 0)
        args = self._make_args(weight_decay=0.01)
        model = PlainModel()
        optimizer = prepare_optimizer(args, model)
        assert len(optimizer.param_groups) == 1

    def test_model_with_no_decay_two_groups(self, monkeypatch):
        import qqtools as qt
        from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer

        monkeypatch.setattr(qt.qdist, "get_rank", lambda: 0)
        args = self._make_args(weight_decay=0.01)
        model = ModelWithNoDecayNorm()
        optimizer = prepare_optimizer(args, model)
        assert len(optimizer.param_groups) == 2
        assert optimizer.param_groups[0]["weight_decay"] == 0.01
        assert optimizer.param_groups[1]["weight_decay"] == 0.0

    def test_zero_weight_decay_preserves_plan_two_group_layout(self, monkeypatch):
        import qqtools as qt
        from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer

        monkeypatch.setattr(qt.qdist, "get_rank", lambda: 0)
        args = self._make_args(weight_decay=0.0)
        model = ModelWithNoDecayNorm()
        optimizer = prepare_optimizer(args, model)
        assert len(optimizer.param_groups) == 2
        assert all(g["weight_decay"] == 0.0 for g in optimizer.param_groups)

    def test_rank_zero_logging(self, monkeypatch, capsys):
        import qqtools as qt
        from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer

        monkeypatch.setattr(qt.qdist, "get_rank", lambda: 0)
        args = self._make_args(weight_decay=0.01)
        model = ModelWithNoDecayNorm()
        prepare_optimizer(args, model)
        captured = capsys.readouterr()
        assert "no-weight-decay group" in captured.out

    def test_non_rank_zero_no_logging(self, monkeypatch, capsys):
        import qqtools as qt
        from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer

        monkeypatch.setattr(qt.qdist, "get_rank", lambda: 1)
        args = self._make_args(weight_decay=0.01)
        model = ModelWithNoDecayNorm()
        prepare_optimizer(args, model)
        captured = capsys.readouterr()
        assert "no-weight-decay" not in captured.out

    def test_optimizer_step_works(self, monkeypatch):
        """Verify optimizer can actually perform a step with param groups."""
        import qqtools as qt
        from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer

        monkeypatch.setattr(qt.qdist, "get_rank", lambda: 0)
        args = self._make_args(weight_decay=0.01)
        model = ModelWithNoDecayNorm()
        optimizer = prepare_optimizer(args, model)

        x = torch.randn(2, 4)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


@pytest.mark.parametrize(
    "factory, counts", [(ModelWithNoDecayNorm, [2, 2]), (PlainModel, [2]), (NormWithNoDecay, [0, 2])]
)
def test_force_split_at_zero_weight_decay(factory, counts):
    model = NormWithNoDecay(4) if factory is NormWithNoDecay else factory()
    options = {"weight_decay": 0.0}
    assert len(build_param_groups(model, options)) == 1
    groups = build_param_groups(model, options, force_split_no_decay=True)
    assert [len(g["params"]) for g in groups] == counts
    assert all(g["weight_decay"] == 0 for g in groups)
    assert [id(p) for g in groups for p in g["params"]] == [id(p) for p in model.parameters()]


def test_force_split_without_trainable_parameters():
    groups = build_param_groups(NormWithNoDecay(4).requires_grad_(False), {}, force_split_no_decay=True)
    assert groups == [{"params": []}]


@pytest.mark.parametrize("model_cls", [PlainModel, ModelWithNoDecayNorm])
def test_adamw_omitted_weight_decay_defaults_to_zero(monkeypatch, model_cls):
    import qqtools as qt
    from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer

    monkeypatch.setattr(qt.qdist, "get_rank", lambda: 0)
    args = qt.qDict(
        {
            "optim": {
                "optimizer": "AdamW",
                "optimizer_params": {"lr": 0.01},
            }
        }
    )
    model = model_cls()
    optimizer = prepare_optimizer(args, model)

    expected_groups = 2 if model_cls is ModelWithNoDecayNorm else 1
    assert len(optimizer.param_groups) == expected_groups
    assert optimizer.defaults["weight_decay"] == 0.0
    assert all(g["weight_decay"] == 0.0 for g in optimizer.param_groups)

    # Zero-gradient step must leave non-zero parameters untouched (PyTorch AdamW default 0.01 would decay them).
    before = [p.detach().clone() for p in model.parameters()]
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    for prev, curr in zip(before, model.parameters(), strict=True):
        assert torch.equal(prev, curr)


def test_prepare_optimizer_unwraps_compiled_model_and_matches_phased_hash(monkeypatch):
    import qqtools as qt
    from qqtools.plugins.qpipeline.entry_utils.no_decay import compute_optimizer_param_group_names_hash
    from qqtools.plugins.qpipeline.entry_utils.optim_plan import ParamGroupLayout
    from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer

    monkeypatch.setattr(qt.qdist, "get_rank", lambda: 0)
    logical_model = ModelWithNoDecayNorm()
    compiled_model = torch.compile(logical_model, backend="eager")
    args = qt.qDict(
        {
            "optim": {
                "optimizer": "adamw",
                "optimizer_params": {"lr": 0.001, "weight_decay": 0.01},
            }
        }
    )

    optimizer = prepare_optimizer(args, compiled_model)
    assert len(optimizer.param_groups) == 2
    assert [g["weight_decay"] for g in optimizer.param_groups] == [0.01, 0.0]

    compiled_hash = compute_optimizer_param_group_names_hash(compiled_model, optimizer)
    logical_hash = compute_optimizer_param_group_names_hash(logical_model, optimizer)
    phased_hash = ParamGroupLayout.from_model(logical_model, optim_model=compiled_model).param_group_names_hash
    assert compiled_hash == logical_hash == phased_hash


def test_compute_optimizer_param_group_names_hash_edge_cases():
    from qqtools.plugins.qpipeline.entry_utils.no_decay import compute_optimizer_param_group_names_hash

    class TiedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.ones(4))
            self.b = self.a
            self.c = nn.Parameter(torch.ones(4))

    model = TiedModel()
    opt_ab = torch.optim.AdamW([{"params": [model.a]}, {"params": [model.c]}], lr=1e-3)
    opt_ba = torch.optim.AdamW([{"params": [model.c]}, {"params": [model.a]}], lr=1e-3)
    h1 = compute_optimizer_param_group_names_hash(model, opt_ab)
    h2 = compute_optimizer_param_group_names_hash(model, opt_ba)
    assert isinstance(h1, str) and len(h1) == 64
    assert h1 != h2

    # External parameter not belonging to model -> None
    external = nn.Parameter(torch.ones(2))
    opt_ext = torch.optim.AdamW([{"params": [model.a, external]}], lr=1e-3)
    assert compute_optimizer_param_group_names_hash(model, opt_ext) is None
    assert compute_optimizer_param_group_names_hash(object(), opt_ab) is None
    assert compute_optimizer_param_group_names_hash(model, object()) is None

    # Spec'd unittest mocks spoof isinstance() but must safely return None.
    from unittest.mock import MagicMock, Mock

    for mock_opt in (Mock(spec=torch.optim.Optimizer), MagicMock(spec=torch.optim.Optimizer)):
        assert compute_optimizer_param_group_names_hash(model, mock_opt) is None
    for mock_mod in (Mock(spec=nn.Module), MagicMock(spec=nn.Module)):
        assert compute_optimizer_param_group_names_hash(mock_mod, opt_ab) is None


def test_prepare_optimizer_sgd_accepts_common_schema_keys(monkeypatch):
    import qqtools as qt
    from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer

    monkeypatch.setattr(qt.qdist, "get_rank", lambda: 0)
    args = qt.qDict(
        {
            "optim": {
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.01, "eps": 1e-8},
            }
        }
    )
    model = PlainModel()
    optimizer = prepare_optimizer(args, model)
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.defaults["weight_decay"] == 0.0
    assert optimizer.param_groups[0]["weight_decay"] == 0.0
    assert optimizer.param_groups[0]["lr"] == 0.01
