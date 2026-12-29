import pickle
import warnings
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.qcontext import ctx


class ContextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mode = ctx.get("mode", "default")
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("bias", torch.tensor(0.0))
        self.register_buffer("scale", torch.tensor(2.0 if self.mode == "alt" else 1.0), persistent=False)

    def forward(self, x):
        return self.scale * self.weight * x + self.bias


class Uncopyable:
    def __deepcopy__(self, memo):
        raise pickle.PickleError("ScriptFunction cannot be pickled")


@pytest.mark.parametrize("use_hook", [False, True])
def test_copy_preserves_resolved_context_and_independent_state(use_hook):
    with ctx(mode="alt"):
        model = ContextModel().double().eval()
    with torch.no_grad():
        model.weight.fill_(3)
        model.bias.fill_(5)

    if use_hook:
        model.resource = Uncopyable()

        def rebuild():
            with ctx(mode=model.mode):
                return ContextModel().double()

        model.clone_structure = Mock(side_effect=rebuild)

    with ctx(mode="default"), warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ema = qEMA(model, device="cpu").eval()
        assert ctx.get("mode") == "default"

    if use_hook:
        model.clone_structure.assert_called_once_with()
    assert ema.module.mode == "alt"
    assert ema.module.weight.device.type == "cpu"
    x = torch.tensor(2.0)
    torch.testing.assert_close(ema(x), torch.tensor(17.0, dtype=torch.float64))
    with torch.no_grad():
        ema.module.weight.zero_()
        ema.module.bias.zero_()
        ema.module.scale.zero_()
    assert model(x).item() == 17


def test_deepcopy_failure_explains_hook_and_preserves_cause():
    model = ContextModel()
    model.resource = Uncopyable()
    with pytest.raises(RuntimeError, match="clone_structure") as error:
        qEMA(model)
    assert isinstance(error.value.__cause__, pickle.PickleError)
    assert "ScriptFunction" in str(error.value.__cause__)


def test_clone_rejects_invalid_result_before_loading():
    model = ContextModel()
    model.load_state_dict = Mock()
    model.clone_structure = Mock(return_value=model)
    with pytest.raises(ValueError):
        qEMA(model)
    model.load_state_dict.assert_not_called()
    model.clone_structure.return_value = None
    with pytest.raises(TypeError):
        qEMA(model)


def test_clone_errors_and_strict_load_failures_propagate():
    model = ContextModel()
    model.clone_structure = Mock(side_effect=LookupError("bad config"))
    with pytest.raises(LookupError, match="bad config"):
        qEMA(model)
    model.clone_structure = nn.Identity
    with pytest.raises(RuntimeError, match="Unexpected key"):
        qEMA(model)


class Affine(nn.Module):
    def __init__(self, reverse=None):
        super().__init__()
        for name in ("b", "a") if reverse == "parameters" else ("a", "b"):
            self.register_parameter(name, nn.Parameter(torch.tensor(1.0 if name == "a" else 5.0)))
        for name in ("offset", "scale") if reverse == "buffers" else ("scale", "offset"):
            self.register_buffer(name, torch.tensor(float(name == "scale")), persistent=name == "scale")

    def forward(self, x):
        return (self.a * x + self.b) * self.scale + self.offset


@pytest.mark.parametrize("reverse,first,actual", [("parameters", "a", "b"), ("buffers", "scale", "offset")])
def test_strict_loading_can_hide_unsafe_update_order(reverse, first, actual):
    model = Affine()
    shadow = Affine(reverse)
    shadow.load_state_dict(model.state_dict(), strict=True)
    assert shadow(2).item() == model(2).item() == 7
    model.clone_structure = lambda: shadow
    with pytest.raises(ValueError, match=reverse) as error:
        qEMA(model)
    assert f"source {first!r}, shadow {actual!r}" in str(error.value)


@pytest.mark.parametrize("extra_on_source", [True, False])
def test_missing_or_extra_nonpersistent_buffer(extra_on_source):
    model = Affine()
    shadow = Affine()
    owner = model if extra_on_source else shadow
    owner.register_buffer("cache", torch.tensor(0), persistent=False)
    model.clone_structure = lambda: shadow
    with pytest.raises(ValueError, match="cache"):
        qEMA(model)


def test_first_update_and_strict_checkpoint_round_trip():
    model = Affine()
    model.clone_structure = Affine
    ema = qEMA(model)
    ema.update()
    assert ema(2).item() == 7
    restored = qEMA(Affine())
    restored.load_state_dict(ema.state_dict(), strict=True)
    assert restored.n_averaged.item() == 1
    assert restored(2).item() == 7


# QQTOOLS-COMPAT-0042
def test_legacy_reconstruction_warns_only_when_selected():
    model = ContextModel()
    with torch.no_grad():
        model.weight.fill_(3)
        model.bias.fill_(5)
    model.get_init_args = Mock(return_value={})
    model.resource = Uncopyable()
    with pytest.warns(FutureWarning, match="get_init_args") as caught:
        ema = qEMA(model)
    assert len(caught) == 1
    assert "clone_structure" in str(caught[0].message)
    assert "1.6.0" in str(caught[0].message)
    assert ema(2).item() == model(2).item()
    model.get_init_args.side_effect = LookupError("legacy failure")
    with pytest.warns(FutureWarning), pytest.raises(LookupError, match="legacy failure"):
        qEMA(model)
    model.clone_structure = ContextModel
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        qEMA(model)
    assert model.get_init_args.call_count == 2


def test_set_decay_preserves_shadow_and_update_count():
    model = ContextModel()
    ema = qEMA(model, decay=0.9)
    ema.update()
    shadow = ema.module
    before = {key: value.clone() for key, value in ema.state_dict().items()}
    ema.set_decay(0.25)
    assert ema.module is shadow
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)
    with torch.no_grad():
        model.weight.fill_(5)
    ema.update()
    assert ema.module.weight.item() == 4
    assert ema.n_averaged.item() == 2


@pytest.mark.parametrize("decay", [True, False, "0.5", None, 0, -0.1, 1, 2, float("nan"), float("inf"), -float("inf")])
def test_set_decay_rejects_invalid_values(decay):
    ema = qEMA(ContextModel())
    original = ema.avg_fn
    with pytest.raises(ValueError, match="decay"):
        ema.set_decay(decay)
    assert ema.avg_fn is original
