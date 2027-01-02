from __future__ import annotations

import copy
import sys
from collections import OrderedDict
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

import qqtools as qt
import qqtools.plugins.qpipeline as qpipeline_pkg
from qqtools.plugins.qpipeline import load_checkpoint_weights
from qqtools.plugins.qpipeline.cmd_args import basic_argparser, merge_basic_args, prepare_cmd_args
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.qpipeline import prepare_logdir


class _ComplexModel(nn.Module):
    _version = 7

    def __init__(self, *, dtype: torch.dtype = torch.float32):
        super().__init__()
        # Legitimate child named "module" plus tied parameter, shared persistent buffer,
        # non-persistent buffer, extra state, complex param, and zero-element param.
        self.module = nn.Linear(3, 2, dtype=dtype)
        self.tied = self.module.weight
        shared_buf = torch.tensor([1.0, 2.0], dtype=dtype)
        self.register_buffer("buf_a", shared_buf, persistent=True)
        self.register_buffer("buf_b", shared_buf, persistent=True)
        self.register_buffer("non_persist", torch.tensor([-5.0], dtype=dtype), persistent=False)
        self.complex_param = nn.Parameter(torch.tensor([1.0 + 2.0j], dtype=torch.complex64))
        self.empty_param = nn.Parameter(torch.empty(0, dtype=dtype))
        self.extra = torch.tensor([10.0, 20.0])
        self.root_load_calls = 0
        self.version_hook_args: tuple[str, int | None] | None = None

    def get_extra_state(self):
        return self.extra.clone()

    def set_extra_state(self, state):
        self.extra = state.clone()

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        self.root_load_calls += 1
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args, **kwargs):
        self.version_hook_args = (prefix, local_metadata.get("version"))
        return super()._load_from_state_dict(state_dict, prefix, local_metadata, *args, **kwargs)


def _make_distinct_ema_checkpoint(*, accum_dtype: torch.dtype | None = None, model_dtype: torch.dtype = torch.float32):
    src = nn.Linear(3, 2, dtype=model_dtype)
    with torch.no_grad():
        src.weight.fill_(1.0)
        src.bias.fill_(0.5)
    ema = qEMA(src, decay=0.5, device="cpu", accum_dtype=accum_dtype)
    ema.update()
    with torch.no_grad():
        src.weight.fill_(5.0)
        src.bias.fill_(2.5)
    ema.update()
    # Now online model has weight=5.0/bias=2.5 while EMA has weight=3.0/bias=1.5.
    checkpoint = {
        "model_state_dict": src.state_dict(),
        "ema_state_dict": ema.state_dict(),
    }
    return src, ema, checkpoint


def test_load_checkpoint_weights_lazy_export():
    assert qpipeline_pkg._lazy_exports["load_checkpoint_weights"] == (".qpipeline", "load_checkpoint_weights")
    assert qpipeline_pkg.load_checkpoint_weights is load_checkpoint_weights


def test_load_checkpoint_weights_model_and_ema_from_path_and_mapping_no_mutation(tmp_path: Path):
    src, ema, checkpoint = _make_distinct_ema_checkpoint(accum_dtype=torch.float64)
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(checkpoint, ckpt_path)

    ema_keys_before = list(checkpoint["ema_state_dict"].keys())
    ema_meta_before = copy.deepcopy(checkpoint["ema_state_dict"]._metadata)

    # Path load: weights="model" vs weights="ema"
    m_model = nn.Linear(3, 2)
    m_ema = nn.Linear(3, 2)
    load_checkpoint_weights(m_model, ckpt_path, weights="model")
    load_checkpoint_weights(m_ema, ckpt_path, weights="ema")

    assert torch.allclose(m_model.weight, torch.full_like(m_model.weight, 5.0))
    assert torch.allclose(m_model.bias, torch.full_like(m_model.bias, 2.5))
    assert torch.allclose(m_ema.weight, torch.full_like(m_ema.weight, 3.0))
    assert torch.allclose(m_ema.bias, torch.full_like(m_ema.bias, 1.5))

    # Mapping load: read-only, caller dict and _metadata untouched
    m_ema_map = nn.Linear(3, 2)
    ptr_before = m_ema_map.weight.data_ptr()
    load_checkpoint_weights(m_ema_map, checkpoint, weights="ema")

    assert torch.allclose(m_ema_map.weight, ema.module.weight)
    assert m_ema_map.weight.data_ptr() == ptr_before
    assert list(checkpoint["ema_state_dict"].keys()) == ema_keys_before
    assert checkpoint["ema_state_dict"]._metadata == ema_meta_before


def test_load_checkpoint_weights_ddp_prefix_strip_preserves_metadata_without_mutating_caller():
    src = nn.Linear(3, 2)
    with torch.no_grad():
        src.weight.fill_(7.0)
        src.bias.fill_(-1.0)
    raw = src.state_dict()
    prefixed = OrderedDict((f"module.{k}", v.clone()) for k, v in raw.items())
    prefixed._metadata = OrderedDict({"": {"version": 1}, "module": {"version": 9}})
    meta_snapshot = copy.deepcopy(prefixed._metadata)

    target = nn.Linear(3, 2)
    with torch.no_grad():
        target.weight.zero_()
        target.bias.zero_()

    load_checkpoint_weights(target, prefixed, weights="model")
    assert torch.equal(target.weight, src.weight)
    assert torch.equal(target.bias, src.bias)
    assert list(prefixed.keys()) == ["module.weight", "module.bias"]
    assert prefixed._metadata == meta_snapshot


def test_load_checkpoint_weights_ema_destination_dtype_projection_and_storage_identity():
    # BF16 model with FP64 EMA accumulator -> native in-place copy_ projects into destination dtype
    src = nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        src.weight.fill_(1.0)
    ema = qEMA(src, decay=0.75, device="cpu", accum_dtype=torch.float64)
    ema.update()
    with torch.no_grad():
        src.weight.fill_(1.0078125)
    ema.update()
    ckpt = {"model_state_dict": src.state_dict(), "ema_state_dict": ema.state_dict()}

    bf16_target = nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
    bf16_ptr = bf16_target.weight.data_ptr()
    load_checkpoint_weights(bf16_target, ckpt, weights="ema")
    assert bf16_target.weight.dtype == torch.bfloat16
    assert bf16_target.weight.data_ptr() == bf16_ptr
    assert torch.equal(bf16_target.weight, ema.module.weight)

    fp32_target = nn.Linear(2, 1, bias=False, dtype=torch.float32)
    fp32_ptr = fp32_target.weight.data_ptr()
    load_checkpoint_weights(fp32_target, ckpt, weights="ema")
    assert fp32_target.weight.dtype == torch.float32
    assert fp32_target.weight.data_ptr() == fp32_ptr
    expected_fp32 = ckpt["ema_state_dict"]["module.weight"].to(torch.float32)
    assert torch.equal(fp32_target.weight, expected_fp32)


def test_load_checkpoint_weights_ema_complex_module_topologies():
    src = _ComplexModel(dtype=torch.float32)
    with torch.no_grad():
        src.module.weight.fill_(2.5)
        src.module.bias.fill_(-0.75)
        src.buf_a.copy_(torch.tensor([3.0, 4.0]))
        src.non_persist.fill_(9.0)
        src.complex_param.copy_(torch.tensor([3.0 - 4.0j], dtype=torch.complex64))
        src.extra = torch.tensor([42.0, 99.0])

    ema = qEMA(src, decay=0.5, device="cpu", accum_dtype=None)
    ema.update()
    ema_sd = ema.state_dict()
    meta_before = copy.deepcopy(ema_sd._metadata)

    target = _ComplexModel(dtype=torch.float32)
    with torch.no_grad():
        target.module.weight.zero_()
        target.module.bias.zero_()
        target.buf_a.zero_()
        target.non_persist.fill_(-1.0)
        target.complex_param.zero_()
        target.extra = torch.tensor([0.0, 0.0])

    tied_ptr = target.tied.data_ptr()
    buf_ptr = target.buf_a.data_ptr()

    load_checkpoint_weights(target, {"ema_state_dict": ema_sd}, weights="ema")

    assert target.root_load_calls == 1
    assert target.version_hook_args == ("", 7)
    assert torch.equal(target.module.weight, torch.full_like(target.module.weight, 2.5))
    assert torch.equal(target.module.bias, torch.full_like(target.module.bias, -0.75))
    assert target.tied is target.module.weight
    assert target.tied.data_ptr() == tied_ptr
    assert target.buf_a is target.buf_b
    assert target.buf_a.data_ptr() == buf_ptr
    assert torch.equal(target.buf_a, torch.tensor([3.0, 4.0]))
    # Non-persistent buffers are not serialized by PyTorch and retain destination init.
    assert torch.equal(target.non_persist, torch.tensor([-1.0]))
    assert torch.equal(target.complex_param, torch.tensor([3.0 - 4.0j], dtype=torch.complex64))
    assert torch.equal(target.extra, torch.tensor([42.0, 99.0]))
    assert ema_sd._metadata == meta_before


def test_load_checkpoint_weights_rejects_invalid_inputs_and_ema_envelope():
    model = nn.Linear(3, 2)
    with torch.no_grad():
        model.weight.fill_(11.0)
        model.bias.fill_(12.0)
    orig_weight = model.weight.clone()
    orig_bias = model.bias.clone()

    with pytest.raises(TypeError, match="torch.nn.Module"):
        load_checkpoint_weights("not-a-model", {})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="path or mapping"):
        load_checkpoint_weights(model, 12345)  # type: ignore[arg-type]

    for bad_weights in ("standard", "auto", None, 1):
        with pytest.raises(ValueError, match="Unsupported weights"):
            load_checkpoint_weights(model, {}, weights=bad_weights)  # type: ignore[arg-type]

    # Missing / None ema_state_dict and raw state dict
    for payload in (
        model.state_dict(),
        {"model_state_dict": model.state_dict()},
        {"model_state_dict": model.state_dict(), "ema_state_dict": None},
        {"ema_state_dict": "not-a-mapping"},
    ):
        with pytest.raises(ValueError, match="ema_state_dict|EMA state_dict"):
            load_checkpoint_weights(model, payload, weights="ema")

    _, _, valid_ckpt = _make_distinct_ema_checkpoint(accum_dtype=torch.float64)
    base_ema_sd = valid_ckpt["ema_state_dict"]

    # Missing n_averaged or unexpected non-module key
    no_counter = OrderedDict((k, v) for k, v in base_ema_sd.items() if k != "n_averaged")
    with pytest.raises(ValueError, match="n_averaged"):
        load_checkpoint_weights(model, {"ema_state_dict": no_counter}, weights="ema")

    stray_key = OrderedDict(base_ema_sd)
    stray_key["stray"] = torch.zeros(1)
    with pytest.raises(ValueError, match="unexpected keys"):
        load_checkpoint_weights(model, {"ema_state_dict": stray_key}, weights="ema")

    # Invalid n_averaged variants
    for bad_counter in (
        torch.tensor(-1, dtype=torch.long),
        torch.tensor([1], dtype=torch.long),
        torch.tensor(1.0, dtype=torch.float32),
        torch.tensor(True),
        1,
    ):
        bad_sd = OrderedDict(base_ema_sd)
        bad_sd["n_averaged"] = bad_counter
        with pytest.raises(ValueError, match="n_averaged"):
            load_checkpoint_weights(model, {"ema_state_dict": bad_sd}, weights="ema")

    # Envelope rejections happen before touching the destination model.
    assert torch.equal(model.weight, orig_weight)
    assert torch.equal(model.bias, orig_bias)

    # Missing/extra model keys raise native strict load_state_dict RuntimeError.
    missing_sd = OrderedDict((k, v) for k, v in base_ema_sd.items() if k != "module.bias")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_checkpoint_weights(model, {"ema_state_dict": missing_sd}, weights="ema")

    extra_sd = OrderedDict(base_ema_sd)
    extra_sd["module.extra"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_checkpoint_weights(model, {"ema_state_dict": extra_sd}, weights="ema")


def test_load_checkpoint_weights_strips_assign_metadata_and_isolates_caller_mapping():
    # Retained assign_to_params_buffers=True from a prior assign=True load must not
    # replace destination parameter identity/dtype on either model or ema paths.
    src_fp64 = nn.Linear(3, 2, dtype=torch.float64)
    with torch.no_grad():
        src_fp64.weight.fill_(2.0)
        src_fp64.bias.fill_(1.0)
    ema = qEMA(src_fp64, decay=0.5, device="cpu", accum_dtype=None)
    ema.update()
    ema_sd = ema.state_dict()
    other_ema = qEMA(nn.Linear(3, 2, dtype=torch.float64), decay=0.5, device="cpu", accum_dtype=None)
    other_ema.load_state_dict(ema_sd, strict=True, assign=True)
    assert ema_sd._metadata["module"].get("assign_to_params_buffers") is True

    target_ema = nn.Linear(3, 2, dtype=torch.float32)
    param_obj = target_ema.weight
    param_ptr = target_ema.weight.data_ptr()
    load_checkpoint_weights(target_ema, {"ema_state_dict": ema_sd}, weights="ema")
    assert target_ema.weight is param_obj
    assert target_ema.weight.dtype == torch.float32
    assert target_ema.weight.data_ptr() == param_ptr
    assert torch.allclose(target_ema.weight, torch.full_like(target_ema.weight, 2.0))

    # Same for weights="model" (matching keys) plus caller mapping/metadata isolation.
    model_sd = src_fp64.state_dict()
    nn.Linear(3, 2, dtype=torch.float64).load_state_dict(model_sd, strict=True, assign=True)
    assert model_sd._metadata[""].get("assign_to_params_buffers") is True
    model_sd_keys_before = list(model_sd.keys())
    model_meta_before = copy.deepcopy(model_sd._metadata)

    class _MutatingHookModel(nn.Linear):
        def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
            state_dict["extra_scratch"] = torch.zeros(1)
            state_dict.pop("extra_scratch")
            if hasattr(state_dict, "_metadata") and "" in state_dict._metadata:
                state_dict._metadata[""]["hook_touched"] = True
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

    target_model = _MutatingHookModel(3, 2, dtype=torch.float32)
    m_param_obj = target_model.weight
    m_param_ptr = target_model.weight.data_ptr()
    load_checkpoint_weights(target_model, {"model_state_dict": model_sd}, weights="model")
    assert target_model.weight is m_param_obj
    assert target_model.weight.dtype == torch.float32
    assert target_model.weight.data_ptr() == m_param_ptr
    assert list(model_sd.keys()) == model_sd_keys_before
    assert model_sd._metadata == model_meta_before


def test_qpipeline_adapter_does_not_deserialize_second_path_from_string_payload(tmp_path: Path):
    from qqtools.plugins.qpipeline.qpipeline import qPipeline

    real_model = nn.Linear(3, 2)
    real_ckpt = tmp_path / "second.pt"
    torch.save({"model_state_dict": real_model.state_dict()}, real_ckpt)

    tricky_ckpt = tmp_path / "first.pt"
    torch.save(str(real_ckpt), tricky_ckpt)

    pipe = object.__new__(qPipeline)
    pipe.model = nn.Linear(3, 2)
    pipe.logger = qt.plugins.qpipeline.qlogger.ConsoleLogger(rank=0)

    with pytest.raises(TypeError):
        pipe._load_state_dict_file(str(tricky_ckpt), description="checkpoint", weights="model")
    with pytest.raises(ValueError, match="ema_state_dict"):
        pipe._load_state_dict_file(str(tricky_ckpt), description="checkpoint", weights="ema")


def test_cli_ckp_weights_parsing_abbreviations_and_reserved_dotted_key(monkeypatch, tmp_path: Path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("seed: 7\nlog_dir: ./logs\n", encoding="utf-8")

    parser = basic_argparser()
    parsed = parser.parse_args(["-c", str(cfg), "--ckp", "best.pt", "--tes", "--ckp-weights", "ema"])
    assert parsed.ckp_file == "best.pt"
    assert parsed.test is True
    assert parsed.ckp_weights == "ema"

    parsed_file = parser.parse_args(["--ckp-file", "best.pt", "--ckp-weights", "model"])
    assert parsed_file.ckp_file == "best.pt"
    assert parsed_file.ckp_weights == "model"

    monkeypatch.setattr(sys, "argv", ["train.py", "-c", str(cfg), "--ckp_weights.foo", "1"])
    with pytest.raises(ValueError, match="reserved top-level key 'ckp_weights'"):
        prepare_cmd_args()


def test_merge_basic_args_rejects_yaml_ckp_weights_and_allows_null(monkeypatch, tmp_path: Path):
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("seed: 1\nckp_weights: ema\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train.py", "-c", str(bad_cfg), "--test"])
    with pytest.raises(ValueError, match="Config file cannot set 'ckp_weights'"):
        prepare_cmd_args()

    null_cfg = tmp_path / "null.yaml"
    null_cfg.write_text("seed: 1\nckp_weights: null\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train.py", "-c", str(null_cfg), "--test", "--ckp-weights", "ema"])
    args = prepare_cmd_args()
    assert args.ckp_weights == "ema"

    synthetic = qt.qDict({"config": str(null_cfg), "ckp_file": None, "test": False, "local_rank": None})
    merged = merge_basic_args(synthetic)
    assert "ckp_weights" not in merged


def test_prepare_logdir_excludes_ckp_weights_from_written_yaml(tmp_path: Path):
    args_fresh = qt.qDict(
        {
            "log_dir": str(tmp_path / "fresh"),
            "config_file": None,
            "ckp_file": None,
            "ckp_weights": "ema",
            "seed": 1,
        }
    )
    prepare_logdir(args_fresh)
    dumped_fresh = yaml.safe_load(Path(args_fresh.config_file).read_text(encoding="utf-8"))
    assert "ckp_weights" not in dumped_fresh
    assert dumped_fresh["config_file"] == args_fresh.config_file
    assert args_fresh.ckp_weights == "ema"

    args_recover = qt.qDict(
        {
            "log_dir": str(tmp_path / "recover"),
            "config_file": None,
            "ckp_file": str(tmp_path / "best.pt"),
            "ckp_weights": "ema",
            "seed": 1,
        }
    )
    prepare_logdir(args_recover)
    dumped_recover = yaml.safe_load(Path(args_recover.config_file).read_text(encoding="utf-8"))
    assert "ckp_weights" not in dumped_recover
    assert dumped_recover["config_file"] == args_recover.config_file
    assert args_recover.ckp_weights == "ema"
