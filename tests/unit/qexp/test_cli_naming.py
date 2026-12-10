"""Task name derivation for command submissions."""

from __future__ import annotations

import pytest

from qqtools.plugins.qexp.cli.naming import derive_task_name


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (["python", "-m", "package.train", "--epochs", "3"], "train"),
        (["python", "-W", "ignore", "-m", "package.train"], "train"),
        (["python", "-c", "print('ready')"], "python_inline"),
        (["bash", "-c", "echo ready"], "shell_inline"),
        (["bash", "-o", "pipefail", "-lc", "echo ready"], "shell_inline"),
        (["torchrun", "--nproc-per-node=2", "-m", "package.train"], "train"),
        (["torchrun", "-m", "torch.distributed.run", "train.py"], "train"),
        (["python", "train.py", "-c", "configs/lora_r16.yaml"], "train-lora_r16"),
        (["python", "train.py", "--config", "configs/ablation_b.toml"], "train-ablation_b"),
        (["python", "-m", "package.train", "--config=configs/sft.json"], "train-sft"),
        (["torchrun", "--nproc_per_node=4", "main.py", "--config", "exps/exp1/config.yaml"], "main-exp1"),
    ],
)
def test_special_command_flags_are_interpreted_before_source_derivation(command: list[str], expected: str) -> None:
    assert derive_task_name(command) == expected
