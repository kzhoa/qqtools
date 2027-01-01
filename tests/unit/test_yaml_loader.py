import pytest
import yaml

from qqtools.config.yaml import QExpandSafeLoader, load_yaml


def test_qexpand_safe_loader_supports_dumped_python_scalars():
    data = yaml.load(
        "shape: !!python/tuple\n- 3\n- 224\n- 224\nvalue: !!python/complex '1+2j'\n",
        Loader=QExpandSafeLoader,
    )

    assert data["shape"] == (3, 224, 224)
    assert data["value"] == 1 + 2j


def test_load_yaml_without_inheritance_uses_expanded_safe_loader(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("shape: !!python/tuple\n- 3\n- 224\n- 224\n")

    assert load_yaml(path, inherit=False).shape == (3, 224, 224)


def test_qexpand_safe_loader_supports_imported_python_names():
    data = yaml.load("value: !!python/name:builtins.len ''\n", Loader=QExpandSafeLoader)

    assert data["value"] is len


def test_qexpand_safe_loader_does_not_construct_python_objects():
    with pytest.raises(yaml.constructor.ConstructorError):
        yaml.load(
            "value: !!python/object/apply:os.system ['echo unsafe']\n",
            Loader=QExpandSafeLoader,
        )


def test_load_yaml_rejects_duplicate_top_level_key_with_both_locations(tmp_path):
    path = tmp_path / "dup_top.yaml"
    path.write_text("lr: 0.001\nbatch_size: 4\nlr: 0.0005\n", encoding="utf-8")

    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        load_yaml(path, reject_duplicate_keys=True)

    message = str(exc_info.value)
    assert "'lr'" in message
    assert "first defined at line 1, column 1" in message
    assert "line 3, column 1" in message


def test_load_yaml_rejects_duplicate_nested_key_with_both_locations(tmp_path):
    path = tmp_path / "dup_nested.yaml"
    path.write_text(
        "optim:\n  phases:\n    stage1:\n      lr: 0.001\n    stage1:\n      lr: 0.0001\n",
        encoding="utf-8",
    )

    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        load_yaml(path, reject_duplicate_keys=True)

    message = str(exc_info.value)
    assert "'stage1'" in message
    assert "first defined at line 3, column 5" in message
    assert "line 5, column 5" in message


@pytest.mark.parametrize(
    "base_spec",
    [
        "$BASE: ./base.yaml\n",
        "$BASE:\n  - ./base.yaml\n",
        "$BASE:\n  optim: ./base.yaml\n",
    ],
)
def test_load_yaml_rejects_duplicate_key_inside_base_files(tmp_path, base_spec):
    base_path = tmp_path / "base.yaml"
    base_path.write_text("lr: 0.01\nlr: 0.001\n", encoding="utf-8")
    child_path = tmp_path / "child.yaml"
    child_path.write_text(base_spec + "seed: 42\n", encoding="utf-8")

    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        load_yaml(child_path, reject_duplicate_keys=True)

    message = str(exc_info.value)
    assert "'lr'" in message
    assert str(base_path) in message
    assert "first defined at line 1, column 1" in message
    assert "line 2, column 1" in message


def test_load_yaml_allows_cross_file_base_overrides_when_strict(tmp_path):
    base_a = tmp_path / "base_a.yaml"
    base_a.write_text("lr: 0.01\nweight_decay: 0.0\n", encoding="utf-8")
    base_b = tmp_path / "base_b.yaml"
    base_b.write_text("lr: 0.005\n", encoding="utf-8")
    child = tmp_path / "child.yaml"
    child.write_text("$BASE:\n  - ./base_a.yaml\n  - ./base_b.yaml\nlr: 0.001\n", encoding="utf-8")

    cfg = load_yaml(child, reject_duplicate_keys=True)

    assert cfg.lr == pytest.approx(0.001)
    assert cfg.weight_decay == pytest.approx(0.0)


def test_load_yaml_allows_anchor_merge_with_explicit_override_when_strict(tmp_path):
    path = tmp_path / "merge_ok.yaml"
    path.write_text(
        "defaults: &defaults\n  lr: 0.01\n  weight_decay: 0.0\nstage1:\n  <<: *defaults\n  lr: 0.001\n",
        encoding="utf-8",
    )

    cfg = load_yaml(path, reject_duplicate_keys=True)

    assert cfg.stage1.lr == pytest.approx(0.001)
    assert cfg.stage1.weight_decay == pytest.approx(0.0)


def test_load_yaml_rejects_duplicate_explicit_keys_alongside_anchor_merge(tmp_path):
    path = tmp_path / "merge_dup.yaml"
    path.write_text(
        "defaults: &defaults\n  lr: 0.01\nstage1:\n  <<: *defaults\n  lr: 0.001\n  lr: 0.0005\n",
        encoding="utf-8",
    )

    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        load_yaml(path, reject_duplicate_keys=True)

    message = str(exc_info.value)
    assert "'lr'" in message
    assert "first defined at line 5, column 3" in message
    assert "line 6, column 3" in message


def test_load_yaml_rejects_duplicate_merge_key(tmp_path):
    path = tmp_path / "dup_merge.yaml"
    path.write_text(
        "a: &a\n  x: 1\nb: &b\n  y: 2\nc:\n  <<: *a\n  <<: *b\n",
        encoding="utf-8",
    )

    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        load_yaml(path, reject_duplicate_keys=True)

    message = str(exc_info.value)
    assert "'<<'" in message
    assert "first defined at line 6, column 3" in message
    assert "line 7, column 3" in message


def test_load_yaml_rejects_int_and_bool_duplicate_key_collision(tmp_path):
    path = tmp_path / "bool_int_dup.yaml"
    path.write_text("1: first\ntrue: second\n", encoding="utf-8")

    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        load_yaml(path, reject_duplicate_keys=True)

    message = str(exc_info.value)
    assert "found duplicate key True" in message
    assert "first defined at line 1, column 1" in message
    assert "line 2, column 1" in message


def test_load_yaml_default_remains_non_strict_for_backward_compatibility(tmp_path):
    path = tmp_path / "dup_compat.yaml"
    path.write_text("lr: 0.01\nlr: 0.001\n", encoding="utf-8")

    assert load_yaml(path).lr == pytest.approx(0.001)
    assert yaml.load("lr: 0.01\nlr: 0.001\n", Loader=QExpandSafeLoader)["lr"] == pytest.approx(0.001)


def test_load_yaml_strict_unhashable_key_raises_constructor_error(tmp_path):
    path = tmp_path / "unhashable.yaml"
    path.write_text("[a, b]: 1\n", encoding="utf-8")

    with pytest.raises(yaml.constructor.ConstructorError, match="unacceptable key"):
        load_yaml(path, reject_duplicate_keys=True)


@pytest.mark.parametrize(
    "merge_line",
    [
        "  <<: {a: 1, a: 2}\n",
        "  <<: [{a: 1, a: 2}]\n",
    ],
)
def test_load_yaml_rejects_duplicate_keys_inside_inline_merge(tmp_path, merge_line):
    path = tmp_path / "inline_merge_dup.yaml"
    path.write_text("stage1:\n" + merge_line, encoding="utf-8")

    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        load_yaml(path, reject_duplicate_keys=True)

    message = str(exc_info.value)
    assert "found duplicate key 'a'" in message
    assert "first defined at line 2" in message


def test_load_yaml_allows_chained_anchor_merges_when_strict(tmp_path):
    path = tmp_path / "chained_merge.yaml"
    path.write_text(
        "a: &a {scheduler: constant, steps: 1}\nb: &b {<<: *a, steps: 2}\nc: {<<: *b, steps: 3}\n",
        encoding="utf-8",
    )

    cfg = load_yaml(path, reject_duplicate_keys=True)

    assert [cfg.a.steps, cfg.b.steps, cfg.c.steps] == [1, 2, 3]
    assert cfg.c.scheduler == "constant"


def test_load_yaml_allows_reused_anchor_in_merge_sequence_and_respects_precedence(tmp_path):
    path = tmp_path / "merge_seq.yaml"
    path.write_text(
        "a: &a {x: 1, shared: from_a}\nb: &b {y: 2, shared: from_b}\nc: {<<: [*a, *b], z: 3}\n",
        encoding="utf-8",
    )

    cfg = load_yaml(path, reject_duplicate_keys=True)

    assert cfg.c == {"x": 1, "y": 2, "z": 3, "shared": "from_a"}


@pytest.mark.parametrize(
    "content,expected_line",
    [
        ("a: &a {x: 1, x: 2}\nb: &b {y: 2}\nc: {<<: [*a, *b], z: 3}\n", "line 1"),
        ("a: &a {x: 1}\nb: &b {y: 2, y: 3}\nc: {<<: [*a, *b], z: 3}\n", "line 2"),
        ("a: &a {x: 1}\nb: &b {y: 2}\nc: {<<: [*a, *b], z: 3, z: 4}\n", "line 3"),
    ],
)
def test_load_yaml_rejects_duplicate_key_with_merge_sequence(tmp_path, content, expected_line):
    path = tmp_path / "merge_seq_dup.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        load_yaml(path, reject_duplicate_keys=True)

    assert expected_line in str(exc_info.value)


def test_load_yaml_cyclic_merge_does_not_hit_recursion_error(tmp_path):
    path = tmp_path / "cyclic_merge.yaml"
    path.write_text("a: &a {<<: *a, lr: 1}\n", encoding="utf-8")

    cfg = load_yaml(path, reject_duplicate_keys=True)

    assert cfg == {"a": {"lr": 1}}


def test_load_yaml_handles_value_tag_equals_key_when_strict(tmp_path):
    ok_path = tmp_path / "eq_ok.yaml"
    ok_path.write_text("task: {=: 3}\n", encoding="utf-8")
    assert load_yaml(ok_path, reject_duplicate_keys=True).task["="] == 3

    dup_path = tmp_path / "eq_dup.yaml"
    dup_path.write_text('task: {=: 3, "=": 4}\n', encoding="utf-8")
    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        load_yaml(dup_path, reject_duplicate_keys=True)
    assert "found duplicate key '='" in str(exc_info.value)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "null\n",
        "42\n",
        "false\n",
        "abc\n",
        "- [seed, 1]\n- [seed, 2]\n",
    ],
)
def test_load_yaml_strict_rejects_non_mapping_root(tmp_path, content):
    path = tmp_path / "non_mapping.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a YAML mapping at root"):
        load_yaml(path, reject_duplicate_keys=True)


@pytest.mark.parametrize("content", ["", "null\n", "42\n", "false\n"])
def test_load_yaml_default_preserves_type_error_on_non_iterable_root(tmp_path, content):
    path = tmp_path / "non_iterable_default.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(TypeError):
        load_yaml(path)


def test_load_yaml_allows_shared_acyclic_aliases_when_strict(tmp_path):
    path = tmp_path / "shared_alias.yaml"
    path.write_text("a: &a {lr: 1}\nb: *a\n", encoding="utf-8")

    cfg = load_yaml(path, reject_duplicate_keys=True)

    assert cfg == {"a": {"lr": 1}, "b": {"lr": 1}}


def test_qexpand_safe_loader_load_all_validates_each_document():
    dup_stream = "lr: 1\n---\nlr: 2\nlr: 3\n"
    with pytest.raises(yaml.constructor.ConstructorError, match="found duplicate key 'lr'"):
        list(yaml.load_all(dup_stream, Loader=lambda stream: QExpandSafeLoader(stream, reject_duplicate_keys=True)))

    ok_stream = "lr: 1\n---\nlr: 2\n"
    docs = list(yaml.load_all(ok_stream, Loader=lambda stream: QExpandSafeLoader(stream, reject_duplicate_keys=True)))
    assert docs == [{"lr": 1}, {"lr": 2}]
