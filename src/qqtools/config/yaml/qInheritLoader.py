import sys
from pathlib import Path

import yaml

import qqtools as qt


def python_tuple_constructor(loader, node):
    return tuple(loader.construct_sequence(node))


def python_set_constructor(loader, node):
    return set(loader.construct_sequence(node))


def python_complex_constructor(loader, node):
    return complex(loader.construct_scalar(node))


def python_name_constructor(loader, suffix, node):
    value = loader.construct_scalar(node)
    if value:
        raise yaml.constructor.ConstructorError(
            "while constructing a Python name",
            node.start_mark,
            "expected the empty value, but found %r" % value,
            node.start_mark,
        )
    if not suffix:
        raise yaml.constructor.ConstructorError(
            "while constructing a Python name",
            node.start_mark,
            "expected non-empty name appended to the tag",
            node.start_mark,
        )

    if "." in suffix:
        module_name, object_name = suffix.rsplit(".", 1)
    else:
        module_name, object_name = "builtins", suffix
    try:
        module = sys.modules.get(module_name)
        if module is None:
            raise yaml.constructor.ConstructorError(
                "while constructing a Python name",
                node.start_mark,
                "module %r is not imported" % module_name,
                node.start_mark,
            )
        return getattr(module, object_name)
    except AttributeError as exc:
        raise yaml.constructor.ConstructorError(
            "while constructing a Python name",
            node.start_mark,
            "cannot resolve %r (%s)" % (suffix, exc),
            node.start_mark,
        ) from exc


class QExpandSafeLoader(yaml.SafeLoader):
    def __init__(self, stream, *, reject_duplicate_keys: bool = False):
        super().__init__(stream)
        self._reject_duplicate_keys = reject_duplicate_keys
        self.add_constructor("tag:yaml.org,2002:python/tuple", python_tuple_constructor)
        self.add_constructor("tag:yaml.org,2002:python/set", python_set_constructor)
        self.add_constructor("tag:yaml.org,2002:python/complex", python_complex_constructor)
        self.add_multi_constructor("tag:yaml.org,2002:python/name:", python_name_constructor)

    @staticmethod
    def _raise_duplicate_key(node: yaml.MappingNode, key, first_mark, dup_mark) -> None:
        raise yaml.constructor.ConstructorError(
            "while constructing a mapping",
            node.start_mark,
            f"found duplicate key {key!r} (first defined at line {first_mark.line + 1}, "
            f"column {first_mark.column + 1})",
            dup_mark,
        )

    def _validate_unique_keys(self, root_node: yaml.Node) -> None:
        visited: set[int] = set()

        def _visit(node: yaml.Node) -> None:
            node_id = id(node)
            if node_id in visited:
                return
            visited.add(node_id)
            if isinstance(node, yaml.SequenceNode):
                for item in node.value:
                    _visit(item)
                return
            if not isinstance(node, yaml.MappingNode):
                return
            seen_keys = {}
            merge_mark = None
            for key_node, value_node in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    if merge_mark is not None:
                        self._raise_duplicate_key(node, "<<", merge_mark, key_node.start_mark)
                    merge_mark = key_node.start_mark
                    _visit(value_node)
                    continue
                _visit(key_node)
                _visit(value_node)
                if isinstance(key_node, yaml.ScalarNode) and key_node.tag == "tag:yaml.org,2002:value":
                    key = self.construct_scalar(key_node)
                else:
                    key = self.construct_object(key_node, deep=True)
                try:
                    is_duplicate = key in seen_keys
                except TypeError as exc:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found unacceptable key ({exc})",
                        key_node.start_mark,
                    ) from exc
                if is_duplicate:
                    self._raise_duplicate_key(node, key, seen_keys[key], key_node.start_mark)
                seen_keys[key] = key_node.start_mark

        try:
            _visit(root_node)
        finally:
            self.constructed_objects.clear()
            self.recursive_objects.clear()

    def construct_document(self, node):
        if self._reject_duplicate_keys:
            self._validate_unique_keys(node)
        return super().construct_document(node)


class InheritLoader(QExpandSafeLoader):
    """支持 BASE 继承的 YAML Loader

    **usage:**

    .. code-block:: yaml
        :linenos:
        # simple usage, single path string
        $BASE: ./aa.yaml  # 支持相对路径


    .. code-block:: yaml
        :linenos:
        # list usage, multiple path strings
        $BASE:
            - ./aa.yaml
            - ../configs/bb.yaml
            - /home/user/cc.yaml


    .. code-block:: yaml
        :linenos:
        $BASE:
            optim: ./aa.yaml
            model: ./bb.yaml


    .. code-block:: yaml
        :linenos:
        # dict + list mixing
        $BASE:
            optim:
                - ./adam.yaml
                - ./cosine_anneal.yaml
            model:
                - ../config/mymodel.yaml


    .. code-block:: yaml
        :linenos:
        # mixing usage
        $BASE:
            - ./base_config.yaml
            - model:
                - ./model_config.yaml
            - optim: ./optim.yaml

    """

    def __init__(self, stream, inherit_depth=0, loaded_files=None, *, reject_duplicate_keys: bool = False):
        super().__init__(stream, reject_duplicate_keys=reject_duplicate_keys)
        self._loaded_files = loaded_files or set()  # prevent loop import
        self._inherit_depth = inherit_depth
        self.name = getattr(stream, "name", None)  # read open file name

    def get_single_data(self):
        """qq:
        Hijack YAML Loader
        """
        data = super().get_single_data()
        return self._deep_merge_inherited(data)

    def _deep_merge_inherited(self, data):
        """qq:
        Handle the 'BASE' keyword inheritance by:
        1. Extracting and removing 'BASE' from input data
        2. Loading and merging base file(s) recursively
        3. Updating the base data with current data (current overrides base)
        """
        if (not self._reject_duplicate_keys or isinstance(data, dict)) and "$BASE" in data:
            base_files = data.pop("$BASE")
            base_data = self._handle_inheritance(base_files)
            return qt.qDict(base_data).recursive_update(data).to_dict()
        return data

    def _handle_inheritance(self, base_files):
        """
        track inherit depth
        """
        if self._inherit_depth >= 5:
            raise yaml.constructor.ConstructorError(None, None, "inherit depth should be <5", None)
        self._inherit_depth += 1

        return self._merge_base_files(base_files)

    def _merge_base_files(self, base_files):
        """qq:
        handle different input types
        """
        # exit
        if isinstance(base_files, str):
            return self._load_base_file(base_files)

        # unroll &  recursive
        if isinstance(base_files, (list, tuple)):
            merged = qt.qDict()
            for base_file in base_files:
                merged.recursive_update(self._merge_base_files(base_file))
            return merged.to_dict()
        elif isinstance(base_files, dict):
            merged = qt.qDict()
            for k, _bfiles in base_files.items():
                _tmp = {k: self._merge_base_files(_bfiles)}
                merged.recursive_update(_tmp)
            return merged
        else:
            raise TypeError(f"BASE must be one of `(str, list, dict)`, not {type(base_files)}")

    def _load_base_file(self, path: str):
        """qq:
        Load and parse a base YAML file with inheritance handling.

        Tracks loaded files to prevent circular references.
        Expand `BASE` keyword if needed.

        Args:
            path (str): Relative path to the base YAML file.

        Returns:
            dict: Parsed YAML content as a dictionary.

        Raises:
            ConstructorError: If circular inheritance is detected or if the file content
                             is not a dictionary.
        """
        base_dir = Path(self.name).resolve().parent
        abs_path = Path(base_dir, path).resolve()
        if abs_path in self._loaded_files:
            raise yaml.constructor.ConstructorError(None, None, f"Loop Inherit: {abs_path}", None)
        self._loaded_files.add(abs_path)

        with open(abs_path, "r") as f:
            base_data = yaml.load(
                f,
                lambda f: InheritLoader(
                    f,
                    inherit_depth=self._inherit_depth,
                    loaded_files=self._loaded_files,
                    reject_duplicate_keys=self._reject_duplicate_keys,
                ),
            )
            if not isinstance(base_data, dict):
                raise yaml.constructor.ConstructorError(
                    None, None, f"BASE yaml data must be dict, encountered {type(base_data)}: {abs_path}", None
                )
            return base_data
