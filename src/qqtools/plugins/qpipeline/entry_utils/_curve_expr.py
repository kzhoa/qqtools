"""Pure-stdlib safe AST engine for normalized learning-rate curve expressions (u in [0, 1])."""

import ast
import math
import sys
from collections.abc import Callable
from functools import lru_cache
from typing import Any

EXPR_RAW_MAX = 128
EXPR_CANONICAL_MAX = 256
EXPR_NODE_MAX = 64

_EXPR_UNARY_FUNCS: dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "cos": math.cos,
    "sin": math.sin,
    "exp": math.exp,
    "log": math.log,
    "abs": abs,
}
_EXPR_VARIADIC_FUNCS: dict[str, Callable[..., float]] = {"min": min, "max": max}
_BINOP_INFO: dict[type[ast.operator], tuple[str, int]] = {
    ast.Add: ("+", 1),
    ast.Sub: ("-", 1),
    ast.Mult: ("*", 2),
    ast.Div: ("/", 2),
    ast.Pow: ("**", 4),
}


def check_non_negative_finite(value: Any, path: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
        raise ValueError(f"{path} must be finite and non-negative")
    result = float(value)
    return 0.0 if result == 0.0 else result


def _normalize_expr_node(node: ast.AST, path: str) -> ast.expr:
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise ValueError(f"{path} only supports real numeric constants")
        try:
            value = float(node.value)
        except OverflowError as exc:
            raise ValueError(f"{path} numeric constant overflow") from exc
        if not math.isfinite(value):
            raise ValueError(f"{path} numeric constants must be finite")
        return ast.Constant(value=0.0 if value == 0.0 else value)
    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load) or node.id not in ("u", "pi"):
            raise ValueError(f"{path} uses unsupported name {node.id!r}")
        return ast.Name(id=node.id, ctx=ast.Load())
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.UAdd):
            return _normalize_expr_node(node.operand, path)
        if isinstance(node.op, ast.USub):
            operand = _normalize_expr_node(node.operand, path)
            if isinstance(operand, ast.Constant) and operand.value == 0.0:
                return ast.Constant(value=0.0)
            return ast.UnaryOp(op=ast.USub(), operand=operand)
        raise ValueError(f"{path} uses unsupported unary operator {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BINOP_INFO:
            raise ValueError(f"{path} uses unsupported binary operator {type(node.op).__name__}")
        left = _normalize_expr_node(node.left, path)
        right = _normalize_expr_node(node.right, path)
        return ast.BinOp(left=left, op=node.op, right=right)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or not isinstance(node.func.ctx, ast.Load):
            raise ValueError(f"{path} only supports direct calls to allowlisted functions")
        if node.keywords:
            raise ValueError(f"{path} does not allow keyword arguments")
        name = node.func.id
        if name in _EXPR_UNARY_FUNCS:
            if len(node.args) != 1:
                raise ValueError(f"{path} function {name!r} expects exactly 1 argument")
        elif name in _EXPR_VARIADIC_FUNCS:
            if len(node.args) < 2:
                raise ValueError(f"{path} function {name!r} expects at least 2 arguments")
        else:
            raise ValueError(f"{path} uses unsupported function {name!r}")
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            raise ValueError(f"{path} does not allow starred arguments")
        args = [_normalize_expr_node(arg, path) for arg in node.args]
        return ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=args, keywords=[])
    raise ValueError(f"{path} contains unsupported syntax ({type(node).__name__})")


def _expr_prec(node: ast.expr) -> int:
    if isinstance(node, ast.BinOp):
        return _BINOP_INFO[type(node.op)][1]
    if isinstance(node, ast.UnaryOp):
        return 3
    return 5


def _render_expr(node: ast.expr) -> str:
    if isinstance(node, ast.Constant):
        return repr(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.UnaryOp):
        inner = _render_expr(node.operand)
        return f"-{inner}" if isinstance(node.operand, (ast.Constant, ast.Name, ast.Call)) else f"-({inner})"
    if isinstance(node, ast.BinOp):
        sym, prec = _BINOP_INFO[type(node.op)]
        left_s, right_s = _render_expr(node.left), _render_expr(node.right)
        lp, rp = _expr_prec(node.left), _expr_prec(node.right)
        if isinstance(node.op, ast.Pow):
            if lp <= prec:
                left_s = f"({left_s})"
            if rp < prec:
                right_s = f"({right_s})"
        else:
            if lp < prec:
                left_s = f"({left_s})"
            if rp <= prec:
                right_s = f"({right_s})"
        return f"{left_s} {sym} {right_s}"
    if isinstance(node, ast.Call):
        return f"{node.func.id}({', '.join(_render_expr(arg) for arg in node.args)})"
    raise ValueError(f"Unsupported AST node for rendering: {type(node).__name__}")


def _eval_expr_node(node: ast.expr, u: float) -> float:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return u if node.id == "u" else math.pi
    if isinstance(node, ast.UnaryOp):
        value = -_eval_expr_node(node.operand, u)
    elif isinstance(node, ast.BinOp):
        left = _eval_expr_node(node.left, u)
        right = _eval_expr_node(node.right, u)
        op = node.op
        if isinstance(op, ast.Add):
            value = left + right
        elif isinstance(op, ast.Sub):
            value = left - right
        elif isinstance(op, ast.Mult):
            value = left * right
        elif isinstance(op, ast.Div):
            value = left / right
        else:
            value = math.pow(left, right)
    elif isinstance(node, ast.Call):
        args = [_eval_expr_node(arg, u) for arg in node.args]
        func = _EXPR_UNARY_FUNCS.get(node.func.id) or _EXPR_VARIADIC_FUNCS[node.func.id]
        value = float(func(*args))
    else:
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")
    if not isinstance(value, float) or not math.isfinite(value):
        raise ValueError("expression produced a non-finite intermediate value")
    return value


def eval_expr_factor(tree: ast.expr, u: float, context: str) -> float:
    try:
        value = _eval_expr_node(tree, u)
    except (ZeroDivisionError, OverflowError, ValueError) as exc:
        raise ValueError(f"{context} evaluation failed: {exc}") from exc
    if value < 0.0:
        raise ValueError(f"{context} produced negative multiplier {value!r}")
    return 0.0 if value == 0.0 else value


def parse_and_canonicalize_expr(raw: Any, path: str, *, enforce_raw_cap: bool = True) -> tuple[str, ast.expr]:
    if not isinstance(raw, str):
        raise ValueError(f"{path} must be a string")
    if enforce_raw_cap and len(raw) > EXPR_RAW_MAX:
        raise ValueError(f"{path} exceeds maximum length of {EXPR_RAW_MAX} characters")
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"{path} must be non-empty")
    try:
        parsed = ast.parse(stripped, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"{path} has invalid syntax: {exc}") from exc
    if sum(1 for _ in ast.walk(parsed)) > EXPR_NODE_MAX:
        raise ValueError(f"{path} exceeds maximum AST node count ({EXPR_NODE_MAX})")
    tree = _normalize_expr_node(parsed.body, path)
    canonical = _render_expr(tree)
    if len(canonical) > EXPR_CANONICAL_MAX:
        raise ValueError(f"{path} canonical form exceeds maximum length of {EXPR_CANONICAL_MAX} characters")
    return canonical, tree


@lru_cache(maxsize=64)
def compile_cached_expr(canonical: str) -> tuple[ast.expr, float, float, float]:
    rendered, tree = parse_and_canonicalize_expr(canonical, "curve_expr", enforce_raw_cap=False)
    if rendered != canonical:
        raise ValueError("curve_expr must be in canonical form")
    values = [eval_expr_factor(tree, k / 100.0, f"curve_expr {canonical!r} u={k / 100.0!r}") for k in range(101)]
    return tree, values[0], values[-1], max(values)
