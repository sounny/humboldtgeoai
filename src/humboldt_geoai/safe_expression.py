"""Safe vectorized expression evaluator for field calculations and raster map algebra.

Parses a restricted arithmetic expression with Python's `ast` module and evaluates it with
NumPy over whole arrays at once. It never calls `eval`, `exec`, or `compile`, never resolves
attributes or subscripts, and only allows a fixed whitelist of operators, functions, and constants.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Callable, Dict, Mapping, Set

import numpy as np

__all__ = ["evaluate_expression", "expression_names", "MAX_EXPRESSION_CHARS"]

MAX_EXPRESSION_CHARS = 500
MAX_AST_NODES = 250

_BIN_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.true_divide,
    ast.FloorDiv: np.floor_divide,
    ast.Mod: np.mod,
    ast.Pow: np.power,
}
_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {
    ast.USub: np.negative,
    ast.UAdd: np.positive,
    ast.Not: np.logical_not,
}
_COMPARE_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
}
_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "abs": np.abs,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "log2": np.log2,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "arctan2": np.arctan2,
    "radians": np.radians,
    "degrees": np.degrees,
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.round,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "clip": np.clip,
    "where": np.where,
    "isnan": np.isnan,
    "sign": np.sign,
}
_CONSTANTS: Dict[str, float] = {"pi": math.pi, "e": math.e}


def _eval_node(node: ast.AST, env: Mapping[str, Any]) -> Any:
    handler = _HANDLERS.get(type(node))
    if handler is None:
        raise ValueError(f"Unsupported syntax in expression: {type(node).__name__}")
    return handler(node, env)


def _eval_constant(node: ast.Constant, _env: Mapping[str, Any]) -> Any:
    value = node.value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Only numeric literals are allowed in expressions.")
    return float(value)


def _eval_name(node: ast.Name, env: Mapping[str, Any]) -> Any:
    if node.id in env:
        return env[node.id]
    if node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    raise ValueError(f"Unknown name '{node.id}' (not a field/grid, constant, or function).")


def _eval_binop(node: ast.BinOp, env: Mapping[str, Any]) -> Any:
    op = _BIN_OPS.get(type(node.op))
    if op is None:
        raise ValueError(f"Operator {type(node.op).__name__} is not allowed.")
    return op(_eval_node(node.left, env), _eval_node(node.right, env))


def _eval_unary(node: ast.UnaryOp, env: Mapping[str, Any]) -> Any:
    op = _UNARY_OPS.get(type(node.op))
    if op is None:
        raise ValueError(f"Unary operator {type(node.op).__name__} is not allowed.")
    return op(_eval_node(node.operand, env))


def _eval_compare(node: ast.Compare, env: Mapping[str, Any]) -> Any:
    left = _eval_node(node.left, env)
    result: Any = None
    for op_node, comparator in zip(node.ops, node.comparators):
        op = _COMPARE_OPS.get(type(op_node))
        if op is None:
            raise ValueError(f"Comparison {type(op_node).__name__} is not allowed.")
        right = _eval_node(comparator, env)
        step = op(left, right)
        result = step if result is None else np.logical_and(result, step)
        left = right
    return result


def _eval_boolop(node: ast.BoolOp, env: Mapping[str, Any]) -> Any:
    combine = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
    values = [_eval_node(v, env) for v in node.values]
    result = values[0]
    for value in values[1:]:
        result = combine(result, value)
    return result


def _eval_ifexp(node: ast.IfExp, env: Mapping[str, Any]) -> Any:
    return np.where(
        _eval_node(node.test, env),
        _eval_node(node.body, env),
        _eval_node(node.orelse, env),
    )


def _eval_call(node: ast.Call, env: Mapping[str, Any]) -> Any:
    if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
        raise ValueError(f"Function not allowed. Use one of: {', '.join(sorted(_FUNCTIONS))}.")
    if node.keywords:
        raise ValueError("Keyword arguments are not allowed in expression function calls.")
    args = [_eval_node(a, env) for a in node.args]
    return _FUNCTIONS[node.func.id](*args)


_HANDLERS: Dict[type, Callable[[Any, Mapping[str, Any]], Any]] = {
    ast.Constant: _eval_constant,
    ast.Name: _eval_name,
    ast.BinOp: _eval_binop,
    ast.UnaryOp: _eval_unary,
    ast.Compare: _eval_compare,
    ast.BoolOp: _eval_boolop,
    ast.IfExp: _eval_ifexp,
    ast.Call: _eval_call,
}


def _parse(expression: str) -> ast.Expression:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string.")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ValueError(f"expression exceeds {MAX_EXPRESSION_CHARS} characters.")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise ValueError(f"expression is too complex (more than {MAX_AST_NODES} syntax nodes).")
    return tree


def expression_names(expression: str) -> Set[str]:
    """Return identifiers referenced by `expression` that are not functions or built-in constants."""
    tree = _parse(expression)
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    return {n for n in names - called if n not in _CONSTANTS}


def evaluate_expression(expression: str, variables: Mapping[str, Any]) -> np.ndarray:
    """Evaluate `expression` over NumPy arrays and return a float array with non-finite results as NaN.

    Raises ValueError for unsupported syntax, unknown names, or disallowed functions.
    """
    tree = _parse(expression)
    shape = np.broadcast(*[np.asarray(v) for v in variables.values()]).shape if variables else ()
    with np.errstate(all="ignore"):
        raw = _eval_node(tree.body, variables)
    result = np.asarray(raw, dtype=float)
    if result.shape != shape and shape:
        result = np.broadcast_to(result, shape).copy()
    return np.where(np.isfinite(result), result, np.nan)
