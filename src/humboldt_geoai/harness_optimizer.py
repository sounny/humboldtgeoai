"""Closed-loop regression-gated optimizer improving Humboldt's harness knowledge artifact."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from humboldt_geoai.agent_harness import (
    DEFAULT_KNOWLEDGE_PATH,
    ToolRouter,
    load_harness_knowledge,
)
from humboldt_geoai.harness_eval import evaluate_tool_routing, load_routing_benchmark
from humboldt_geoai.tool_registry import ToolRegistry, create_registry

_DEFAULT_TOP_K = 12
_DEFAULT_MAX_ROUNDS = 5
_MIN_TOKEN_LEN = 3
_MAX_KEYWORDS_PER_TOOL = 8

_STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "this", "that", "what", "when", "where",
    "how", "can", "are", "via", "using", "across", "around", "inside", "between", "over",
    "under", "below", "above", "all", "one", "two", "new", "live", "real", "right", "now",
    "any", "each", "compute", "calculate", "find", "get", "fetch", "query", "run", "check",
    "measure", "create", "build", "generate", "analyze", "summarize", "list", "show",
}


def _extract_discriminative_tokens(prompt: str) -> List[str]:
    raw_tokens = re.split(r"[^a-z0-9]+", (prompt or "").lower())
    out: List[str] = []
    for tok in raw_tokens:
        if len(tok) < _MIN_TOKEN_LEN or tok in _STOPWORDS or tok.isdigit():
            continue
        if tok not in out:
            out.append(tok)
    return out


def mine_trace_lessons(trace_path: Optional[Path] = None) -> Dict[str, Any]:
    """Analyze workspace traces.jsonl for failure patterns, audit warnings, and regression cases."""
    empty: Dict[str, Any] = {
        "turns_scanned": 0,
        "failed_tools": {},
        "observed_repairs": [],
        "audit_warnings_by_code": {},
        "repeated_failures": [],
        "regression_cases": [],
    }
    if trace_path is None or not Path(trace_path).is_file():
        return empty
    turns = 0
    failed_tools: Dict[str, int] = {}
    repairs_seen: List[str] = []
    warnings_by_code: Dict[str, int] = {}
    regression_cases: List[Dict[str, Any]] = []
    for raw_line in Path(trace_path).read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        try:
            turn = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        turns += 1
        for step in turn.get("trace") or []:
            tname = str(step.get("tool") or "")
            step_repairs = [str(r) for r in (step.get("repairs") or [])]
            step_warnings = [w for w in (step.get("audit_warnings") or []) if isinstance(w, dict)]
            for rep in step_repairs:
                if rep not in repairs_seen:
                    repairs_seen.append(rep)
            for warn in step_warnings:
                code = str(warn.get("code") or "unknown")
                warnings_by_code[code] = warnings_by_code.get(code, 0) + 1
            if not step.get("ok") and tname:
                failed_tools[tname] = failed_tools.get(tname, 0) + 1
                regression_cases.append(
                    {
                        "kind": "tool_failure",
                        "tool": tname,
                        "args": step.get("args"),
                        "repairs": step_repairs,
                    }
                )
            elif step_warnings and tname:
                regression_cases.append(
                    {
                        "kind": "spatial_audit_warning",
                        "tool": tname,
                        "warning_codes": [str(w.get("code") or "unknown") for w in step_warnings],
                    }
                )
    repeated = [
        {"tool": t, "failure_count": c}
        for t, c in sorted(failed_tools.items(), key=lambda kv: kv[1], reverse=True)
        if c >= 2
    ]
    return {
        "turns_scanned": turns,
        "failed_tools": failed_tools,
        "observed_repairs": repairs_seen,
        "audit_warnings_by_code": warnings_by_code,
        "repeated_failures": repeated,
        "regression_cases": regression_cases[:50],
    }


def build_trace_regression_report(trace_path: Optional[Path] = None) -> Dict[str, Any]:
    """Build a structured trace-mining regression report for `geoai eval --traces`."""
    lessons = mine_trace_lessons(trace_path)
    return {
        "trace_path": str(trace_path) if trace_path else "",
        "exists": bool(trace_path and Path(trace_path).is_file()),
        "lessons": lessons,
    }


def _score_knowledge(
    registry: ToolRegistry,
    knowledge: Dict[str, Any],
    top_k: int,
    benchmark: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    router = ToolRouter(registry, knowledge=knowledge)
    return evaluate_tool_routing(
        router_fn=lambda q, _r, k: router.select_tools(q, top_k=k),
        registry=registry,
        top_k=top_k,
        benchmark=benchmark,
    )


def _rank_score_tuple(ev: Dict[str, Any]) -> Tuple[float, float, float, float]:
    return (
        float(ev["recall_at_k"]),
        float(ev["recall_at_5"]),
        float(ev["mrr"]),
        float(ev["top1_accuracy"]),
    )


def _propose_tool_keywords(
    candidate: Dict[str, Any],
    tool_name: str,
    prompt: str,
) -> bool:
    kw_map: Dict[str, List[str]] = candidate.setdefault("tool_keywords", {})
    existing = [str(w).lower() for w in kw_map.get(tool_name, [])]
    added = False
    for tok in _extract_discriminative_tokens(prompt):
        if tok not in existing and len(existing) < _MAX_KEYWORDS_PER_TOOL:
            existing.append(tok)
            added = True
    if added:
        kw_map[tool_name] = existing
    return added


def run_self_improvement_loop(
    *,
    registry: Optional[ToolRegistry] = None,
    knowledge_path: Optional[Path] = None,
    trace_path: Optional[Path] = None,
    top_k: int = _DEFAULT_TOP_K,
    max_rounds: int = _DEFAULT_MAX_ROUNDS,
    apply: bool = False,
) -> Dict[str, Any]:
    """Run regression-gated hill climbing over harness_knowledge.json over every registered tool."""
    reg = registry or create_registry()
    k_path = Path(knowledge_path) if knowledge_path else DEFAULT_KNOWLEDGE_PATH
    benchmark = load_routing_benchmark()

    current_knowledge = load_harness_knowledge(k_path)
    baseline_eval = _score_knowledge(reg, current_knowledge, top_k, benchmark)
    trace_lessons = mine_trace_lessons(trace_path)

    best_knowledge = copy.deepcopy(current_knowledge)
    best_eval = baseline_eval
    rounds: List[Dict[str, Any]] = []

    for round_idx in range(1, max(1, int(max_rounds)) + 1):
        suboptimal = list(best_eval.get("suboptimal") or [])
        if not suboptimal:
            break

        updates_accepted = 0
        for row in suboptimal:
            target_tool = str(row["expected"])
            trial = copy.deepcopy(best_knowledge)
            if not _propose_tool_keywords(trial, target_tool, str(row["prompt"])):
                continue
            trial_eval = _score_knowledge(reg, trial, top_k, benchmark)
            if _rank_score_tuple(trial_eval) > _rank_score_tuple(best_eval):
                best_knowledge = trial
                best_eval = trial_eval
                updates_accepted += 1

        rounds.append(
            {
                "round": round_idx,
                "recall_at_k": best_eval["recall_at_k"],
                "recall_at_5": best_eval["recall_at_5"],
                "top1_accuracy": best_eval["top1_accuracy"],
                "mrr": best_eval["mrr"],
                "miss_count": best_eval["miss_count"],
                "suboptimal_count": best_eval["suboptimal_count"],
                "updates_accepted": updates_accepted,
            }
        )
        if not updates_accepted:
            break

    improved = _rank_score_tuple(best_eval) > _rank_score_tuple(baseline_eval)
    persisted = False
    if apply and improved:
        k_path.write_text(json.dumps(best_knowledge, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        persisted = True

    return {
        "benchmark_size": len(benchmark),
        "top_k": top_k,
        "improved": improved,
        "persisted": persisted,
        "knowledge_path": str(k_path),
        "baseline": {
            "recall_at_k": baseline_eval["recall_at_k"],
            "recall_at_5": baseline_eval["recall_at_5"],
            "top1_accuracy": baseline_eval["top1_accuracy"],
            "mrr": baseline_eval["mrr"],
            "miss_count": baseline_eval["miss_count"],
            "misses": baseline_eval["misses"],
        },
        "final": {
            "recall_at_k": best_eval["recall_at_k"],
            "recall_at_5": best_eval["recall_at_5"],
            "top1_accuracy": best_eval["top1_accuracy"],
            "mrr": best_eval["mrr"],
            "miss_count": best_eval["miss_count"],
            "misses": best_eval["misses"],
            "suboptimal_count": best_eval["suboptimal_count"],
        },
        "rounds": rounds,
        "trace_lessons": trace_lessons,
    }
