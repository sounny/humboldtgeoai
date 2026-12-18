"""The held-out routing benchmark must stay independent of everything the optimizer can see."""

import json
import re
from pathlib import Path

import pytest

from humboldt_geoai import harness_eval, harness_optimizer
from humboldt_geoai.agent_harness import DEFAULT_KNOWLEDGE_PATH, ToolRouter
from humboldt_geoai.harness_eval import (
    _auc,
    evaluate_heldout_routing,
    format_eval_summary,
    load_heldout_benchmark,
    load_routing_benchmark,
    run_harness_eval,
)
from humboldt_geoai.tool_registry import create_registry


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


@pytest.fixture(scope="module")
def registry():
    return create_registry()


@pytest.fixture(scope="module")
def heldout():
    return load_heldout_benchmark()


def test_heldout_size_and_shape(heldout):
    assert len(heldout["paraphrases"]) >= 100
    assert len(heldout["multi_tool"]) + len(heldout["ambiguous"]) >= 20
    assert len(heldout["negative"]) >= 15
    assert all(len(tools) >= 2 for _, tools in heldout["multi_tool"])
    assert all(len(tools) >= 2 for _, tools in heldout["ambiguous"])


def test_heldout_tools_exist_and_cover_most_of_the_registry(heldout, registry):
    names = set(registry.list_tool_names())
    used = {tool for _, tool in heldout["paraphrases"]}
    for _, tools in heldout["multi_tool"] + heldout["ambiguous"]:
        used.update(tools)
    assert used <= names
    assert len(used) >= int(0.9 * len(names))


def test_heldout_prompts_do_not_overlap_train(heldout):
    train = {_norm(prompt) for prompt, _ in load_routing_benchmark()}
    held = [prompt for prompt, _ in heldout["paraphrases"]]
    held += [prompt for prompt, _ in heldout["multi_tool"]] + [prompt for prompt, _ in heldout["ambiguous"]]
    held += heldout["negative"]
    assert len({_norm(prompt) for prompt in held}) == len(held), "duplicate held-out prompts"
    assert not train & {_norm(prompt) for prompt in held}


def test_heldout_prompts_are_not_baked_into_the_knowledge_file(heldout):
    knowledge = DEFAULT_KNOWLEDGE_PATH.read_text(encoding="utf-8").lower()
    for prompt, _ in heldout["paraphrases"]:
        assert prompt.lower().rstrip(".?!") not in knowledge


def test_optimizer_never_touches_the_heldout_set(monkeypatch, registry):
    source = Path(harness_optimizer.__file__).read_text(encoding="utf-8")
    assert "heldout" not in source.lower()

    def boom(*_args, **_kwargs):
        raise AssertionError("the optimizer must not load the held-out set")

    monkeypatch.setattr(harness_eval, "load_heldout_benchmark", boom)
    report = harness_optimizer.run_self_improvement_loop(registry=registry, max_rounds=1, apply=False)
    assert report["persisted"] is False


def test_oracle_router_scores_perfectly_and_a_blind_one_does_not(heldout, registry):
    expected = dict(heldout["paraphrases"])
    by_prompt = {
        **expected,
        **{prompt: tools[0] for prompt, tools in heldout["multi_tool"]},
    }

    def oracle(prompt, reg, top_k):
        wanted = [t for t in ([by_prompt[prompt]] if prompt in by_prompt else [])]
        for p, tools in heldout["multi_tool"]:
            if p == prompt:
                wanted = list(tools)
        for p, tools in heldout["ambiguous"]:
            if p == prompt:
                wanted = list(tools)
        return [reg.get_tool(name) for name in wanted][:top_k]

    good = evaluate_heldout_routing(router_fn=oracle, registry=registry)
    assert good["paraphrase"]["top1_accuracy"] >= 0.99 or good["paraphrase"]["recall_at_k"] >= 0.99
    assert good["multi_tool"]["all_tools_in_top_k"] == 1.0
    assert good["ambiguous"]["any_acceptable_in_top_k"] == 1.0

    blind = evaluate_heldout_routing(router_fn=lambda *_a: [], registry=registry)
    assert blind["paraphrase"]["recall_at_k"] == 0.0
    assert blind["multi_tool"]["all_tools_in_top_k"] == 0.0


def test_auc_helper():
    assert _auc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert _auc([1.0], [1.0]) == 0.5
    assert _auc([], [1.0]) == 0.0


def test_negative_prompts_score_below_real_requests(heldout, registry):
    router = ToolRouter(registry)
    report = evaluate_heldout_routing(
        router_fn=lambda q, _r, k: router.select_tools(q, top_k=k),
        registry=registry,
        score_fn=router.top_score,
    )
    negative = report["negative"]
    assert negative["auc"] >= 0.8
    assert negative["mean_negative_score"] < negative["mean_positive_score"]


def test_heldout_numbers_have_a_floor_but_are_never_tuned_to_one():
    report = run_harness_eval()
    train = report["routing_eval"]
    held = report["routing_heldout"]["paraphrase"]
    assert train["split"] == "train"
    assert held["benchmark_size"] >= 100
    assert held["recall_at_k"] >= 0.7
    assert held["top1_accuracy"] >= 0.4
    assert held["recall_at_k"] < train["recall_at_k"], "a held-out score equal to the train score means leakage"
    summary = format_eval_summary(report)
    assert "HELD-OUT" in summary
    assert "negatives" in summary
    json.dumps(report)
