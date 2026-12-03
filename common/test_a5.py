from unittest.mock import patch

import dspy
import httpx
import pytest

from common.adapter import StaticFirstAdapter
from common.lm import PreflightError, a5_attempt, make_lm
from harness.label_once import LabelOnceProgram


@pytest.mark.parametrize(("count", "expected"), [(26112, 6144), (26113, 6143), (28160, 4096)])
def test_a5_exact_final_budget(monkeypatch, count, expected):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(200, json={"count": count}))
    lm = make_lm("vllm/qwen3.5-9b", a3_context_cap=True, max_tokens=32000)
    messages = [{"role": "user", "content": "fixture"}]
    with patch.object(dspy.LM, "forward", return_value=None) as forward, a5_attempt("final_count"):
        lm.forward(messages=messages)
    assert forward.call_args.kwargs["max_tokens"] == expected
    assert forward.call_args.kwargs["messages"] == messages


def test_a5_uses_exact_retokenization_or_records_error(monkeypatch):
    submitted = []

    def tokenize(url, *, json, **kwargs):
        msg = json["messages"][-1]["content"]
        submitted.append(msg)
        return httpx.Response(200, json={"count": 28161 if "large findings" in msg else 28160})

    monkeypatch.setattr(httpx, "post", tokenize)
    lm = make_lm("vllm/qwen3.5-9b", a3_context_cap=True, max_tokens=32000)
    adapter = StaticFirstAdapter()
    sig = dspy.Signature("findings -> answer")
    with patch.object(dspy.LM, "forward", return_value=None) as forward:
        with a5_attempt("final_count"):
            with pytest.raises(PreflightError, match="28161.*4096") as error:
                lm.forward(messages=adapter.format(sig, [], {"findings": "large findings"}))
        assert lm.preflight_errors == [str(error.value)]
        forward.assert_not_called()
        with a5_attempt("final_count", compact=lambda _: iter([{"findings": "small findings"}]),
                        overflow_kind="clean_stop_overflow"):
            lm.forward(messages=adapter.format(sig, [], {"findings": "large findings"}))
    assert len(submitted) == 3
    assert submitted[-1] == forward.call_args.kwargs["messages"][-1]["content"]
    assert "small findings" in submitted[-1]
    assert dict(lm.a5_compaction_count) == {"clean_stop_overflow": 1}


def test_a5_clean_stop_keeps_full_probe_stdout_and_messages(monkeypatch):
    from harness import label_once

    output = "x" * 4000 + "\n... [truncated, 10 more characters]"
    monkeypatch.setattr(label_once, "run_explore", lambda *args, **kwargs: output)
    captures = []
    adapter = StaticFirstAdapter()

    def probe(**inputs):
        captures.append(adapter.format(label_once.ExploreData, [], inputs))
        return dspy.Prediction(exploration_code="print('fixture')")

    baseline = LabelOnceProgram("fixture", explore_rounds=2)
    candidate = LabelOnceProgram("fixture", explore_rounds=2, a5_phase_caps=True)
    lm = make_lm("vllm/qwen3.5-9b", a3_context_cap=True, max_tokens=32000)
    results = []
    for program in (baseline, candidate):
        program.explore = probe
        with dspy.context(lm=lm):
            findings = program._explore("question", "reference", "description", [])
        results.append(adapter.format(label_once.WriteCountingCodeAfterExplore, [], {
            "question": "question", "reference": "reference", "guidelines": "guide",
            "data_description": "description", "term_tags": "", "previous_error": "", "findings": findings,
        }))
    assert captures[:2] == captures[2:]
    assert results[0] == results[1]
    assert output in results[1][-1]["content"]
    assert not lm.a5_compaction_count


def test_truncated_probe_with_unparseable_output_drops_source_and_continues(monkeypatch):
    from litellm import ModelResponse

    from harness import label_once

    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(200, json={"count": 100}))
    monkeypatch.setattr(label_once, "run_explore", lambda *a, **k: pytest.fail("unparsed code must not execute"))
    captures = []
    responses = iter([
        ("unfinished fields", "length", 3072),
        ("unfinished fields again", "length", 3072),
        ("[[ ## exploration_code ## ]]\n\n[[ ## completed ## ]]", "stop", 15),
    ])

    def forward(self, *, messages, max_tokens, **kwargs):
        assert max_tokens == 3072
        captures.append(messages)
        content, finish_reason, output_tokens = next(responses)
        return ModelResponse(
            model="qwen3.5-9b",
            choices=[{"index": 0, "message": {"role": "assistant", "content": content},
                      "finish_reason": finish_reason}],
            usage={"prompt_tokens": 100, "completion_tokens": output_tokens, "total_tokens": 100 + output_tokens},
        )

    monkeypatch.setattr(dspy.LM, "forward", forward)
    lm = make_lm("vllm/qwen3.5-9b", a3_context_cap=True, max_tokens=32000)
    candidate = LabelOnceProgram("fixture", explore_rounds=2, a5_phase_caps=True)
    with dspy.context(lm=lm, adapter=StaticFirstAdapter()):
        assert candidate._explore("fixture", "reference", "description", []) == ""
    assert len(captures) == 3
    assert "(nothing yet)" in captures[-1][-1]["content"]
    assert dict(lm.a5_compaction_count) == {"truncated": 1}


def test_final_writer_retries_keep_legacy_feedback_and_return_exact_terminal_error():
    program = LabelOnceProgram("fixture", robust_code=True)
    feedback = []

    def fail(**inputs):
        feedback.append(inputs["previous_error"])
        raise PreflightError("A3 prompt leaves no safe output budget: 32256 prompt tokens")

    program.write_code = fail
    _, _, error = program._write({}, [])
    assert feedback == [""] + ["Your previous response could not be parsed: ValueError. Return the fields again."] * 2
    assert error == "A3 prompt leaves no safe output budget: 32256 prompt tokens"
