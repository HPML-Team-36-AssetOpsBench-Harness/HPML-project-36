import json
import os
from types import SimpleNamespace

import dspy
import httpx
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

from common.adapter import StaticFirstAdapter
from common.lm import a5_attempt, make_lm
from evaluation import scenario
from profiling.wave3_capture import BYTE_VALUES, analyze, private_observer


@pytest.fixture
def tokenizer():
    tokenizer = Tokenizer(models.BPE({character: index for character, index in BYTE_VALUES.items()}, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens([AddedToken("<fixture-eos>", special=True)])
    return tokenizer


def response(tokenizer, text, **overrides):
    ids = tokenizer.encode(text + "<fixture-eos>").ids
    return {"phase": "final_count", "format": "chat", "text": text,
            "token_ids": ids, "output_tokens": len(ids), "finish": "stop"} | overrides


def test_writer_uses_real_field_parser_and_conserves_tokens(tokenizer):
    text = (
        "[[ ## reasoning ## ]]\nPlan 🛠\n[[ ## aggregation_code ## ]]\n"
        "```python\ndef aggregate(rows):\n    return 1\n```\n[[ ## completed ## ]]\ntrailing prose"
    )
    result = analyze(response(tokenizer, text), tokenizer)
    assert result["fields"]["reasoning"] == len("Plan 🛠\n".encode()) + 1
    assert sum(result["fields"].values()) == result["total"]
    assert result["anatomy"]["code"] == len("def aggregate(rows):\n    return 1\n")
    assert result["anatomy"]["omitted_special"] == 1
    assert result["cutoffs"]["completion_marker"] == {"identical": True, "tokens_saved": 16}
    assert result["cutoffs"]["closing_fence"]["identical"]


def test_incomplete_fence_is_never_candidate(tokenizer):
    text = "[[ ## exploration_code ## ]]\n```python\nprint('wonum')"
    result = analyze(response(tokenizer, text, phase="explore_1", finish="length"), tokenizer)
    assert result["cutoffs"] == {}
    assert result["length_diagnostics"]["wonum_literals"] == 1
    assert not result["length_diagnostics"]["parsed_python"]


def test_json_fallback_ignores_chat_stop_marker(tokenizer):
    text = json.dumps({"reasoning": "[[ ## completed ## ]]", "aggregation_code": "print(1)"})
    result = analyze(response(tokenizer, text, format="json"), tokenizer)
    assert result["cutoffs"] == {}
    assert result["fields"]["aggregation_code"] == len("print(1)")


def test_capture_resides_inside_private_output_root(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path / "private"))
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="HARNESS_OUT_DIR"):
        private_observer(outside, "1", 0)
    directory = tmp_path / "private" / "session"
    directory.mkdir()
    observer = private_observer(directory, "1", 0)
    observer({"choices": [{"message": {"content": "fixture"}, "token_ids": [1], "finish_reason": "stop"}],
              "usage": {"completion_tokens": 1}},
             SimpleNamespace(phase="explore_1", output_format="chat"))
    path, = directory.iterdir()
    if os.name != "nt":  # Windows only has a read-only bit, not POSIX permission modes
        assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_text())["token_ids"] == [1]


def test_vllm_token_ids_survive_dspy_transport(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    monkeypatch.setenv("LM_REASONING", "off")
    monkeypatch.setenv("VLLM_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: httpx.Response(200, json={"count": 80}))
    completion = "[[ ## exploration_code ## ]]\nprint(1)\n[[ ## completed ## ]]"

    def post(request):
        body = json.loads(request.content)
        assert body["return_token_ids"] is True
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["max_tokens"] == 3072
        return httpx.Response(
            200, request=request,
            json={"id": "fixture", "object": "chat.completion", "created": 1, "model": "qwen3.5-9b",
                  "choices": [{"index": 0, "finish_reason": "stop", "token_ids": [1, 2],
                               "message": {"role": "assistant", "content": completion}}],
                  "usage": {"prompt_tokens": 80, "completion_tokens": 2, "total_tokens": 82}},
        )

    class FixtureClient(httpx.Client):
        def __init__(self, *, transport=None, **kwargs):
            super().__init__(transport=httpx.MockTransport(post), **kwargs)

    monkeypatch.setattr(httpx, "Client", FixtureClient)
    lm = make_lm("vllm/qwen3.5-9b", a3_context_cap=True, vllm_single_attempt=True, temperature=0)
    lm.response_observer = private_observer(tmp_path, "1", 0)
    with dspy.context(lm=lm, adapter=StaticFirstAdapter()), a5_attempt("explore_1"):
        prediction = dspy.Predict("question -> exploration_code")(question="fixture")
    assert prediction.exploration_code == "print(1)"
    row = json.loads((tmp_path / "private-completions-1-0.jsonl").read_text())
    assert row["token_ids"] == [1, 2]
    assert row["output_tokens"] == lm.output_tokens == 2


def test_train_manifest_blocks_other_splits_before_combined_file_read(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    monkeypatch.setattr(scenario, "SPLITS_FILE", tmp_path / "must-not-open")
    manifest = tmp_path / "frozen-train.json"
    manifest.write_text(json.dumps({"stage": "train-full", "ids": list(range(1, 33))}))
    monkeypatch.setenv("HPML_TRAIN_ONLY_MANIFEST", str(manifest))
    assert scenario.load_split("train") == list(map(str, range(1, 33)))
    with pytest.raises(PermissionError):
        scenario.load_split("test", allow_test=True)
    with pytest.raises(PermissionError):
        scenario.load_scenario("99", allow_test=True)
