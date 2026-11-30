from profiling.vllm_metrics import diff, parse, summary_line

BEFORE = """
# HELP vllm:prompt_tokens_total Prompt tokens.
vllm:prompt_tokens_total{model_name="qwen3.5-9b"} 1000.0
vllm:generation_tokens_total{model_name="qwen3.5-9b"} 500.0
vllm:request_success_total{finished_reason="stop",model_name="qwen3.5-9b"} 2.0
vllm:prefix_cache_queries_total{model_name="qwen3.5-9b"} 1000.0
vllm:prefix_cache_hits_total{model_name="qwen3.5-9b"} 0.0
vllm:time_to_first_token_seconds_bucket{le="0.5",model_name="qwen3.5-9b"} 2.0
vllm:time_to_first_token_seconds_bucket{le="1.0",model_name="qwen3.5-9b"} 2.0
vllm:time_to_first_token_seconds_bucket{le="+Inf",model_name="qwen3.5-9b"} 2.0
vllm:time_to_first_token_seconds_count{model_name="qwen3.5-9b"} 2.0
vllm:time_to_first_token_seconds_sum{model_name="qwen3.5-9b"} 0.6
vllm:spec_decode_num_drafts_total{engine="0"} 3.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 2.0
vllm:cache_config_info{enable_prefix_caching="True",cache_dtype="auto"} 1.0
"""

AFTER = """
vllm:prompt_tokens_total{model_name="qwen3.5-9b"} 5000.0
vllm:generation_tokens_total{model_name="qwen3.5-9b"} 2500.0
vllm:request_success_total{finished_reason="stop",model_name="qwen3.5-9b"} 5.0
vllm:request_success_total{finished_reason="length",model_name="qwen3.5-9b"} 1.0
vllm:prefix_cache_queries_total{model_name="qwen3.5-9b"} 5000.0
vllm:prefix_cache_hits_total{model_name="qwen3.5-9b"} 3000.0
vllm:time_to_first_token_seconds_bucket{le="0.5",model_name="qwen3.5-9b"} 3.0
vllm:time_to_first_token_seconds_bucket{le="1.0",model_name="qwen3.5-9b"} 6.0
vllm:time_to_first_token_seconds_bucket{le="+Inf",model_name="qwen3.5-9b"} 6.0
vllm:time_to_first_token_seconds_count{model_name="qwen3.5-9b"} 6.0
vllm:time_to_first_token_seconds_sum{model_name="qwen3.5-9b"} 3.4
vllm:spec_decode_num_draft_tokens_total{model_name="qwen3.5-9b"} 100.0
vllm:spec_decode_num_accepted_tokens_total{model_name="qwen3.5-9b"} 70.0
vllm:spec_decode_num_drafts_total{engine="0"} 53.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 42.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{position="1",engine="0"} 30.0
"""


def _snap(text, t):
    return {"time": t, "metrics": parse(text), "version": "0.x", "cache_config": None}


def test_parse_skips_comments_and_keeps_labels():
    m = parse(BEFORE)
    assert m['vllm:prompt_tokens_total{model_name="qwen3.5-9b"}'] == 1000.0
    assert not any(k.startswith("#") for k in m)


def test_diff_counts_rates_and_quantiles():
    d = diff(_snap(BEFORE, 0.0), _snap(AFTER, 100.0))
    assert d["prompt_tokens"] == 4000 and d["generation_tokens"] == 2000
    assert d["requests"] == 4  # summed over finished_reason labels: 6 - 2
    assert d["length_requests"] == 1
    assert d["prefix_hit_rate"] == 0.75  # 3000 hits / 4000 queries in the window
    assert d["output_tokens_per_s"] == 20.0
    ttft = d["ttft_s"]
    assert ttft["count"] == 4 and abs(ttft["mean"] - 0.7) < 1e-9
    # window buckets: <=0.5: 1, <=1.0: 4 -> median (rank 2) lies in (0.5, 1.0]
    assert 0.5 < ttft["p50"] <= 1.0
    assert abs(d["spec_acceptance"] - 0.7) < 1e-9
    assert d["spec_rounds"] == 50 and d["spec_accepted_by_position"] == {"0": 40, "1": 30}
    assert d["tpot_s"] is None  # not exported in this fake: reported as missing, not zero
    assert "prefix-cache hit rate 75.0%" in summary_line(d)
