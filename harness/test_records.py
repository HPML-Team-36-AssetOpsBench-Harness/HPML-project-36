import pytest

from harness.records import parse_workorders


def test_pinned_fork_envelope_all_records():
    rows = [{'wonum': 'synthetic-a'}, {'wonum': 'synthetic-b'}]
    payload = {'success': True, 'data': {'workorders': rows, 'totalCount': 2}}
    assert parse_workorders(payload) == rows


def test_legacy_payload_remains_supported():
    assert parse_workorders({'work_orders': [{'wonum': 'synthetic'}], 'total': 1}) == [{'wonum': 'synthetic'}]


def test_fastmcp_structured_result_wrapper():
    assert parse_workorders({'result': {'work_orders': [{'wonum': 'synthetic'}], 'total': 1}}) == [{'wonum': 'synthetic'}]


@pytest.mark.parametrize('payload', [
    {'success': False, 'error': 'synthetic failure'},
    {'success': True, 'data': {'workorders': [{'wonum': 'a'}], 'totalCount': 2}},
    {'work_orders': [{'wonum': 'a'}, {'wonum': 'a'}], 'total': 2},
    {'work_orders': [{'description': 'synthetic'}], 'total': 1},
    {'work_orders': [], 'total': 0},
])
def test_incomplete_or_ambiguous_coverage_is_rejected(payload):
    with pytest.raises((ValueError, RuntimeError)):
        parse_workorders(payload)
