import json

import pytest

from experiments.gepa_one_round import apply_reflection_edits, reflection_messages


SHORT_EDITS = {'edits': [
    {'kind':'script_format', 'text':'code_exec takes shell commands. After JSON decoding use actual script newlines; put the here-doc closing delimiter alone on its line. Never double-escape script newlines.'},
    {'kind':'bounded_repair', 'text':'After two consecutive command-format or syntax failures, change approach instead of regenerating the same broken command pattern.'},
    {'kind':'finish', 'text':'Reserve the final two turns for completing the requested result and calling finish. Never fabricate a value to submit an answer.'},
]}


def training_record():
    return {'scenario_id':'1','score':0,'feedback':'The answer did not pass.',
            'tool_counts':{'mcp':1,'code':1,'other':0},'error_categories':['value_mismatch']}


def test_reflector_receives_three_scoped_rules_and_unchanged_seed():
    seed = 'Synthetic seed.\nReturn only the requested answer.\n'
    before = seed.encode()
    messages = reflection_messages(seed,[training_record()])
    system = messages[0]['content']
    assert 'one to three' in system and '240 characters' in system
    assert 'actual newlines' in system and 'not literal backslash-n' in system
    assert 'closing delimiter must be alone' in system
    assert 'two consecutive' in system and 'final two turns' in system
    for forbidden in ('report templates','clarification requests','questions to the user','code examples'):
        assert forbidden in system
    assert json.loads(messages[1]['content'])['current_instruction']==seed
    candidate = apply_reflection_edits(seed,SHORT_EDITS)
    assert seed.encode()==before
    assert candidate.startswith(seed+'\n\n')
    assert candidate[len(seed)+2:].splitlines()==[e['text'] for e in SHORT_EDITS['edits']]


@pytest.mark.parametrize('proposed', [
    {'instruction':'rewrite the entire seed'},
    {'edits':[]},
    {'edits':SHORT_EDITS['edits']+[SHORT_EDITS['edits'][0]]},
    {'edits':[SHORT_EDITS['edits'][0],SHORT_EDITS['edits'][0]]},
    {'edits':[{'kind':'report','text':'Add a report'}]},
    {'edits':[{'kind':'clarification','text':'Ask the user'}]},
    {'edits':[{'kind':'code_example','text':'Add an example'}]},
    {'edits':[{'kind':'finish','text':'x'*241}]},
    {'edits':[{'kind':'finish','text':'first\nsecond'}]},
    {'edits':[{'kind':'finish','text':'```python print(7)```'}]},
    {'edits':[{'kind':'finish','text':'','extra':'PRIVATE_REFERENCE'}]},
])
def test_nonminimal_reflection_output_is_rejected(proposed):
    with pytest.raises(ValueError):
        apply_reflection_edits('immutable seed',proposed)


def test_reflection_message_builder_rejects_validation_and_raw_reference():
    record=training_record();record['scenario_id']='5'
    with pytest.raises(ValueError,match='Only approved training'):
        reflection_messages('seed',[record])
    record=training_record();record['gold']='PRIVATE_REFERENCE'
    with pytest.raises(ValueError,match='Unexpected reflection fields'):
        reflection_messages('seed',[record])
