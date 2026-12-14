import copy
from pathlib import Path

import pytest

from config import ROOT
from evaluation.agentic import PlannedRetriever
from evaluation.benchmark import load_corpus, report
from evaluation.evaluate import load_dataset
from evaluation.judge import evaluate_record, occurrences
from rag.models import Chunk, Hit
from scripts.make_demo import create_demo


def test_gold_physical_pages(tmp_path):
    create_demo(tmp_path)
    rows = load_dataset(ROOT/'data/qa_benchmark.json')
    pages, hashes = load_corpus(tmp_path, rows)
    assert len(pages) == 5 and len(hashes) == 2
    assert len({r['question'] for r in rows}) == len(rows) == 12
    wrong = copy.deepcopy(rows)
    wrong[0]['expected_page'][0] = 2
    with pytest.raises(ValueError, match='цитата'):
        load_corpus(tmp_path, wrong)


def test_repeated_citations_and_claims():
    hits = [{'chunk':{'document':'A', 'page':3}}, {'chunk':{'document':'B', 'page':1}}]
    text = 'Первый факт. [1][2] Второй факт [1]. Третий [0].'
    citations = list(occurrences(text, hits))
    assert [c['claim'] for c in citations] == ['Первый факт','Первый факт','Второй факт','Третий']
    assert [c['document'] for c in citations] == ['A','B','A',None]
    assert all(text[c['offset']] == '[' for c in citations)


def test_judge_uses_independent_page_and_preserves_partial_errors():
    calls = []
    class Judge:
        def structured(self, rule, payload):
            calls.append(payload)
            if 'contexts' in payload and 'reference' in payload:
                return {'items':[]}  # wrong count
            return {'items':[{'item':'1','label':1,'reason':'основание в тексте'}]}
    record = {'answer':'Утверждение [1].','reference':{'question':'?', 'expected_answer':'Факт',
              'reference_facts':['Факт']},'contexts':[{'chunk':{'document':'A','page':1,'text':'короткий фрагмент'}}]}
    evaluate_record(record, {('A',1):'полный текст страницы'}, Judge())
    assert calls[-1] == {'1':'Утверждение','document':'A','page':1,'page_text':'полный текст страницы'}
    assert record['scores']['Context Precision'] is None
    assert record['scores']['Citation Accuracy'] == 1
    assert 'context_relevant' in record['errors']


def test_pairing_by_question_not_population():
    def row(id, mode, label):
        return {'id':id,'mode':mode,'reference':{'question':'?', 'question_type':'formula'},
                'judgments':{'claim_supported':[dict(item='a',label=label,reason='test')]},
                'scores':{'Faithfulness':label}}
    rows = [row('1','baseline',1),row('2','baseline',0),row('2','agentic',1)]
    summary,_ = report({'description':'fixture','records':rows})
    assert summary['metrics']['Faithfulness']['paired_delta'] == {'n':1,'mean':1}


def test_planner_only_sees_question_and_retrieved_text():
    a,b = [Hit(Chunk(k,'A',i,k),0.8) for i,k in enumerate(['a','b'],1)]
    class Base:
        top_k = 2
        def retrieve(self, question):
            return [a] if question=='q' else [b,a]
    class Planner:
        def structured(self, rule, data):
            assert data == {'question':'q', 'found':['a']}
            return {'queries':['expanded']}
    retrieval = PlannedRetriever(Base(), Planner())
    assert retrieval.retrieve('q') == [a,b]
    assert retrieval.trace['queries'] == ['expanded']
    assert retrieval.trace['attempts'] == [
        {'query': 'q', 'chunk_ids': ['a']}, {'query': 'expanded', 'chunk_ids': ['b', 'a']},
    ]


def test_empty_retrieval_accounted_without_judge_calls():
    from rag.llm import REFUSAL
    r = dict(reference=dict(question='Q', expected_answer='A', reference_facts=['A']),
             contexts=[], answer=REFUSAL)
    evaluate_record(r,{},None)
    assert r['scores'] == {'Context Recall':0, 'Context Precision':None,
                          'Citation Accuracy':None, 'Faithfulness':None}


def test_full_benchmark_and_offline_report(tmp_path, monkeypatch):
    import csv
    import json
    import time
    import httpx
    import rag.pipeline as pipeline_module
    from evaluation import benchmark
    from rag.gigachat_client import GigaChatClient

    auth_calls = []

    def handler(request):
        if request.url.path.endswith('/oauth'):
            assert request.headers['Authorization'] == 'Basic test-key'
            auth_calls.append(request)
            return httpx.Response(200, json={
                'access_token': 'shared-token',
                'expires_at': int((time.time() + 1800) * 1000),
            })

        assert request.url.path.endswith('/chat/completions')
        assert request.headers['Authorization'] == 'Bearer shared-token'
        payload = json.loads(request.content)
        assert payload['model'] == 'GigaChat-2'
        data = json.loads(payload['messages'][1]['content'])

        def items(keys):
            return {'items': [{'item': key, 'reason': 'тест', 'label': 1} for key in keys]}

        if 'found' in data:
            reply = {'queries': []}
        elif 'sources' in data:
            reply = 'Факт из источника [1].'
        elif 'facts' in data:
            reply = items(data['facts'])
        elif 'page_text' in data:
            reply = items(['1'])
        elif 'answer' in data:
            reply = items(['Утверждение'])
        else:
            reply = items(data['contexts'])
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return httpx.Response(200, json={
            'choices': [{'finish_reason': 'stop', 'message': {'content': text}}],
        })

    monkeypatch.setenv('GIGACHAT_CREDENTIALS', 'test-key')
    monkeypatch.setenv('GIGACHAT_MODEL', 'GigaChat-2')
    for variable in ['RAG_PROVIDER', 'JUDGE_PROVIDER', 'PLANNER_PROVIDER']:
        monkeypatch.setenv(variable, 'yandex')  # Legacy local settings are ignored.
    folder = tmp_path/'run'
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        monkeypatch.setattr(pipeline_module, 'GigaChatClient',
                            lambda **kwargs: GigaChatClient(**kwargs, http_client=http))
        benchmark.run_benchmark(ROOT/'data/qa_benchmark.json', folder)
    assert len(auth_calls) == 1
    saved = json.loads((folder/'run.json').read_text())
    assert len(saved['records']) == 24
    assert not any(r.get('error') or r['errors'] for r in saved['records'])
    assert saved['providers'] == {
        'generator': 'gigachat', 'planner': 'gigachat', 'judge': 'gigachat',
    }
    assert {call['role'] for r in saved['records'] for call in r['model_calls']} == {
        'generator', 'planner', 'judge',
    }
    assert any(all(value == 1 for value in r['scores'].values()) for r in saved['records'])
    summary = (folder/'summary.json').read_bytes()
    sheet = folder/'manual_review.csv'
    with sheet.open(encoding='utf-8-sig') as f:
        assert any(row['metric']=='reference_fact_found' for row in csv.DictReader(f))
    sheet.write_text('reviewer edits')
    benchmark.write_report(folder)
    assert (folder/'summary.json').read_bytes() == summary
    assert sheet.read_text() == 'reviewer edits'
