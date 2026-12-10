"""Run both retrieval modes or rebuild their report from saved judgments."""
import argparse
import csv
import platform
from datetime import datetime, timezone
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean

from config import Settings
from evaluation.agentic import PlannedRetriever
from evaluation.evaluate import load_dataset
from evaluation.judge import EvaluationAgent
from evaluation.metrics import score
from rag.chat_provider import ChatProvider
from rag.llm import REFUSAL
from rag.pdf_parser import parse_pdf
from rag.pipeline import build_pipeline, Pipeline, ingest

MODES = ('baseline', 'agentic')
METRICS = tuple(score({}))


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    tmp.replace(path)


def load_corpus(folder, rows):
    pages, hashes = {}, {}
    for path in sorted(folder.rglob('*')):
        if path.is_file() and path.suffix.lower() == '.pdf':
            doc = path.relative_to(folder).as_posix()
            hashes[doc] = sha256(path.read_bytes()).hexdigest()
            for page in parse_pdf(path, doc):
                pages[doc, page.page] = page.text
    for row in rows:
        facts = row.get('reference_facts')
        if not isinstance(facts, list) or any(not isinstance(f, str) or not f.strip() for f in facts):
            raise ValueError(f'Некорректные reference_facts: {row["question"]}')
        if bool(facts) != (row['question_type'] != 'unanswerable'):
            raise ValueError('Проверьте эталонные факты вопроса')
        for doc, n, excerpt in zip(row['expected_document'], row['expected_page'], row['expected_context']):
            if type(n) != int or not excerpt.strip() or ' '.join(excerpt.split()) not in ' '.join(pages[doc,n].split()):
                raise ValueError(f'Эталонная цитата не найдена: {doc}, стр. {n}')
    return pages, hashes


def score_record(record):
    labels = {key: [item['label'] for item in items]
              for key, items in record.get('judgments', {}).items()}
    return score(labels)


def report(run):
    records = run['records']
    lines = ['# Сравнение обычного и агентного поиска', '', run['description'], '',
             '| Метрика | Обычный (среднее · n) | Агентный (среднее · n) | Разность на общих вопросах · n |',
             '|---|---:|---:|---:|']
    summary = {}
    for metric in METRICS:
        values = {}
        for mode in MODES:
            values[mode] = {}
            for r in records:
                if r['mode'] != mode or 'error' in r:
                    continue
                value = score_record(r)[metric]
                if value is not None:
                    values[mode][r['id']] = value
        both = values['agentic'].keys() & values['baseline'].keys()
        diffs = [values['agentic'][i] - values['baseline'][i] for i in sorted(both)]
        stats = {mode: list(values[mode].values()) for mode in MODES}
        stats['paired_delta'] = diffs
        summary[metric] = {k: {'mean': mean(v) if v else None, 'n':len(v)} for k,v in stats.items()}
        cells = [f'{mean(v):.3f} · {len(v)}' if v else '— · 0' for v in stats.values()]
        lines.append('| ' + ' | '.join([metric, *cells]) + ' |')
    lines += ['', 'n — вопросы с определённой метрикой. Разность равна агентной оценке минус обычная.',
              'Faithfulness — доля подтверждённых утверждений. Context Precision — average precision по рангу полезных фрагментов. Context Recall — доля покрытых эталонных фактов. Citation Accuracy — доля подтверждённых вхождений ссылок.',
              '', '## Вопросы для разбора', '']
    problems = []
    counts = {}
    for mode in MODES:
        subset = [r for r in records if r['mode'] == mode]
        counts[mode] = dict(attempted=len(subset), generation_errors=sum('error' in r for r in subset),
                            with_judge_errors=sum(bool(r.get('errors')) for r in subset),
                            evaluated=sum(any(x is not None for x in score_record(r).values()) for r in subset))
    for r in records:
        issues = [r['error']] if 'error' in r else list(r.get('errors',{}).values())
        for key, items in r.get('judgments', {}).items():
            for i in items:
                if not i['label']:
                    issues.append(f"{key} ({i['item']}) — {i['reason']}")
        if 'answer' in r:
            refused = r['answer'].strip() == REFUSAL
            if refused != (r['reference']['question_type'] == 'unanswerable'):
                issues.append('Проверьте обоснованность ответа или отказа.')
        if issues:
            problems.append({'id': r['id'], 'mode': r['mode'], 'issues': issues})
            lines.append(f"- **{r['id']} · {r['mode']}** {r['reference']['question']} — " + ' '.join(issues))
    if not problems:
        lines.append('Замечаний по сохранённой разметке нет.')
    lines.extend(['', '## Охват', ''])
    for mode, c in counts.items():
        lines.append(f"- {mode}: попыток {c['attempted']}, оценено хотя бы по одной метрике {c['evaluated']}, ошибок получения ответа {c['generation_errors']}, вопросов с ошибкой судьи {c['with_judge_errors']}.")
    lines.extend(['', '## Оценки по вопросам', '',
                  '| Вопрос | Режим | Faithfulness | Context Precision | Context Recall | Citation Accuracy |',
                  '|---|---|---:|---:|---:|---:|'])
    for r in records:
        values = score_record(r)
        cells = [f'{values[m]:.3f}' if values[m] is not None else '—' for m in METRICS]
        lines.append('| ' + ' | '.join([r['id'], r['mode'], *cells]) + ' |')
    return {'metrics':summary, 'counts':counts, 'problems':problems}, '\n'.join(lines)+'\n'


def review_sheet(folder, records):
    path = folder / 'manual_review.csv'
    if path.exists():
        return
    fields = ['question_id', 'mode', 'question', 'answer', 'metric', 'item', 'evidence',
              'document', 'page', 'offset', 'judge_label', 'judge_reason', 'human_label',
              'reviewer', 'comment']
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in records:
            for key, items in r.get('judgments', {}).items():
                for index, item in enumerate(items):
                    chunks = [h['chunk'] for h in r['contexts']]
                    row = dict(question_id=r['id'], mode=r['mode'], question=r['reference']['question'],
                               answer=r['answer'], metric=key, item=item['item'],
                               judge_label=item['label'], judge_reason=item['reason'])
                    if key == 'citation_correct':
                        c = r['citations'][index]
                        row.update(item=c['claim'], evidence=c.get('page_text',''), document=c['document'],
                                   page=c['page'], offset=c['offset'])
                    elif key == 'context_relevant':
                        c = chunks[index]
                        row.update(item=c['text'], document=c['document'], page=c['page'],
                                   evidence=r['reference']['expected_answer'])
                    else:
                        row['evidence'] = '\n'.join(f"{h['document']} p.{h['page']}: {h['text']}" for h in chunks)
                        if key == 'reference_fact_found':
                            row['item'] = r['reference']['reference_facts'][index]
                    writer.writerow(row)


def write_report(folder):
    run = json.loads((folder/'run.json').read_text(encoding='utf8'))
    summary, markdown = report(run)
    review_sheet(folder, run['records'])
    save(folder/'summary.json', summary)
    (folder/'report.md').write_text(markdown, encoding='utf8')


class RecordedChat:
    """Keep actual model replies, including malformed output, for later review."""
    structured = ChatProvider.structured

    def __init__(self, client, role, cache=False):
        self.client, self.role = client, role
        self.cache = {} if cache else None
        self.calls = []

    def post(self, path, payload):
        key = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        call = {'role': self.role, 'request': payload}
        self.calls.append(call)
        try:
            if self.cache is not None and key in self.cache:
                reply = self.cache[key]
                call['reused_identical_judgment'] = True
            else:
                reply = self.client.post(path, payload)
                if self.cache is not None:
                    self.cache[key] = reply
            call['choices'] = reply['choices']
            if 'model' in reply:
                call['model_returned'] = reply['model']
            return reply
        except Exception as exc:
            call['error'] = str(exc)
            raise


def run_benchmark(dataset, folder, pdf_dir=None):
    settings = Settings.load()
    rows = load_dataset(dataset)
    provider = os.getenv('JUDGE_PROVIDER')
    if not provider:
        raise ValueError('Для замеров укажите JUDGE_PROVIDER')
    judge = ChatProvider(provider, 'JUDGE')
    planner_provider = os.getenv('PLANNER_PROVIDER', '').strip()
    if not planner_provider and provider == 'yandex':
        raise ValueError('Для парного бенчмарка задайте PLANNER_PROVIDER отдельно от судьи Yandex')
    planner = ChatProvider(planner_provider or judge.name, 'PLANNER')
    folder.mkdir(parents=True, exist_ok=False)
    if pdf_dir is None:
        from scripts.make_demo import create_demo
        pdf_dir = folder/'pdfs'
        create_demo(pdf_dir)
    pages, hashes = load_corpus(pdf_dir, rows)
    settings = replace(settings, pdf_dir=pdf_dir, index_path=folder/'index.sqlite')
    ingest(settings)
    base = build_pipeline(settings)
    planned = PlannedRetriever(base.retriever, planner)
    pipelines = {'baseline':base, 'agentic':Pipeline(planned, base.generator)}
    run = {'description': f'Генератор {base.generator.model}, планировщик {planner.model}, судья {judge.model}. Корпус: {", ".join(hashes)}.',
           'dataset_sha256':sha256(dataset.read_bytes()).hexdigest(), 'pdf_sha256':hashes,
           'providers':{'generator': os.getenv('RAG_PROVIDER','gigachat'), 'judge':judge.name, 'planner':planner.name},
           'top_k':settings.top_k, 'threshold':settings.min_similarity,
           'chunk_size':settings.chunk_size, 'overlap':settings.chunk_overlap,
           'records':[]}
    run['started_utc'] = datetime.now(timezone.utc).isoformat()
    run['python'] = platform.python_version()
    run['source_sha256'] = {str(p):sha256(p.read_bytes()).hexdigest()
                            for path in ('evaluation', 'rag') for p in sorted(Path(path).glob('*.py'))}
    judge_log = RecordedChat(judge, 'judge', cache=True)
    evaluator = EvaluationAgent(judge_log)
    planner_log = RecordedChat(planner, 'planner')
    generator_log = RecordedChat(base.generator.client, 'generator')
    planned.chat = planner_log
    base.generator.client = generator_log
    for i, row in enumerate(rows,1):
        for mode, pipeline in pipelines.items():
            r = {'id':f'Q{i:02}', 'reference':row, 'mode':mode}
            try:
                answer = pipeline.ask(row['question'])
                r.update(evaluator.evaluate(answer, row, pages))
            except Exception as exc:
                r['error'] = f'{type(exc).__name__}: {exc}'
            if mode == 'agentic':
                r['search'] = dict(planned.trace)
            r['model_calls'] = planner_log.calls + generator_log.calls + judge_log.calls
            for log in (planner_log, generator_log, judge_log):
                log.calls = []
            run['records'].append(r)
            save(folder/'run.json', run)
    write_report(folder)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['run','report'])
    cli.add_argument('folder', type=Path)
    cli.add_argument('--dataset', type=Path, default=Path('data/qa_benchmark.json'))
    cli.add_argument('--pdf-dir', type=Path)
    args = cli.parse_args()
    if args.action == 'run':
        run_benchmark(args.dataset, args.folder, args.pdf_dir)
    else:
        write_report(args.folder)
