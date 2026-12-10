"""Semantic judgments and the evidence needed to audit them."""
import re
from dataclasses import asdict
from rag.models import Answer
from evaluation.metrics import score
from rag.llm import REFUSAL

FAITH = 'Разбей ответ на все атомарные фактические утверждения. Для каждого проверь, следует ли оно целиком из совокупности найденных текстов. Для чистого отказа список пуст.'
PRECISION = 'Для каждого найденного фрагмента по порядку укажи, помогает ли он ответить на вопрос согласно эталону. Для вопроса без ответа помечай фрагмент только если он явно отвечает на вопрос.'
RECALL = 'Для каждого эталонного факта по порядку укажи, следует ли он из совокупности найденных текстов, включая простой расчёт.'
CITATION = 'Проверь, подтверждает ли текст этой физической страницы всё утверждение рядом со ссылкой. Отсутствие основания или противоречие означает 0.'
FORMAT = (' Верни {"items":[{"item":"текст утверждения или номер объекта",'
          '"label":0,"reason":"конкретное объяснение по-русски"}]}. '
          'label — целое 0 или 1. Для нумерованных объектов item — их номер строкой.')


def judge_items(chat, rule, payload, expected=None):
    if expected == []:
        return []
    items = chat.structured(rule + FORMAT, payload)['items']
    if not isinstance(items, list):
        raise ValueError('Ожидался список суждений')
    for item in items:
        if (type(item.get('label')) is not int or item['label'] not in (0, 1)
                or any(not isinstance(item.get(k), str) or not item[k].strip()
                       for k in ('item', 'reason'))):
            raise ValueError('Неполное или недопустимое суждение')
    if expected is not None and [entry['item'] for entry in items] != expected:
        raise ValueError('Число или порядок суждений не совпадает с заданием')
    return items


def occurrences(answer, contexts):
    previous_end = 0
    last_claim = ''
    for match in re.finditer(r'\[(\d+)\]', answer):
        before = answer[previous_end:match.start()].strip()
        # A citation can follow terminal punctuation. Consecutive citations
        # attach to the same claim, including when separated by a comma.
        if before.strip(' .,;:'):
            parts = re.split(r'(?<=[.!?])\s+|\n+', before.rstrip('.!? '))
            last_claim = parts[-1].strip()
        number = int(match[1])
        chunk = contexts[number-1]['chunk'] if 1 <= number <= len(contexts) else {}
        yield {'offset': match.start(), 'number': number, 'claim': last_claim,
               'document': chunk.get('document'), 'page': chunk.get('page')}
        previous_end = match.end()


def numbered(values):
    return {str(i): value for i, value in enumerate(values, 1)}


def evaluate_record(record, pages, chat):
    ref = record['reference']
    chunks = [h['chunk']['text'] for h in record['contexts']]
    contexts = numbered(chunks)
    facts = numbered(ref['reference_facts'])
    record.update(judgments={}, errors={}, citations=[])
    judgments = record['judgments']
    tasks = [
        ('claim_supported', FAITH, {'answer': record['answer'], 'contexts': contexts}, None),
        ('context_relevant', PRECISION, {'question': ref['question'], 'reference': ref['expected_answer'],
                                         'contexts': contexts}, list(contexts)),
        ('reference_fact_found', RECALL, {'facts': facts, 'contexts': contexts}, list(facts))]
    for key, rule, data, expected in tasks:
        try:
            if key == 'claim_supported' and record['answer'].strip() == REFUSAL:
                judgments[key] = []
            elif key == 'reference_fact_found' and not contexts:
                judgments[key] = [{'item': i, 'label': 0, 'reason': 'Поиск не вернул ни одного фрагмента.'}
                                  for i in facts]
            else:
                judgments[key] = judge_items(chat, rule, data, expected)
        except Exception as exc:
            record['errors'][key] = str(exc)
    citation_items = []
    for citation in occurrences(record['answer'], record['contexts']):
        record['citations'].append(citation)
        try:
            if citation['document'] is None or not citation['claim']:
                item = {'item': '1', 'reason': 'Отсутствует источник или утверждение.', 'label': 0}
            else:
                citation['page_text'] = pages[citation['document'], citation['page']]
                item, = judge_items(chat, CITATION, {
                    '1': citation['claim'], 'document': citation['document'],
                    'page': citation['page'], 'page_text': citation['page_text']}, ['1'])
            citation['judgment'] = item
            citation_items.append(item)
        except Exception as exc:
            citation['error'] = str(exc)
            record['errors']['citation_correct'] = 'Ошибка проверки ссылки, см. citations'
    if 'citation_correct' not in record['errors']:
        judgments['citation_correct'] = citation_items
    record['scores'] = score({key: [item['label'] for item in items]
                              for key, items in judgments.items()})


class EvaluationAgent:
    """Evaluate one pipeline answer with an injected structured-output judge."""

    def __init__(self, judge):
        self.judge = judge

    def evaluate(self, answer: Answer, reference: dict, pages: dict) -> dict:
        record = {
            'reference': reference,
            'answer': answer.text,
            'contexts': [asdict(hit) for hit in answer.hits],
        }
        evaluate_record(record, pages, self.judge)
        return record
