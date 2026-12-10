import time

import httpx

from rag.answer_agent import AnswerAgent
from rag.gigachat_client import GigaChatClient
from rag.models import Chunk, Hit


def demo_response(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith('/oauth'):
        return httpx.Response(200, json={
            'access_token': 'demo-token', 'expires_at': int((time.time() + 1800) * 1000),
        })
    return httpx.Response(200, json={'choices': [{
        'finish_reason': 'stop',
        'message': {'content': (
            'Матрица — прямоугольная таблица элементов, расположенных в строках и столбцах [2]. '
            'Размер матрицы задают числом строк и числом столбцов [1].'
        )},
    }]})


def main() -> None:
    question = 'Что такое матрица и как указывают её размер?'
    hits = [
        Hit(Chunk('demo-size', 'demo_algebra.pdf', 5,
                  'Размер матрицы задают числом строк и числом столбцов.'), 0.93),
        Hit(Chunk('demo-definition', 'demo_algebra.pdf', 4,
                  'Матрица — прямоугольная таблица элементов в строках и столбцах.'), 0.88),
    ]
    transport = httpx.MockTransport(demo_response)
    with httpx.Client(transport=transport) as http:
        client = GigaChatClient('demo-key', http_client=http)
        draft = AnswerAgent(client).draft(question, hits)

    print('Демонстрация на искусственных фрагментах с подменённым ответом API.')
    print(question)
    print(draft.text)
    for number in draft.citation_ids:
        chunk = draft.sources[number].chunk
        print(f'[{number}] {chunk.document}, PDF-страница {chunk.page}, фрагмент {chunk.id}')


if __name__ == '__main__':
    main()
