import os
import logging
from dataclasses import replace

import streamlit as st
from config import Settings
from rag.models import Hit
from rag.pipeline import build_pipeline, ingest
from rag.retrieval_agent import RetrievalAgent
from rag.retriever import build_retriever
from rag.uploads import save_uploaded_pdf
from rag.vector_store import VectorStore


def show_hit(label: str, hit: Hit) -> None:
    with st.expander(label):
        st.text(hit.chunk.text)
        st.caption(f'Косинусное сходство · {hit.score:.3f}')


st.set_page_config(page_title='MIFI-Agent', page_icon='📚')
st.title('📚 MIFI-Agent')

try:
    settings = Settings.load()
except ValueError as exc:
    st.error(str(exc))
    st.stop()
provider = os.getenv('RAG_PROVIDER', 'gigachat')
st.caption(f'Вопросы по вашим PDF · {provider} · источники с номерами страниц')
mode = st.radio('Режим', ('Ответ с источниками', 'Поиск фрагментов'), horizontal=True)
search_only = mode == 'Поиск фрагментов'
if provider == 'gigachat':
    key = st.text_input(
        'Ключ GigaChat',
        type='password',
        placeholder='Вставьте Authorization key',
        help='Ключ действует в текущем сеансе. Для поиска фрагментов он не нужен.',
    ).strip()
    if key:
        settings = replace(settings, credentials=key)
    elif settings.credentials:
        st.caption('Используется ключ из настроек. Чтобы заменить его на время сеанса, заполните поле.')
with st.sidebar:
    st.header('Учебные материалы')
    uploads = st.file_uploader('Загрузите методички PDF', type=['pdf'], accept_multiple_files=True)
    st.caption(f'До {settings.max_upload_mb} МБ на файл. PDF должен содержать текстовый слой.')
    if st.button('Сохранить PDF'):
        if not uploads:
            st.warning('Сначала выберите хотя бы один PDF.')
        else:
            for uploaded in uploads:
                try:
                    path = save_uploaded_pdf(uploaded.name, uploaded.getvalue(), settings.pdf_dir,
                                             settings.max_upload_mb * 1024 * 1024)
                    st.success(f'Сохранён: {path.name}')
                except Exception as exc:
                    logging.getLogger(__name__).warning('Ошибка PDF: %s', type(exc).__name__)
                    st.error(f'{uploaded.name}: {exc}')
            st.info('Для поиска по сохранённым файлам нажмите «Индексировать PDF».')
    st.caption('Индексация и поиск выполняются локально.')
    if not search_only:
        st.caption(f'Для ответа вопрос и найденные фрагменты получает модель {provider}.')
    if st.button('Индексировать PDF', help='Пересоздаёт индекс на этом компьютере.'):
        try:
            with st.spinner('Индексируем PDF локально…'):
                count = ingest(settings)
            st.session_state.pop('retrieval_result', None)
            st.success(f'Готово: {count} фрагментов. Можно задавать вопросы.')
        except Exception as exc:
            logging.getLogger(__name__).warning('Ошибка индексации: %s', type(exc).__name__)
            st.error(str(exc))
    try:
        meta = VectorStore(settings.index_path).metadata()
        st.caption(f"В индексе: {meta['count']} фрагментов · {meta['model']}")
    except (FileNotFoundError, OSError):
        st.caption('Индекс ещё не создан.')
    except Exception:
        st.warning('Не удалось прочитать индекс. Пересоздайте его.')
if search_only:
    agent = RetrievalAgent(build_retriever(settings))
    result = st.session_state.get('retrieval_result')
    with st.form('retrieval'):
        query = st.text_area('Поисковый запрос', max_chars=4000)
        new_search = st.form_submit_button('Новый поиск')
        retry = st.form_submit_button('Уточнить поиск')
    if new_search or retry:
        try:
            if retry and result is None:
                raise ValueError('Сначала начните новый поиск.')
            result = agent.search(query, previous=result if retry else None)
            st.session_state.retrieval_result = result
        except Exception as exc:
            logging.getLogger(__name__).warning('Ошибка поиска: %s', type(exc).__name__)
            st.error(str(exc))
    if result is not None:
        if not result.hits:
            st.info('Фрагменты выше порога сходства не найдены.')
        for i, hit in enumerate(result.hits, 1):
            show_hit(f'[{i}] {hit.chunk.document} · PDF-страница {hit.chunk.page}', hit)
        with st.expander('История поиска', expanded=True):
            for attempt in result.attempts:
                st.text(f'{attempt.query} · найдено фрагментов: {len(attempt.hits)}')
            st.caption(f'Использовано повторных поисков · {len(result.attempts) - 1} из {agent.max_retries}')
else:
    with st.form('question'):
        question = st.text_area('Ваш вопрос', max_chars=4000)
        submitted = st.form_submit_button('Найти ответ')
    if submitted:
        try:
            if not question.strip():
                raise ValueError('Введите вопрос')
            if provider == 'gigachat' and not settings.credentials:
                raise ValueError('Введите ключ GigaChat над вопросом или задайте GIGACHAT_CREDENTIALS в .env.')
            with st.spinner('Ищем фрагменты и готовим ответ…'):
                answer = build_pipeline(settings).ask(question)
            st.markdown(answer.text)
            for i, hit in enumerate(answer.hits, 1):
                label = 'использован' if i in answer.citation_ids else 'найден'
                show_hit(f'[{i}] {hit.chunk.document} · PDF-страница {hit.chunk.page} · {label}', hit)
            st.caption('Проверьте подтверждение утверждения. Нумерация страниц — от начала PDF.')
        except Exception as exc:
            logging.getLogger(__name__).warning('Ошибка ответа: %s', type(exc).__name__)
            st.error(str(exc))
