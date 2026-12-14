import os
import logging
import streamlit as st
from config import Settings
from rag.models import Answer, Hit
from rag.pipeline import build_pipeline, build_revision_pipeline, ingest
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
if not search_only and provider == 'gigachat' and not settings.credentials:
    st.info('Добавьте Authorization key в GIGACHAT_CREDENTIALS в файле .env. '
            'Загрузка, индексация и поиск фрагментов работают без ключа.')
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
    revision_enabled = st.checkbox('Проверить и исправить ответ')
    with st.form('question'):
        question = st.text_area('Ваш вопрос', max_chars=4000)
        submitted = st.form_submit_button('Найти ответ')
    if submitted:
        try:
            if not question.strip():
                raise ValueError('Введите вопрос')
            with st.spinner('Ищем фрагменты и готовим ответ…'):
                if revision_enabled:
                    reviewed = build_revision_pipeline(settings).ask(question)
                    draft = reviewed.final
                    # Preserve the stable citation numbers in the source cards.
                    answer = Answer(draft.text, [], draft.citation_ids)
                else:
                    answer = build_pipeline(settings).ask(question)
            if revision_enabled:
                with st.expander('Первоначальный ответ'):
                    st.markdown(reviewed.original.text)
                if reviewed.review.decision != 'answer':
                    st.warning('Проверка ещё не пройдена. Ответ требует дополнительной проверки.')
                    if reviewed.review.query:
                        st.info('Запрос для дополнительного поиска: ' + reviewed.review.query)
                    for issue in reviewed.review.issues:
                        st.write(issue.claim + ': ' + issue.comment)
                if reviewed.changes:
                    st.caption('Изменения')
                    for change in reviewed.changes:
                        st.write('• ' + change)
                st.subheader('Ответ после проверки')
            st.markdown(answer.text)
            sources = (reviewed.final.sources.items() if revision_enabled
                       else enumerate(answer.hits, 1))
            for i, hit in sources:
                label = 'использован' if i in answer.citation_ids else 'найден'
                show_hit(f'[{i}] {hit.chunk.document} · PDF-страница {hit.chunk.page} · {label}', hit)
            st.caption('Проверьте подтверждение утверждения. Нумерация страниц — от начала PDF.')
        except Exception as exc:
            logging.getLogger(__name__).warning('Ошибка ответа: %s', type(exc).__name__)
            st.error(str(exc))
