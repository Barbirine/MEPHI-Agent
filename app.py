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
