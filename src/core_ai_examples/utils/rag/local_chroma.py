"""Build or reload the local Chroma multi-vector store used by the RAG layouts."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from langchain_chroma.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLanguageModel
from langchain_core.stores import BaseStore
from pydantic import InstanceOf, validate_call

from core_ai_examples.utils.common import (
    get_default_artifacts_directory,
    get_project_root_path,
    resolve_configured_path,
)
from core_ai_examples.utils.rag.langchain_unstructured_indexer import (
    LangChainMultiVectorDocumentIndexer,
)
from core_ai_examples.utils.rag.parent_documents import FileDocumentStore

LOCAL_CHROMA_COLLECTION_NAME = "local_pokemon_collection"
LOCAL_DOC_ID_KEY = "doc_id"
LOCAL_MIN_IMAGE_SIZE = (128, 128)


def get_default_local_chroma_directory() -> Path:
    """Return the default persistent Chroma directory for local storage."""
    return get_default_artifacts_directory() / ".chromadb"


def get_default_local_docstore_directory() -> Path:
    """Return the default companion docstore directory for local storage."""
    return get_default_artifacts_directory() / ".docstore"


def get_default_local_rag_docs_directory() -> Path:
    """Return the default local PDF corpus directory for RAG bootstrapping."""
    return get_default_artifacts_directory() / "rag_docs"


LOCAL_CHROMA_DIRECTORY = get_default_local_chroma_directory()
LOCAL_DOCSTORE_DIRECTORY = get_default_local_docstore_directory()
LOCAL_RAG_DOCS_DIRECTORY = get_default_local_rag_docs_directory()


def _resolve_local_storage_path(
    path_value: str | Path | None,
    default_factory: Callable[[], Path],
) -> Path:
    """Resolve local persistence paths against the project root instead of the cwd."""
    return resolve_configured_path(
        path_value if path_value is not None else default_factory(),
        get_project_root_path(),
    )


def create_local_docstore(
    docstore_directory: str | Path | None = None,
) -> BaseStore[str, Document]:
    """Create or open the persistent local docstore used by the local retriever."""
    directory = _resolve_local_storage_path(
        docstore_directory,
        get_default_local_docstore_directory,
    )
    directory.mkdir(parents=True, exist_ok=True)
    return FileDocumentStore(directory)


def create_local_vectorstore(
    embeddings: Embeddings,
    collection_name: str = LOCAL_CHROMA_COLLECTION_NAME,
    persist_directory: str | Path | None = None,
) -> Chroma:
    """Create or open the persistent local Chroma collection."""
    directory = _resolve_local_storage_path(
        persist_directory,
        get_default_local_chroma_directory,
    )
    directory.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(directory),
    )


def get_local_vectorstore(
    embeddings: Embeddings,
    collection_name: str = LOCAL_CHROMA_COLLECTION_NAME,
    persist_directory: str | Path | None = None,
) -> Chroma:
    """Open the persistent local Chroma collection without bootstrapping documents."""
    return create_local_vectorstore(
        embeddings=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )


def get_local_retriever_storage(
    embeddings: Embeddings,
    collection_name: str = LOCAL_CHROMA_COLLECTION_NAME,
    persist_directory: str | Path | None = None,
    docstore_directory: str | Path | None = None,
) -> tuple[Chroma, BaseStore[str, Document]]:
    """Open the persistent Chroma collection and companion docstore used by the local retriever."""
    vectorstore = get_local_vectorstore(
        embeddings=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )
    docstore = create_local_docstore(docstore_directory)
    return vectorstore, docstore


def _docstore_has_data(docstore_directory: str | Path | None) -> bool:
    directory = _resolve_local_storage_path(
        docstore_directory,
        get_default_local_docstore_directory,
    )
    return directory.exists() and any(directory.iterdir())


def _get_pdf_paths(rag_docs_directory: str | Path | None) -> list[Path]:
    directory = _resolve_local_storage_path(
        rag_docs_directory,
        get_default_local_rag_docs_directory,
    )
    pdf_paths = sorted(directory.glob("*.pdf"))

    if not pdf_paths:
        raise ValueError(
            f"No PDF documents found in {directory} to bootstrap the local Chroma collection."
        )

    return pdf_paths


@validate_call
async def abootstrap_local_vectorstore(
    llm: InstanceOf[BaseLanguageModel[Any]],
    llm_multimodal: InstanceOf[BaseLanguageModel[Any]],
    embeddings: InstanceOf[Embeddings],
    collection_name: str = LOCAL_CHROMA_COLLECTION_NAME,
    persist_directory: str | Path | None = None,
    docstore_directory: str | Path | None = None,
    rag_docs_directory: str | Path | None = None,
    min_image_size: tuple[int, int] = LOCAL_MIN_IMAGE_SIZE,
    extraction_strategy: Literal["hi_res", "embedded"] = "hi_res",
) -> Chroma:
    """Bootstrap the local persistent Chroma collection and docstore from the local PDF corpus.

    Images smaller than `min_image_size` are ignored during extraction to avoid indexing icons
    and decorative assets that add noise to the retriever.
    """
    vectorstore = await asyncio.to_thread(
        create_local_vectorstore,
        embeddings=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )
    docstore = await asyncio.to_thread(create_local_docstore, docstore_directory)

    for pdf_path in await asyncio.to_thread(_get_pdf_paths, rag_docs_directory):
        indexer = LangChainMultiVectorDocumentIndexer(
            llm=llm,
            llm_multimodal=llm_multimodal,
            vectorstore=vectorstore,
            store=docstore,
            id_key=LOCAL_DOC_ID_KEY,
        )
        await asyncio.to_thread(indexer.load_pdf, str(pdf_path))
        if extraction_strategy == "embedded":
            await asyncio.to_thread(
                indexer.extract_pdf_text_and_embedded_images, min_image_size
            )
            await indexer.aprepare_passages_and_image_captions()
        else:
            await asyncio.to_thread(indexer.split_pdf, min_image_size=min_image_size)
            await indexer.asummarize_elements()
        await indexer.aembed_store_documents()

    return vectorstore


@validate_call
async def aget_or_create_local_vectorstore(
    llm: InstanceOf[BaseLanguageModel[Any]],
    llm_multimodal: InstanceOf[BaseLanguageModel[Any]],
    embeddings: InstanceOf[Embeddings],
    collection_name: str = LOCAL_CHROMA_COLLECTION_NAME,
    persist_directory: str | Path | None = None,
    docstore_directory: str | Path | None = None,
    rag_docs_directory: str | Path | None = None,
    min_image_size: tuple[int, int] = LOCAL_MIN_IMAGE_SIZE,
    extraction_strategy: Literal["hi_res", "embedded"] = "hi_res",
) -> Chroma:
    """Return the local persistent Chroma collection, bootstrapping it when no persistence exists yet."""
    vectorstore = await asyncio.to_thread(
        create_local_vectorstore,
        embeddings=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )

    has_collection_data = await asyncio.to_thread(vectorstore._collection.count) > 0
    has_docstore_data = await asyncio.to_thread(_docstore_has_data, docstore_directory)

    if has_collection_data and has_docstore_data:
        return vectorstore

    if not has_collection_data and not has_docstore_data:
        return await abootstrap_local_vectorstore(
            llm=llm,
            llm_multimodal=llm_multimodal,
            embeddings=embeddings,
            collection_name=collection_name,
            persist_directory=persist_directory,
            docstore_directory=docstore_directory,
            rag_docs_directory=rag_docs_directory,
            min_image_size=min_image_size,
            extraction_strategy=extraction_strategy,
        )

    raise RuntimeError(
        "Local Chroma persistence is inconsistent. Keep the Chroma persistence and docstore directories in sync "
        "or remove both to bootstrap the local collection again."
    )
