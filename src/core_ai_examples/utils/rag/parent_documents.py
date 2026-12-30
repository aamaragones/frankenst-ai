"""Resolve ranked summary hits to persistent parent documents."""

import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.stores import BaseStore, InvalidKeyException
from langchain_core.vectorstores import VectorStore


class FileDocumentStore(BaseStore[str, Document]):
    """Store one JSON document per local chunk ID."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, key: str) -> Path:
        path = self.directory / key
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", key) or path.is_symlink():
            raise InvalidKeyException(key)
        return path

    def _read(self, key: str) -> Document | None:
        try:
            data = json.loads(self._path(key).read_bytes())
        except FileNotFoundError:
            return None
        # Older stores wrapped the document fields in a LangChain constructor.
        if data.get("type") == "constructor":
            data = data["kwargs"]
        return Document.model_validate(data)

    def mget(self, keys: Sequence[str]) -> list[Document | None]:
        return [self._read(key) for key in keys]

    def mset(self, key_value_pairs: Sequence[tuple[str, Document]]) -> None:
        for key, document in key_value_pairs:
            self._path(key).write_text(document.model_dump_json(), encoding="utf-8")

    def mdelete(self, keys: Sequence[str]) -> None:
        for key in keys:
            self._path(key).unlink(missing_ok=True)

    def yield_keys(self, *, prefix: str | None = None) -> Iterator[str]:
        for path in self.directory.iterdir():
            if (
                path.name.startswith(prefix or "")
                and path.is_file()
                and not path.is_symlink()
            ):
                yield path.name


class MultiVectorRetriever(BaseRetriever):
    """Return each parent once, in order of its best matching summary."""

    vectorstore: VectorStore
    docstore: BaseStore[str, Document]
    id_key: str = "doc_id"
    search_kwargs: dict[str, Any] = {}

    def _keys(self, hits: list[Document]) -> list[str]:
        return list(
            dict.fromkeys(
                key
                for hit in hits
                if isinstance(key := hit.metadata.get(self.id_key), str)
            )
        )

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        hits = self.vectorstore.similarity_search(query, **self.search_kwargs)
        return [doc for doc in self.docstore.mget(self._keys(hits)) if doc is not None]

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        hits = await self.vectorstore.asimilarity_search(query, **self.search_kwargs)
        parents = await self.docstore.amget(self._keys(hits))
        return [doc for doc in parents if doc is not None]
