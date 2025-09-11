from abc import ABC, abstractmethod
from typing import List
from langchain_core.documents import Document


class CacheBase(ABC):
    @abstractmethod
    async def get(self, key: str) -> List[str] | None: ...

    @abstractmethod
    async def set(self, key: str, docs: List[str], ttl: int = 900) -> None: ...


class VectorStoreBase(ABC):
    @abstractmethod
    async def add_documents(self, session_id: str, docs: List[Document]) -> None: ...

    @abstractmethod
    async def retrieve(
        self, session_id: str, query: str, top_k: int = 5
    ) -> List[str] | None: ...
