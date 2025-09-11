import logging
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import Pinecone, PineconeVectorStore
from langchain_core.documents import Document
from src.superclass.abstract import VectorStoreBase
from src.clients.pinecone_client import PineconeSingleton

logger = logging.getLogger("PineconeStore")


class PineconeStore(VectorStoreBase):
    def __init__(
        self,
        index_name: str,
        namespace: str,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.pc = PineconeSingleton()
        self.index_name = index_name
        self.namespace = namespace

        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

        # Initialize vector store with namespace default
        self.store: PineconeVectorStore = Pinecone.from_existing_index(
            index_name=self.index_name,
            embedding=self.embeddings,
            namespace=self.namespace,
        )
        logger.info(
            f"Initialized PineconeVectorStore with namespace '{self.namespace}'"
        )

    async def add_documents(self, session_id: str, docs: List[Document]) -> None:
        """
        Add documents into Pinecone under the configured namespace.
        Ensures each Document has a unique ID and metadata.
        """
        logger.info(
            f"Pinecone indexing session={session_id}, #{len(docs)} docs in namespace='{self.namespace}'"
        )

        # Ensure each document has a unique ID and metadata
        ids = []
        metadatas = []
        texts = []

        for i, doc in enumerate(docs):
            doc_id = getattr(doc, "id", None) or f"{session_id}-{i}"
            ids.append(doc_id)
            metadatas.append(doc.metadata or {})
            texts.append(doc.page_content)

        resp = await self.store.aadd_texts(
            texts=texts,
            metadatas=metadatas,
            ids=ids,
            namespace=self.namespace,
        )
        logger.info(f"Uploaded {len(resp)} vectors to Pinecone with IDs: {resp}")

    async def retrieve(self, session_id: str, query: str, top_k: int = 5) -> List[str]:
        """
        Query Pinecone similarity search within the configured namespace.
        """
        docs = await self.store.asimilarity_search(
            query=query,
            k=top_k,
            namespace=self.namespace,
        )
        logger.info(
            f"Retrieved {len(docs)} docs from Pinecone for query '{query}' in namespace '{self.namespace}'"
        )
        return [d.page_content for d in docs]
