import logging
from typing import List, Optional
from langchain_experimental.text_splitters import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import nltk
from nltk.tokenize import sent_tokenize
import re

logger = logging.getLogger("DocumentChunker")


class DocumentChunker:
    """Handles semantic document chunking for vector storage"""

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        breakpoint_threshold_type: str = "percentile",
        breakpoint_threshold_amount: Optional[float] = None,
        max_chunk_size: int = 2000,
        min_chunk_size: int = 100,
        sentence_split_regex: str = r'[.!?]+[\s\n]+'
    ):
        """
        Initialize the semantic document chunker

        Args:
            embedding_model: The embedding model to use for semantic similarity
            breakpoint_threshold_type: How to determine chunk boundaries ("percentile", "standard_deviation", "interquartile")
            breakpoint_threshold_amount: Threshold value for chunk boundaries
            max_chunk_size: Maximum size of each chunk in characters
            min_chunk_size: Minimum size of each chunk in characters
            sentence_split_regex: Regex pattern for sentence splitting
        """
        self.embedding_model = embedding_model
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.sentence_split_regex = sentence_split_regex

        # Download NLTK data if not already present
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            logger.info("Downloading NLTK punkt tokenizer...")
            nltk.download('punkt', quiet=True)

        # Initialize embeddings
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            logger.info(f"Initialized embeddings with model: {embedding_model}")
        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {e}")
            raise

        # Set default threshold based on type
        if breakpoint_threshold_amount is None:
            if breakpoint_threshold_type == "percentile":
                breakpoint_threshold_amount = 95
            elif breakpoint_threshold_type == "standard_deviation":
                breakpoint_threshold_amount = 3
            elif breakpoint_threshold_type == "interquartile":
                breakpoint_threshold_amount = 1.5
            else:
                breakpoint_threshold_amount = 95
                breakpoint_threshold_type = "percentile"

        # Initialize semantic chunker
        try:
            self.semantic_chunker = SemanticChunker(
                embeddings=self.embeddings,
                breakpoint_threshold_type=breakpoint_threshold_type,
                breakpoint_threshold_amount=breakpoint_threshold_amount,
                sentence_split_regex=sentence_split_regex
            )
            logger.info(f"Initialized SemanticChunker with threshold_type={breakpoint_threshold_type}, amount={breakpoint_threshold_amount}")
        except Exception as e:
            logger.error(f"Failed to initialize SemanticChunker: {e}")
            raise

    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text for better semantic chunking

        Args:
            text: Raw text to preprocess

        Returns:
            Preprocessed text
        """
        # Remove excessive whitespace while preserving paragraph breaks
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)

        # Ensure sentences end with proper punctuation for better splitting
        text = re.sub(r'([a-zA-Z0-9])\n([A-Z])', r'\1. \2', text)

        return text.strip()

    def _post_process_chunks(self, chunks: List[str]) -> List[str]:
        """
        Post-process chunks to ensure they meet size requirements

        Args:
            chunks: List of text chunks

        Returns:
            Processed chunks that meet size requirements
        """
        processed_chunks = []

        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue

            # If chunk is too small, try to combine with previous chunk
            if len(chunk) < self.min_chunk_size and processed_chunks:
                # Check if combining doesn't exceed max size
                if len(processed_chunks[-1]) + len(chunk) + 1 <= self.max_chunk_size:
                    processed_chunks[-1] = processed_chunks[-1] + " " + chunk
                    continue

            # If chunk is too large, split by sentences
            if len(chunk) > self.max_chunk_size:
                sentences = sent_tokenize(chunk)
                current_chunk = ""

                for sentence in sentences:
                    # If adding this sentence would exceed max size, save current chunk
                    if current_chunk and len(current_chunk) + len(sentence) + 1 > self.max_chunk_size:
                        if current_chunk.strip():
                            processed_chunks.append(current_chunk.strip())
                        current_chunk = sentence
                    else:
                        if current_chunk:
                            current_chunk += " " + sentence
                        else:
                            current_chunk = sentence

                # Add the remaining chunk
                if current_chunk.strip():
                    processed_chunks.append(current_chunk.strip())
            else:
                # Chunk is within size limits
                processed_chunks.append(chunk)

        return processed_chunks

    def chunk_documents(self, documents: List[Document], user_id: str, source: str = "") -> List[Document]:
        """
        Split documents into semantic chunks

        Args:
            documents: List of Document objects to chunk
            user_id: ID of the user uploading the document
            source: Source identifier for the document

        Returns:
            List of semantically chunked Document objects
        """
        if not documents:
            logger.warning("No documents provided for chunking")
            return []

        logger.info(f"Starting semantic chunking of {len(documents)} documents")

        # Combine all document content
        full_content = "\n\n".join([doc.page_content for doc in documents])

        # Preprocess the text
        full_content = self._preprocess_text(full_content)

        if not full_content.strip():
            logger.warning("No content to chunk after preprocessing")
            return []

        try:
            # Perform semantic chunking
            semantic_docs = self.semantic_chunker.create_documents([full_content])

            # Extract text chunks
            chunks = [doc.page_content for doc in semantic_docs]

            # Post-process chunks to meet size requirements
            chunks = self._post_process_chunks(chunks)

        except Exception as e:
            logger.error(f"Semantic chunking failed: {e}")
            # Fallback to simple sentence-based chunking
            chunks = self._fallback_chunking(full_content)

        # Create Document objects for each chunk
        chunked_docs = []
        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue

            # Calculate semantic coherence score (simplified)
            coherence_score = min(1.0, len(chunk) / self.max_chunk_size)

            chunk_doc = Document(
                page_content=chunk,
                metadata={
                    "chunk_id": i,
                    "user_id": user_id,
                    "source": source,
                    "total_chunks": len(chunks),
                    "chunk_size": len(chunk),
                    "chunking_method": "semantic",
                    "coherence_score": coherence_score,
                    "embedding_model": self.embedding_model
                }
            )
            chunked_docs.append(chunk_doc)

        logger.info(f"Successfully created {len(chunked_docs)} semantic chunks from {len(documents)} documents")
        return chunked_docs

    def chunk_text(self, text: str, user_id: str, source: str = "") -> List[Document]:
        """
        Split plain text into semantic chunks

        Args:
            text: Text content to chunk
            user_id: ID of the user
            source: Source identifier

        Returns:
            List of semantically chunked Document objects
        """
        if not text:
            logger.warning("No text provided for chunking")
            return []

        # Create a temporary document and use chunk_documents
        temp_doc = Document(page_content=text)
        return self.chunk_documents([temp_doc], user_id, source)

    def _fallback_chunking(self, text: str) -> List[str]:
        """
        Fallback chunking method using sentence-based splitting

        Args:
            text: Text to chunk

        Returns:
            List of text chunks
        """
        logger.info("Using fallback sentence-based chunking")

        sentences = sent_tokenize(text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            # If adding this sentence would exceed max size, save current chunk
            if current_chunk and len(current_chunk) + len(sentence) + 1 > self.max_chunk_size:
                if len(current_chunk) >= self.min_chunk_size:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence

        # Add the remaining chunk
        if current_chunk.strip() and len(current_chunk) >= self.min_chunk_size:
            chunks.append(current_chunk.strip())

        return chunks

    def get_chunk_statistics(self, chunks: List[Document]) -> dict:
        """
        Get statistics about the chunking results

        Args:
            chunks: List of chunked documents

        Returns:
            Dictionary with chunking statistics
        """
        if not chunks:
            return {}

        chunk_sizes = [len(chunk.page_content) for chunk in chunks]

        return {
            "total_chunks": len(chunks),
            "avg_chunk_size": sum(chunk_sizes) / len(chunk_sizes),
            "min_chunk_size": min(chunk_sizes),
            "max_chunk_size": max(chunk_sizes),
            "total_characters": sum(chunk_sizes),
            "chunking_method": chunks[0].metadata.get("chunking_method", "unknown"),
            "embedding_model": chunks[0].metadata.get("embedding_model", "unknown")
        }
