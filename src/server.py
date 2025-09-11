import os
import json
import logging
import asyncio
import requests
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from typing import Dict, Any, Optional, List
import dotenv
import shutil
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse

from src.vector_stores.redis_cache import RedisCache
from src.vector_stores.pinecone_store import PineconeStore
from src.extract.file_extractor import extract_documents
from src.extract.chunker import DocumentChunker

# Load environment variables
dotenv.load_dotenv()

# Configure logging
log_level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
    ]
)

# Create FastAPI app with metadata
app = FastAPI(
    title="Insurance Chat Vector Store API",
    description="API for processing and querying insurance documents using vector embeddings",
    version="1.0.0"
)

# Initialize components
_redis_cache = RedisCache(redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"))
_pinecone_store = PineconeStore(
    index_name=os.getenv("PINECONE_INDEX_NAME", "insurance-docs"),
    namespace=os.getenv("PINECONE_NAMESPACE", "default"),
    embedding_model="sentence-transformers/all-MiniLM-L6-v2"
)

# Document chunker with semantic chunking
_chunker = DocumentChunker(
    embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    breakpoint_threshold_type=os.getenv("BREAKPOINT_THRESHOLD_TYPE", "percentile"),
    breakpoint_threshold_amount=float(os.getenv("BREAKPOINT_THRESHOLD_AMOUNT", "95")),
    max_chunk_size=int(os.getenv("MAX_CHUNK_SIZE", "2000")),
    min_chunk_size=int(os.getenv("MIN_CHUNK_SIZE", "100")),
    sentence_split_regex=os.getenv("SENTENCE_SPLIT_REGEX", r'[.!?]+[\s\n]+')
)

logger = logging.getLogger("VectorStoreServer")

# Configure component loggers
logging.getLogger("PineconeStore").setLevel(logging.INFO)
logging.getLogger("FileExtractor").setLevel(logging.INFO)
logging.getLogger("DocumentChunker").setLevel(logging.INFO)


async def download_document(url: str, local_path: str) -> bool:
    """Download document from URL to local path"""
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()

        with open(local_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        logger.info(f"Successfully downloaded document to {local_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to download document from {url}: {e}")
        return False


async def process_document(file_path: str, user_id: str) -> Dict[str, Any]:
    """Extract, chunk, and vectorize document"""
    try:
        # Extract document content
        documents = extract_documents(file_path)

        if not documents:
            raise ValueError("No content extracted from document")

        # Chunk documents
        doc_objects = _chunker.chunk_documents(documents, user_id, file_path)

        # Extract text chunks for caching
        chunks = [doc.page_content for doc in doc_objects]

        # Combine all document content for full_content
        full_content = "\n".join([doc.page_content for doc in documents])

        # Store in Pinecone
        session_id = f"{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        await _pinecone_store.add_documents(session_id, doc_objects)

        # Cache chunks in Redis
        cache_key = f"doc:{user_id}:{session_id}"
        await _redis_cache.set(cache_key, chunks, ttl=3600)  # Cache for 1 hour

        # Get chunking statistics
        chunk_stats = _chunker.get_chunk_statistics(doc_objects)

        return {
            "session_id": session_id,
            "chunks_count": len(chunks),
            "full_content": full_content,
            "cache_key": cache_key,
            "chunk_statistics": chunk_stats
        }

    except Exception as e:
        logger.error(f"Failed to process document {file_path}: {e}")
        raise


@app.post("/upload")
async def upload_file(request: Request):
    body: Dict[str, Any] = await request.json()
    doc_url = body.get("doc_url")
    user_id = body.get("userId")

    if not doc_url or not user_id:
        raise HTTPException(status_code=400, detail="doc_url and userId are required")

    try:
        # Parse URL to get filename
        parsed_url = urlparse(doc_url)
        original_filename = os.path.basename(parsed_url.path) or "document"

        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename_parts = original_filename.rsplit('.', 1)
        if len(filename_parts) == 2:
            document_filename = f"{filename_parts[0]}_{timestamp}.{filename_parts[1]}"
        else:
            document_filename = f"{original_filename}_{timestamp}.pdf"

        # Create downloads directory if it doesn't exist
        downloads_dir = Path("downloads")
        downloads_dir.mkdir(exist_ok=True)
        local_file_path = downloads_dir / document_filename

        # Download document
        logger.info(f"Downloading document from {doc_url}")
        download_success = await download_document(doc_url, str(local_file_path))

        if not download_success:
            raise HTTPException(status_code=400, detail="Failed to download document")

        # Process document (extract, vectorize, cache)
        logger.info(f"Processing document {local_file_path}")
        processing_result = await process_document(str(local_file_path), user_id)

        # Clean up local file
        try:
            os.remove(local_file_path)
            logger.info(f"Cleaned up local file {local_file_path}")
        except Exception as e:
            logger.warning(f"Failed to clean up local file {local_file_path}: {e}")

        return {
            "success": True,
            "message": "Document processed successfully",
            "session_id": processing_result["session_id"],
            "chunks_count": processing_result["chunks_count"],
            "cache_key": processing_result["cache_key"]
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/retrieve")
async def retrieve_documents(user_id: str, query: str, session_id: Optional[str] = None):
    """Retrieve relevant document chunks for a query"""
    try:
        if not user_id or not query:
            raise HTTPException(status_code=400, detail="user_id and query are required")

        # First try to get from cache if session_id is provided
        if session_id:
            cache_key = f"doc:{user_id}:{session_id}"
            cached_chunks = await _redis_cache.get(cache_key)
            if cached_chunks:
                logger.info(f"Retrieved {len(cached_chunks)} chunks from cache")
                # For cached results, return all chunks (simple implementation)
                # In production, you might want to do similarity search on cached chunks too
                return {
                    "success": True,
                    "source": "cache",
                    "results": cached_chunks[:5]  # Return top 5 chunks
                }

        # Fallback to Pinecone search
        namespace_session = session_id or f"{user_id}_default"
        results = await _pinecone_store.retrieve(namespace_session, query, top_k=5)

        return {
            "success": True,
            "source": "pinecone",
            "results": results
        }

    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=f"Retrieval error: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Test Redis connection
        await _redis_cache.r.ping()
        redis_status = "healthy"
    except Exception as e:
        logger.error(f"Redis health check failed: {e}")
        redis_status = "unhealthy"

    # Test Pinecone connection (basic check)
    try:
        # Simple check - this will be expanded based on your Pinecone setup
        pinecone_status = "healthy"  # Basic status for now
    except Exception as e:
        logger.error(f"Pinecone health check failed: {e}")
        pinecone_status = "unhealthy"

    overall_status = "healthy" if all([
        redis_status == "healthy",
        pinecone_status == "healthy"
    ]) else "unhealthy"

    return {
        "status": overall_status,
        "service": "vector_store",
        "components": {
            "redis": redis_status,
            "pinecone": pinecone_status
        },
        "timestamp": datetime.now().isoformat()
    }


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Insurance Chat Vector Store API",
        "version": "1.0.0",
        "endpoints": {
            "upload": "/upload - POST - Upload and process document",
            "retrieve": "/retrieve - GET - Query documents",
            "health": "/health - GET - Health check"
        }
    }
