#!/usr/bin/env python3
"""
Test script for validating semantic chunking functionality.

This script tests the semantic chunker to ensure it:
1. Properly initializes with different configurations
2. Creates semantically coherent chunks
3. Handles edge cases correctly
4. Provides meaningful statistics

Usage:
    python test_semantic_chunker.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.extract.chunker import DocumentChunker
from langchain_core.documents import Document
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SemanticChunkerTest")

# Sample test documents
SAMPLE_TEXTS = {
    "insurance_policy": """
    This insurance policy provides comprehensive coverage for your vehicle. The policy includes liability coverage, which protects you against claims made by other parties for bodily injury or property damage that you may cause while driving.

    Collision coverage is also included, which pays for damage to your vehicle resulting from a collision with another vehicle or object, regardless of who is at fault. This coverage is subject to a deductible, which is the amount you must pay out of pocket before the insurance coverage begins.

    Comprehensive coverage protects against damage to your vehicle from non-collision events such as theft, vandalism, fire, or natural disasters. Like collision coverage, comprehensive coverage is also subject to a deductible.

    The policy also includes personal injury protection, which covers medical expenses, lost wages, and other related costs for you and your passengers, regardless of who caused the accident. This coverage is particularly important in no-fault insurance states.

    Uninsured and underinsured motorist coverage protects you when you are involved in an accident with a driver who has no insurance or insufficient insurance to cover your damages. This coverage ensures that you are not left financially responsible for costs that should be covered by the other driver's insurance.

    The premium for this policy is calculated based on various factors including your driving record, the type of vehicle you drive, your age, your location, and the amount of coverage you select. Discounts may be available for safe driving, multiple vehicles, or bundling with other insurance products.

    To file a claim, you must notify the insurance company as soon as possible after an incident occurs. The claims process typically involves an investigation to determine the cause and extent of the damage, followed by settlement negotiations if applicable.
    """,

    "technical_manual": """
    System Architecture Overview: The distributed computing system consists of multiple interconnected components designed to provide high availability and scalability.

    The load balancer receives incoming requests and distributes them across multiple application servers using round-robin or weighted algorithms. Each application server runs identical instances of the application code to ensure consistent behavior.

    Database Layer: The system utilizes a master-slave database configuration where the master database handles all write operations while slave databases handle read operations. This configuration improves performance by distributing the database load and provides redundancy in case of hardware failures.

    Caching Strategy: Redis is employed as an in-memory cache to store frequently accessed data and reduce database queries. The cache implements a time-to-live (TTL) mechanism to ensure data freshness and prevent stale data issues.

    Monitoring and Logging: All system components generate detailed logs that are aggregated using a centralized logging system. Performance metrics are collected and visualized through monitoring dashboards to enable proactive issue identification and resolution.

    Security Considerations: The system implements multiple layers of security including network firewalls, application-level authentication, data encryption both in transit and at rest, and regular security audits to identify and address potential vulnerabilities.
    """,

    "short_text": "This is a short document with only one paragraph. It should be handled appropriately by the semantic chunker.",

    "empty_text": "",

    "mixed_content": """
    Introduction

    This document contains various types of content including:
    • Bullet points
    • Different paragraph structures
    • Technical terms and definitions

    Section 1: Technical Specifications
    The system operates at 99.9% uptime. Performance metrics include:
    - Response time: < 200ms
    - Throughput: 10,000 requests/second
    - Memory usage: < 2GB

    Section 2: Configuration Details
    To configure the system, modify the following parameters:
    1. Set the database connection string
    2. Configure the cache settings
    3. Update security certificates
    4. Restart the services

    Conclusion
    This concludes the technical documentation. For additional support, contact the development team.
    """
}

def test_chunker_initialization():
    """Test different chunker configurations"""
    logger.info("Testing chunker initialization...")

    # Test default configuration
    try:
        chunker_default = DocumentChunker()
        logger.info("✅ Default chunker initialized successfully")
    except Exception as e:
        logger.error(f"❌ Failed to initialize default chunker: {e}")
        return False

    # Test custom configuration
    try:
        chunker_custom = DocumentChunker(
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            breakpoint_threshold_type="standard_deviation",
            breakpoint_threshold_amount=2.0,
            max_chunk_size=1500,
            min_chunk_size=50
        )
        logger.info("✅ Custom chunker initialized successfully")
    except Exception as e:
        logger.error(f"❌ Failed to initialize custom chunker: {e}")
        return False

    return True

def test_semantic_chunking():
    """Test semantic chunking on different types of content"""
    logger.info("Testing semantic chunking...")

    chunker = DocumentChunker(max_chunk_size=1000, min_chunk_size=50)

    for text_type, content in SAMPLE_TEXTS.items():
        logger.info(f"\nTesting with {text_type}...")

        if not content.strip():
            logger.info("Skipping empty content")
            continue

        try:
            # Create a document
            doc = Document(page_content=content)

            # Chunk the document
            chunked_docs = chunker.chunk_documents([doc], "test_user", f"test_{text_type}")

            # Validate results
            if not chunked_docs:
                logger.warning(f"No chunks created for {text_type}")
                continue

            logger.info(f"Created {len(chunked_docs)} chunks")

            # Check chunk sizes
            for i, chunk in enumerate(chunked_docs):
                chunk_size = len(chunk.page_content)
                logger.info(f"  Chunk {i+1}: {chunk_size} characters")

                if chunk_size > chunker.max_chunk_size:
                    logger.warning(f"  Chunk {i+1} exceeds max size: {chunk_size} > {chunker.max_chunk_size}")

                if chunk_size < chunker.min_chunk_size:
                    logger.warning(f"  Chunk {i+1} below min size: {chunk_size} < {chunker.min_chunk_size}")

            # Get statistics
            stats = chunker.get_chunk_statistics(chunked_docs)
            logger.info(f"Statistics: {stats}")

            # Print first chunk for inspection
            if chunked_docs:
                first_chunk = chunked_docs[0].page_content
                preview = first_chunk[:200] + "..." if len(first_chunk) > 200 else first_chunk
                logger.info(f"First chunk preview: {preview}")

        except Exception as e:
            logger.error(f"❌ Failed to chunk {text_type}: {e}")
            return False

    return True

def test_chunk_text_method():
    """Test the chunk_text method"""
    logger.info("\nTesting chunk_text method...")

    chunker = DocumentChunker()

    try:
        chunks = chunker.chunk_text(
            SAMPLE_TEXTS["insurance_policy"],
            "test_user",
            "test_text_method"
        )

        logger.info(f"✅ chunk_text created {len(chunks)} chunks")

        if chunks:
            stats = chunker.get_chunk_statistics(chunks)
            logger.info(f"Text chunking statistics: {stats}")

    except Exception as e:
        logger.error(f"❌ chunk_text method failed: {e}")
        return False

    return True

def test_edge_cases():
    """Test edge cases and error handling"""
    logger.info("\nTesting edge cases...")

    chunker = DocumentChunker()

    # Test with empty documents
    try:
        empty_chunks = chunker.chunk_documents([], "test_user", "empty_list")
        if len(empty_chunks) == 0:
            logger.info("✅ Empty document list handled correctly")
        else:
            logger.warning(f"Unexpected chunks from empty list: {len(empty_chunks)}")
    except Exception as e:
        logger.error(f"❌ Failed to handle empty document list: {e}")
        return False

    # Test with very short content
    try:
        short_doc = Document(page_content="Hi.")
        short_chunks = chunker.chunk_documents([short_doc], "test_user", "short")
        logger.info(f"✅ Short content produced {len(short_chunks)} chunks")
    except Exception as e:
        logger.error(f"❌ Failed to handle short content: {e}")
        return False

    # Test with very long content
    try:
        long_content = SAMPLE_TEXTS["insurance_policy"] * 10  # Make it very long
        long_doc = Document(page_content=long_content)
        long_chunks = chunker.chunk_documents([long_doc], "test_user", "long")
        logger.info(f"✅ Long content produced {len(long_chunks)} chunks")

        if long_chunks:
            stats = chunker.get_chunk_statistics(long_chunks)
            logger.info(f"Long content statistics: avg_size={stats['avg_chunk_size']:.0f}, total_chunks={stats['total_chunks']}")

    except Exception as e:
        logger.error(f"❌ Failed to handle long content: {e}")
        return False

    return True

def test_metadata_preservation():
    """Test that metadata is properly preserved and enhanced"""
    logger.info("\nTesting metadata preservation...")

    chunker = DocumentChunker()

    try:
        doc = Document(
            page_content=SAMPLE_TEXTS["technical_manual"],
            metadata={"original_source": "test_manual.pdf", "author": "test_author"}
        )

        chunks = chunker.chunk_documents([doc], "test_user_123", "metadata_test")

        if not chunks:
            logger.error("No chunks created for metadata test")
            return False

        # Check that chunks have proper metadata
        first_chunk = chunks[0]
        metadata = first_chunk.metadata

        required_fields = ["chunk_id", "user_id", "source", "total_chunks", "chunk_size",
                          "chunking_method", "coherence_score", "embedding_model"]

        for field in required_fields:
            if field not in metadata:
                logger.error(f"❌ Missing required metadata field: {field}")
                return False

        # Verify specific values
        if metadata["user_id"] != "test_user_123":
            logger.error(f"❌ Incorrect user_id: {metadata['user_id']}")
            return False

        if metadata["chunking_method"] != "semantic":
            logger.error(f"❌ Incorrect chunking_method: {metadata['chunking_method']}")
            return False

        logger.info(f"✅ Metadata properly preserved and enhanced")
        logger.info(f"Sample metadata: {dict(list(metadata.items())[:5])}...")

    except Exception as e:
        logger.error(f"❌ Metadata test failed: {e}")
        return False

    return True

def main():
    """Run all tests"""
    print("="*60)
    print("Semantic Chunker Test Suite")
    print("="*60)

    tests = [
        ("Chunker Initialization", test_chunker_initialization),
        ("Semantic Chunking", test_semantic_chunking),
        ("Chunk Text Method", test_chunk_text_method),
        ("Edge Cases", test_edge_cases),
        ("Metadata Preservation", test_metadata_preservation)
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\n--- Running: {test_name} ---")
        try:
            if test_func():
                logger.info(f"✅ {test_name}: PASSED")
                passed += 1
            else:
                logger.error(f"❌ {test_name}: FAILED")
        except Exception as e:
            logger.error(f"❌ {test_name}: FAILED with exception: {e}")

    print("\n" + "="*60)
    print(f"Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! Semantic chunker is working correctly.")
        return 0
    else:
        print("❌ Some tests failed. Please review the errors above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
