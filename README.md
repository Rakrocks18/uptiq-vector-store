# Vector Store

This module handles the vector store functionality. <br>

It has *two* components:
- A **Pinecone** database **persistence**
- A **Redis cache** for *immediate retrieval*

## Flow

The flow of the module is as follows:
1. A document is uploaded at the frontend.
2. The content is extracted from the document.
3. The content is immediately loaded into the Redis cache, and also persisted into the Pinecone database.
4. The questions are compared to the content in the Redis cache.
    - If the question is found in the cache, the answer is retrieved from the cache.
    - If the question is not found in the cache, the question is compared to the content in the Pinecone database.
    - The retrieved contents are copied into the Redis cache, at the same time as they are sent to the model for processing.
