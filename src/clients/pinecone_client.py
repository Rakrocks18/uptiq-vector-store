import os
from pinecone import PineconeAsyncio as PineconeClient
from dotenv import load_dotenv
import asyncio

load_dotenv()


class PineconeSingleton:
    _instance = None

    def __new__(cls) -> PineconeClient:
        if cls._instance is None:
            cls._instance = PineconeClient(
                api_key=os.getenv("PINECONE_API_KEY")
            )
        return cls._instance
