import os
import logging
from typing import List
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredEmailLoader,
    UnstructuredFileLoader,
)
from langchain_core.documents import Document

logger = logging.getLogger("FileExtractor")
logger.setLevel(logging.INFO)


def get_loader_for_file(
    file_path: str,
) -> (
    PyMuPDFLoader
    | UnstructuredWordDocumentLoader
    | UnstructuredEmailLoader
    | UnstructuredFileLoader
):
    """
    Returns the appropriate LangChain document loader based on the file extension.

    This function prioritizes specific, robust loaders over the general-purpose
    UnstructuredFileLoader to avoid dependency issues with common file types.

    Args:
        file_path (str): The path to the document file.

    Returns:
        A LangChain document loader object.
    """
    if not os.path.isfile(file_path):
        logger.error(f"Not a file: {file_path}")
        raise FileNotFoundError(file_path)

    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return PyMuPDFLoader(file_path)
    if ext == ".docx":
        return UnstructuredWordDocumentLoader(file_path)
    if ext == ".eml":
        return UnstructuredEmailLoader(file_path)
    return UnstructuredFileLoader(file_path)


def extract_documents(file_path: str) -> List[Document]:
    loader = get_loader_for_file(file_path)
    try:
        docs = loader.load()
        logger.info(f"Extracted {len(docs)} LangChain Document(s)")
        return docs
    except Exception as e:
        logger.exception("Document extraction failed")
        raise RuntimeError(f"Extraction problem: {e}") from e
