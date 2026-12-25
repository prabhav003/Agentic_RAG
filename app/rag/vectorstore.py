
import time

from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

from app.core.config import get_settings


settings = get_settings()


# Cache initialized objects
_embeddings = None
_vectorstore = None


# Embedding dimensions for supported Hugging Face models
EMBEDDING_DIMENSIONS = {
    "all-minilm-l6-v2": 384,
}


def get_embedding_dimension(model_name: str | None = None) -> int:
    """
    Return the vector dimension of the configured embedding model.
    """

    name = (model_name or settings.embedding_model or "").strip()

    if not name:
        raise RuntimeError("Embedding model is not configured")

    normalized = name.lower()

    if normalized in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[normalized]

    if "all-minilm" in normalized:
        return 384

    raise ValueError(
        f"Unsupported embedding model: {name}. "
        "Add its dimension to EMBEDDING_DIMENSIONS."
    )


def get_embeddings():
    """
    Initialize and return the Hugging Face embedding model.
    """

    global _embeddings

    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
        )

    return _embeddings


def ensure_index():
    """
    Connect to Pinecone.

    Create the index if it does not exist.
    Validate dimensions if it already exists.
    Never automatically delete an existing index.
    """

    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")

    desired_dimension = get_embedding_dimension()

    pc = Pinecone(api_key=settings.pinecone_api_key)

    existing_indexes = pc.list_indexes().names()

    # Check whether the index already exists
    if settings.pinecone_index_name in existing_indexes:

        index_info = pc.describe_index(
            settings.pinecone_index_name
        )

        current_dimension = index_info.dimension

        # Validate embedding dimensions
        if current_dimension != desired_dimension:
            raise RuntimeError(
                f"Pinecone index dimension mismatch. "
                f"Existing index: {current_dimension}, "
                f"Required dimension: {desired_dimension}. "
                "Create a new compatible Pinecone index "
                "or configure a different index name."
            )

    else:

        # Create a new index
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1",
            ),
        )

        # Wait until the index becomes ready
        timeout = 120
        start_time = time.monotonic()

        while True:

            index_info = pc.describe_index(
                settings.pinecone_index_name
            )

            if index_info.status["ready"]:
                break

            if time.monotonic() - start_time > timeout:
                raise TimeoutError(
                    "Pinecone index creation timed out."
                )

            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)


def get_vectorstore():
    """
    Connect Hugging Face embeddings with Pinecone.
    """

    global _vectorstore

    if _vectorstore is None:

        index = ensure_index()

        embeddings = get_embeddings()

        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=embeddings,
            namespace=settings.pinecone_namespace,
        )

    return _vectorstore


def get_retriever():
    """
    Return a retriever for similarity-based document retrieval.
    """

    return get_vectorstore().as_retriever(
        search_kwargs={
            "k": settings.top_k
        }
    )


def add_documents(chunks):
    """
    Generate embeddings for document chunks
    and store them in Pinecone.
    """

    store = get_vectorstore()

    return store.add_documents(chunks)
