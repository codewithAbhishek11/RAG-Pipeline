from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import List

import chromadb
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


class DataIngestionPipeline:
    """Load, split, and embed documents while reusing one locally stored model."""

    def __init__(
        self,
        data_dir: str = "data",
        glob_pattern: str = "**/*.pdf",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        local_model_dir: str = "models/all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        ssl_mode: str = "insecure",
    ) -> None:
        self.data_dir = data_dir
        self.glob_pattern = glob_pattern
        self.model_name = model_name
        self.local_model_dir = Path(local_model_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.ssl_mode = ssl_mode
        self._model: SentenceTransformer | None = None

    def _configure_hf_ssl(self) -> None:
        mode = (self.ssl_mode or "system").lower()
        if mode not in {"certifi", "system", "insecure"}:
            raise ValueError("ssl_mode must be one of: 'certifi', 'system', 'insecure'")

        if mode == "certifi":
            import certifi

            ca_bundle = certifi.where()
            os.environ["REQUESTS_CA_BUNDLE"] = ca_bundle
            os.environ["SSL_CERT_FILE"] = ca_bundle
            os.environ.pop("HF_HUB_DISABLE_SSL_VERIFY", None)
        elif mode == "system":
            os.environ.pop("REQUESTS_CA_BUNDLE", None)
            os.environ.pop("SSL_CERT_FILE", None)
            os.environ.pop("HF_HUB_DISABLE_SSL_VERIFY", None)
        else:
            os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
            try:
                import httpx
                from huggingface_hub import set_client_factory

                set_client_factory(
                    lambda: httpx.Client(
                        verify=False,
                        follow_redirects=True,
                        timeout=60.0,
                    )
                )
            except Exception as setup_error:
                print(f"Warning: could not force insecure HF client: {setup_error}")

    def _is_local_model_present(self) -> bool:
        required_files = ["config_sentence_transformers.json", "modules.json"]
        if not self.local_model_dir.exists():
            return False
        return all((self.local_model_dir / f).exists() for f in required_files)

    def _download_and_store_model(self) -> None:
        self.local_model_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading model '{self.model_name}' and storing locally...")
        remote_model = SentenceTransformer(self.model_name, local_files_only=False)
        remote_model.save(str(self.local_model_dir))
        print(f"Model stored at: {self.local_model_dir.resolve()}")

    def _get_model(self) -> SentenceTransformer:
        if self._model is not None:
            return self._model

        self._configure_hf_ssl()

        if not self._is_local_model_present():
            self._download_and_store_model()

        print(f"Loading local model from: {self.local_model_dir.resolve()}")
        self._model = SentenceTransformer(str(self.local_model_dir), local_files_only=True)
        return self._model

    def load_documents(self) -> List[Document]:
        """Load documents each time this method is called."""
        loader = DirectoryLoader(
            self.data_dir,
            glob=self.glob_pattern,
            loader_cls=PyMuPDFLoader,
        )
        return loader.load()

    def split_documents(self, documents: List[Document]) -> List[Document]:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
        )
        return text_splitter.split_documents(documents)

    def embed_documents(self, documents: List[Document]):
        model = self._get_model()
        return model.encode([doc.page_content for doc in documents], show_progress_bar=True)

    def store_in_chromadb(
        self,
        documents: List[Document],
        embeddings,
        collection_name: str = "documents",
        chroma_db_dir: str = "chroma_db",
    ) -> chromadb.Collection:
        """Persist documents and their embeddings into a ChromaDB collection."""
        client = chromadb.PersistentClient(path=chroma_db_dir)
        collection = client.get_or_create_collection(name=collection_name)

        ids = [str(uuid.uuid4()) for _ in documents]
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
        )

        print(f"Stored {len(documents)} chunks in ChromaDB collection '{collection_name}' at '{chroma_db_dir}'.")
        return collection

    def run(
        self,
        collection_name: str = "documents",
        chroma_db_dir: str = "chroma_db",
    ):
        """Convenience method for one full ingestion pass."""
        print("Loading documents...")
        documents = self.load_documents()
        print(f"Loaded {len(documents)} documents.")

        print("Splitting documents...")
        split_docs = self.split_documents(documents)
        print(f"Split into {len(split_docs)} chunks.")

        print("Embedding chunks...")
        embeddings = self.embed_documents(split_docs)
        print("Embeddings generated successfully.")

        collection = self.store_in_chromadb(split_docs, embeddings, collection_name, chroma_db_dir)
        return split_docs, embeddings, collection


if __name__ == "__main__":
    pipeline = DataIngestionPipeline()
    pipeline.run()