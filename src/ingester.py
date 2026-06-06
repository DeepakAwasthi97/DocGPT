"""Document ingestion, chunking, and hybrid retrieval for private on-prem RAG."""

import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

try:
    import chromadb
except ImportError:  # pragma: no cover
    chromadb = None

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None

try:
    from docling.document_converter import DocumentConverter
except ImportError:  # pragma: no cover
    DocumentConverter = None

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@dataclass
class DocumentChunk:
    id: str
    source: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class LLMClient:
    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
    ):
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.embedding_model = embedding_model
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self, path: str) -> str:
        return f"{self.api_url.rstrip('/')}/{path.lstrip('/')}"

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        url = self._endpoint("v1/chat/completions")

        print("CHAT URL:", url)
        print("CHAT MODEL:", self.model)

        response = requests.post(
            url,
            headers=self.headers,
            json=payload,
            timeout=120,
        )

        print("CHAT STATUS:", response.status_code)

        data = response.json()

        print(
            "CHAT RESPONSE:",
            json.dumps(data, indent=2)
        )

        response.raise_for_status()

        if "error" in data:
            raise ValueError(
                f"LLM returned error: {data['error']}"
            )

        if "choices" not in data:
            raise ValueError(
                f"Unexpected response format: {data}"
            )
        print(
            "FIRST CHOICE:",
            json.dumps(
                data["choices"][0],
                indent=2
            )
        )
        choice = data["choices"][0]
        message = choice["message"]

        if message.get("content") is None:
            reasoning = message.get("reasoning", "")

            raise RuntimeError(
                f"Provider returned reasoning only. "
                f"Finish reason={choice.get('finish_reason')} "
                f"Reasoning chars={len(reasoning)}"
            )
        return (
            data["choices"][0]
            ["message"]
            ["content"]
            .strip()
        )

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings in batches to avoid model token limits.
        """

        if not texts:
            return []

        url = self._endpoint("v1/embeddings")

        print("=" * 80)
        print("URL:", url)
        print("MODEL:", self.embedding_model)
        print("API KEY PRESENT:", bool(self.api_key))
        print(
            "API KEY PREFIX:",
            self.api_key[:15] if self.api_key else None
        )
        print("=" * 80)

        all_embeddings: List[List[float]] = []

        # Start conservatively.
        # Increase later if desired.
        batch_size = 20

        total_batches = (len(texts) + batch_size - 1) // batch_size

        for batch_num, start_idx in enumerate(
            range(0, len(texts), batch_size),
            start=1,
        ):
            batch = texts[start_idx:start_idx + batch_size]

            print(
                f"Embedding batch "
                f"{batch_num}/{total_batches} "
                f"({len(batch)} chunks)"
            )

            payload = {
                "model": self.embedding_model,
                "input": batch,
            }

            response = requests.post(
                url,
                headers=self.headers,
                json=payload,
                timeout=120,
            )

            print("STATUS:", response.status_code)

            try:
                data = response.json()
            except Exception:
                print("RAW RESPONSE:", response.text)
                raise

            # print("FULL RESPONSE:", data)

            response.raise_for_status()

            if "error" in data:
                raise ValueError(
                    f"Embedding API returned error: {data['error']}"
                )

            if "data" not in data:
                raise ValueError(
                    f"Unexpected embedding response format: {data}"
                )

            batch_embeddings = [
                item["embedding"]
                for item in data["data"]
            ]

            if not batch_embeddings:
                raise ValueError(
                    f"No embeddings returned for batch {batch_num}"
                )

            if len(batch_embeddings) != len(batch):
                raise ValueError(
                    f"Embedding count mismatch. "
                    f"Expected {len(batch)}, "
                    f"received {len(batch_embeddings)}"
                )

            all_embeddings.extend(batch_embeddings)

            print(
                f"Received {len(batch_embeddings)} embeddings"
            )

        print("=" * 80)
        print(f"TOTAL EMBEDDINGS: {len(all_embeddings)}")
        print("=" * 80)

        if len(all_embeddings) != len(texts):
            raise ValueError(
                f"Final embedding count mismatch. "
                f"Expected {len(texts)}, "
                f"received {len(all_embeddings)}"
            )

        return all_embeddings


class DocumentProcessor:
    def __init__(
        self,
        docs_path: str = "documents",
        db_path: str = "db",
        llm_client: Optional[LLMClient] = None,
        max_chunk_chars: int = 2500,
    ):
        load_dotenv()
        self.docs_path = Path(docs_path)
        self.db_path = Path(db_path)
        self.llm_client = llm_client
        self.max_chunk_chars = max_chunk_chars
        self.collection_name = "private-doc-chunks"
        self.chunks: List[DocumentChunk] = []
        self.bm25 = None
        self.client = None
        self.collection = None

        if self.llm_client is None:
            api_url = os.getenv("API_URL", "")
            api_key = os.getenv("API_KEY", "")
            self.llm_client = LLMClient(api_url=api_url, api_key=api_key)

    def discover_documents(self) -> List[Path]:
        if not self.docs_path.exists():
            log.warning("Document directory does not exist: %s", self.docs_path)
            return []
        return sorted(
            [
                path
                for path in self.docs_path.rglob("*")
                if path.is_file() and path.suffix.lower() in {
                    ".pdf",
                    ".docx",
                    ".doc",
                    ".pptx",
                    ".ppt",
                    ".xlsx",
                    ".xls",
                    ".txt",
                }
            ]
        )

    def convert_document(
        self,
        document_path: Path
    ) -> str:

        if DocumentConverter is not None:

            try:

                converter = DocumentConverter()

                result = converter.convert(
                    str(document_path)
                )

                doc = result.document

                if hasattr(doc, "export_to_markdown"):
                    return doc.export_to_markdown()

                if hasattr(doc, "export_to_text"):
                    return doc.export_to_text()

                return str(doc)

            except Exception as exc:

                log.warning(
                    "Docling conversion failed for %s: %s",
                    document_path,
                    exc,
                )

        return self._fallback_text_document(
            document_path
        )

    def _flatten_document(self, document: Any) -> str:
        if isinstance(document, str):
            return document
        if isinstance(document, dict):
            parts = []
            for key, value in document.items():
                if isinstance(value, (dict, list)):
                    parts.append(self._flatten_document(value))
                else:
                    parts.append(str(value))
            return "\n\n".join([part for part in parts if part])
        if isinstance(document, list):
            return "\n\n".join([self._flatten_document(item) for item in document])
        return str(document)

    def _fallback_text_document(self, document_path: Path) -> str:
        if document_path.suffix.lower() == ".txt":
            return document_path.read_text(encoding="utf-8", errors="ignore")
        return f"[Unable to parse document {document_path.name} without Docling installed.]"

    def chunk_document(
        self,
        source_path: Path,
        document_text: str,
    ) -> List[DocumentChunk]:
        """
        Chunk document into overlapping character windows.

        Works even when the source document contains:
        - No paragraph breaks
        - OCR text
        - Large tables
        - Single giant text blobs

        Uses:
        - self.max_chunk_chars as chunk size
        - 15% overlap (minimum 100 chars)
        """

        text = document_text.strip()

        if not text:
            return []

        chunk_size = self.max_chunk_chars
        overlap = max(100, int(chunk_size * 0.15))

        chunks: List[DocumentChunk] = []

        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    DocumentChunk(
                        id=str(uuid.uuid4()),
                        source=str(source_path.name),
                        text=chunk_text,
                        metadata={
                            "source": str(source_path.name),
                            "start_char": start,
                            "end_char": end,
                        },
                    )
                )

            if end >= len(text):
                break

            start += chunk_size - overlap

        # ----------------------------
        # Safety Guard
        # ----------------------------
        if chunks:
            largest_chunk = max(len(chunk.text) for chunk in chunks)

            print(f"Chunks created: {len(chunks)}")
            print(f"Largest chunk size: {largest_chunk}")
            print(f"Chunk size limit: {chunk_size}")

            if largest_chunk > chunk_size:
                raise ValueError(
                    f"Chunking failure detected. "
                    f"Largest chunk ({largest_chunk}) exceeds "
                    f"configured chunk size ({chunk_size})."
                )

        return chunks

    def build_bm25_index(self, chunks: List[DocumentChunk]):
        if BM25Okapi is None:
            raise ImportError("rank_bm25 is required for BM25 retrieval")
        texts = [chunk.text for chunk in chunks]
        tokenized = [self._tokenize_text(text) for text in texts]
        self.bm25 = BM25Okapi(tokenized)
        return self.bm25

    def _tokenize_text(self, text: str) -> List[str]:
        tokens = re.findall(r"\w+", text.lower())
        return [token for token in tokens if token]

    def ingest(self) -> List[DocumentChunk]:
        documents = self.discover_documents()
        if not documents:
            log.warning("No documents found for ingestion.")
            return []

        self.chunks = []
        for document_path in documents:
            log.info("Converting %s", document_path)
            document_text = self.convert_document(document_path)
            self.chunks.extend(self.chunk_document(document_path, document_text))

        if not self.chunks:
            log.warning("No chunks created from documents.")
            return []
        
        print("Number of chunks:", len(self.chunks))
        for i, c in enumerate(self.chunks[:5]):
            print(f"Chunk {i} size:", len(c.text))

        print(
            "Total chars:",
            sum(len(c.text) for c in self.chunks)
        )
        print(f"Total chunks: {len(self.chunks)}")

        if not self.chunks:
            raise ValueError("No chunks were generated.")

        largest_chunk = max(len(chunk.text) for chunk in self.chunks)

        print(f"Largest chunk: {largest_chunk}")
        embeddings = self.llm_client.embed_texts([chunk.text for chunk in self.chunks])
        
        self.persist_chunks(self.chunks, embeddings)
        self.build_bm25_index(self.chunks)
        log.info("Ingested %d chunks", len(self.chunks))
        return self.chunks

    def persist_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]]
    ):

        if chromadb is None:
            raise ImportError("chromadb is required")

        self.client = chromadb.PersistentClient(
            path=str(self.db_path)
        )

        try:
            self.client.delete_collection("documents")
            print("Deleted old collection")
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name="documents"
        )

        self.collection.add(
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            ids=[c.id for c in chunks],
            embeddings=embeddings,
        )

    def load_collection(self):
        if chromadb is None:
            raise ImportError("chromadb is required for collection loading")
        self.client = chromadb.PersistentClient(
            path=str(self.db_path)
        )
        self.collection = self.client.get_or_create_collection(
            name="documents"
        )

    def get_similar_chunks(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict]:

        if not self.collection:
            self.load_collection()

        query_embedding = self.llm_client.embed_texts([query])[0]

        # retrieve more than requested
        retrieval_k = max(top_k * 4, 20)

        search_result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=retrieval_k,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        documents = search_result.get("documents", [[]])[0]
        metadatas = search_result.get("metadatas", [[]])[0]
        distances = search_result.get("distances", [[]])[0]

        ids = search_result.get("ids", [[]])

        if ids and len(ids) > 0:
            ids = ids[0]
        else:
            ids = [str(uuid.uuid4()) for _ in documents]

        # ------------------------------------------------
        # Score fusion
        # ------------------------------------------------

        scored_chunks: Dict[str, Dict] = {}

        for _, (text, metadata, uid, distance) in enumerate(
            zip(documents, metadatas, ids, distances),
        ):

            metadata = metadata or {}

            # lower distance = better
            vector_score = 1.0 / (1.0 + float(distance))

            metadata["distance"] = float(distance)
            metadata["vector_score"] = vector_score

            scored_chunks[str(uid)] = {
                "chunk": DocumentChunk(
                    id=str(uid),
                    source=metadata.get("source", "unknown"),
                    text=text,
                    metadata=metadata,
                ),
                "score": vector_score,
            }

        # ------------------------------------------------
        # BM25
        # ------------------------------------------------

        if self.bm25 is None and self.chunks:
            self.build_bm25_index(self.chunks)

        if self.bm25 is not None:

            tokens = self._tokenize_text(query)

            scores = self.bm25.get_scores(tokens)

            for chunk, bm25_score in zip(self.chunks, scores):

                if chunk.id not in scored_chunks:

                    scored_chunks[chunk.id] = {
                        "chunk": chunk,
                        "score": 0.0,
                    }

                scored_chunks[chunk.id]["score"] += (
                    float(bm25_score) * 0.1
                )

        ranked = sorted(
            scored_chunks.values(),
            key=lambda x: x["score"],
            reverse=True,
        )

        return ranked[:top_k]