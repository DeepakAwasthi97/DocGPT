"""Application layer for the private on-prem RAG pipeline."""

import json
import os
import textwrap
from dataclasses import dataclass
from typing import List, Optional

import streamlit as st
from dotenv import load_dotenv

from ingester import DocumentProcessor, LLMClient, DocumentChunk


@dataclass
class SearchResult:
    classification: str
    answer: str
    verified: bool
    reason: str
    sources: List[str]


class SearchPipeline:
    def __init__(
        self,
        docs_path: str = "documents",
        db_path: str = "db",
        llm_model: Optional[str] = None,
        embedding_model: Optional[str] = None,
        top_k: int = 5,
        verify_retries: int = 2,
    ):
        load_dotenv()
        api_url = os.getenv("API_URL", "")
        api_key = os.getenv("API_KEY", "")
        self.llm_model = llm_model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.embedding_model = embedding_model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.top_k = top_k
        self.verify_retries = verify_retries
        self.llm = LLMClient(
            api_url=api_url,
            api_key=api_key,
            model=self.llm_model,
            embedding_model=self.embedding_model,
        )
        self.processor = DocumentProcessor(
            docs_path=docs_path,
            db_path=db_path,
            llm_client=self.llm,
        )

    def ingest_documents(self) -> List[DocumentChunk]:
        return self.processor.ingest()

    def _build_context(
        self,
        candidates: List[DocumentChunk]
    ) -> str:

        sections = []

        for idx, chunk in enumerate(
            candidates,
            start=1,
        ):

            source = chunk.source

            start_char = chunk.metadata.get(
                "start_char",
                "unknown",
            )

            end_char = chunk.metadata.get(
                "end_char",
                "unknown",
            )

            sections.append(
                f"""
    Document Chunk #{idx}
    Source: {source}
    Position: {start_char}-{end_char}

    {chunk.text}
                """.strip()
            )

        return "\n\n---\n\n".join(sections)

    def generate_answer(self, question: str, candidates: List[DocumentChunk]) -> str:
        context = self._build_context(candidates)
        prompt = textwrap.dedent(
            f"""
            You are a retrieval-augmented document assistant.

            STRICT RULES:

            1. Use ONLY the supplied context.
            2. Do NOT use outside knowledge.
            3. If the answer is not explicitly present, reply:

            I cannot answer this question based on the provided documents.

            4. If multiple sections discuss related topics,
            prefer the section whose heading or wording
            most closely matches the user's question.

            5. Do NOT generalize.

            6. When answering, cite the chunk number(s)
            that support the answer.

            QUESTION:
            {question}

            CONTEXT:
            {context}

            ANSWER:
            """
        )
        return self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1024,
        )

    def verify_answer(
        self,
        question: str,
        answer: str,
        candidates: List[DocumentChunk],
    ) -> SearchResult:

        context = self._build_context(candidates)

        prompt = textwrap.dedent(
            f"""
            You are a retrieval-augmented document assistant.
            Verify whether the answer is supported by the supplied context.
            
            Rules:

            1. Answer ONLY the user's question.
            2. Prefer content whose heading most closely matches the question.
            3. Do not add background information like chunk numbers or internal retrieval mechanics unless explicitly requested.
            4. If a section is titled similarly to the user's question, prioritize that section over related sections and answer as if you are citing the document directly.
            5. Use only the provided context.
            
            Question:
            {question}

            Answer:
            {answer}

            Context:
            {context}

            Return ONLY valid JSON.

            Example:

            {{
                "supported": true,
                "unsupported": false,
                "contradictory": false,
                "relevant": true,
                "note": "Answer is directly supported by the context."
            }}
            """
        )

        response = self.llm.chat(
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0.0,
            max_tokens=1024,
        )

        print("\n" + "=" * 80)
        print("VERIFY RESPONSE")
        print("=" * 80)
        print(response)
        print("=" * 80)

        try:

            cleaned = response.strip()

            # remove markdown fences
            cleaned = (
                cleaned
                .replace("```json", "")
                .replace("```", "")
                .strip()
            )

            # extract first JSON object
            start = cleaned.find("{")
            end = cleaned.rfind("}")

            if start == -1 or end == -1:
                raise ValueError(
                    "No JSON object found in verifier response."
                )

            cleaned = cleaned[start:end + 1]

            result = json.loads(cleaned)

            supported = bool(
                result.get("supported", False)
            )

            unsupported = bool(
                result.get("unsupported", False)
            )

            contradictory = bool(
                result.get("contradictory", False)
            )

            relevant = bool(
                result.get("relevant", False)
            )

            note = result.get(
                "note",
                "",
            )

            verified = (
                supported
                and relevant
                and not unsupported
                and not contradictory
            )

            return SearchResult(
                classification=(
                    "verified"
                    if verified
                    else "failed"
                ),
                answer=answer,
                verified=verified,
                reason=note,
                sources=list(
                    {
                        chunk.source
                        for chunk in candidates
                    }
                ),
            )

        except Exception as exc:

            print(
                "Verification parsing error:",
                str(exc)
            )

            return SearchResult(
                classification="failed",
                answer=answer,
                verified=False,
                reason=(
                    "Verification parsing failed: "
                    f"{str(exc)}"
                ),
                sources=list(
                    {
                        chunk.source
                        for chunk in candidates
                    }
                ),
            )

    def query(self, question: str) -> SearchResult:

        results = self.processor.get_similar_chunks(
            question,
            top_k=self.top_k,
        )

        if not results:
            return SearchResult(
                classification="no_match",
                answer="I cannot answer this question based on the provided documents.",
                verified=False,
                reason="No relevant chunks found.",
                sources=[],
            )

        candidates = [
            r["chunk"]
            for r in results
        ]

        best_score = results[0]["score"]
        print("BEST SCORE:", best_score)
        if best_score < 0.25:
            return SearchResult(
                classification="no_match",
                answer="I cannot answer this question based on the provided documents.",
                verified=False,
                reason=f"Low retrieval confidence ({best_score:.3f})",
                sources=[],
            )

        answer = self.generate_answer(
            question,
            candidates,
        )

        return self.verify_answer(
            question,
            answer,
            candidates,
        )


def run_streamlit_app():
    st.set_page_config(page_title="DocGPT", layout="wide")
    st.title("DocGPT")
    pipeline = SearchPipeline()

    if st.button("Ingest documents from /documents"):
        with st.spinner("Ingesting documents and building vector store..."):
            chunks = pipeline.ingest_documents()
            st.success(f"Ingested {len(chunks)} chunks from private documents.")

    question = st.text_area("Ask a question about your proprietary documents", height=200)
    if st.button("Search and answer") and question.strip():
        with st.spinner("Running relevance, answer generation, and verification..."):
            result = pipeline.query(question.strip())
            st.subheader("Answer")
            st.write(result.answer)
            st.metric("Verified", "Yes" if result.verified else "No")
            st.write("**Sources:**")
            for source in set(result.sources):
                st.write(f"- {source}")
            st.write("**Reason:**")
            st.write(result.reason)


if __name__ == "__main__":
    run_streamlit_app()
