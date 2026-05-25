from typing import List, Dict, Any
from src.interfaces.embedding import EmbeddingProvider
from src.interfaces.vector_store import VectorStoreProvider
from src.infrastructure.llm.llm_registry import LLMRegistry

# Similarity threshold — chunks scoring below this are considered low-confidence.
# similarity_score = 1 - cosine_distance  (range: 0.0 → 1.0)
SIMILARITY_THRESHOLD = 0.7


class QueryService:
    """
    Orchestrates the retrieval pipeline for a single user query:

      1. Embed the query text via Vertex AI (same model + version as ingestion)
      2. Run VECTOR_SEARCH across ALL documents in BigQuery (top_k results)
      3. Apply similarity threshold (0.7):
           - Keep only chunks with similarity >= 0.7  → low_confidence = False
           - If none meet the threshold, fallback to all top-k → low_confidence = True
      4. Format and return the results

    Note: Search is cross-document — thread_id is validated by the caller
    (/query endpoint) but is NOT used to filter the BigQuery search.
    """

    def __init__(
        self,
        vector_store: VectorStoreProvider,
    ):
        self.vector_store = vector_store
        self.llm_registry = LLMRegistry()

    def query(
        self,
        session_id: str,
        query_text: str,
        top_k: int = 5,
        embedding_provider: EmbeddingProvider = None,
        embedding_version: str = "v1",
        service_provider: str = "openai",
        model_name: str = "gpt-4o-mini",
    ) -> dict:
        """
        Runs the full RAG pipeline.
        """
        # Clamp to valid range
        top_k = max(1, min(top_k, 20))

        # ── 1. Embed the query ──────────────────────────────────────────
        query_vector: List[float] = embedding_provider.embed_query(query_text)

        # ── 2. Vector search strictly across this Session ────────────────────
        raw_results = self.vector_store.search_chunks(
            query_vector=query_vector, 
            session_id=session_id,
            top_k=top_k, 
            embedding_version=embedding_version
        )
        
        # Format the fetched chunks
        chunks_used = []
        context_string = ""
        
        if raw_results:
            scored = []
            for row in raw_results:
                similarity = round(1.0 - float(row["distance"]), 4)
                scored.append({**row, "similarity_score": similarity})

            high_confidence = [r for r in scored if r["similarity_score"] >= SIMILARITY_THRESHOLD]
            final_results   = high_confidence if high_confidence else scored

            chunks_used = [
                {
                    "rank":             i + 1,
                    "chunk_text":       r.get("chunk_text") or "",
                    "document_name":    r.get("document_name") or "",
                    "chunk_type":       r.get("chunk_type") or "text",
                    "similarity_score": r["similarity_score"],
                }
                for i, r in enumerate(final_results)
            ]
            
            for chunk in chunks_used:
                context_string += f"---\n[Rank {chunk['rank']} | Doc: {chunk['document_name']}]\n{chunk['chunk_text']}\n"
        
        # ── 3. Fetch Session History ──────────────────────────────────────
        history_rows = self.vector_store.get_session_history(session_id=session_id, limit=10)
        history_string = "Previous Conversation:\n"
        turn_counter = 1
        for row in history_rows:
            history_string += f"{row['role'].upper()}: {row['content']}\n"
            turn_counter = max(turn_counter, row["turn"] + 1)
            
        if not history_rows:
            history_string = "No previous conversation.\n"

        # ── 4. Prompt Construction & Generation ───────────────────────────
        system_prompt = f"""You are a helpful AI assistant analyzing provided documents to answer user queries accurately.
Use the following context from indexed documents to answer the question. If the context does not contain the answer, say "I do not have enough information to answer that." Do not hallucinate outside the provided documents.

CONTEXT:
{context_string}

{history_string}
"""
        user_prompt = query_text
        
        # ── 5. Generation Execution & Cost calculation ───────────────────
        answer, cost_usd = self.llm_registry.generate(
            provider=service_provider,
            model_name=model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt
        )

        # ── 6. Store Database Turns ───────────────────────────────────────
        # Store User Turn
        self.vector_store.store_session_turn(
            session_id=session_id,
            turn=turn_counter,
            role="user",
            content=query_text,
            model_provider=None,
            cost_usd=0.0
        )
        # Store Assistant Turn
        self.vector_store.store_session_turn(
            session_id=session_id,
            turn=turn_counter + 1,
            role="assistant",
            content=answer,
            model_provider=f"{service_provider}:{model_name}",
            cost_usd=cost_usd
        )

        # ── 7. Return exactly what main.py expects ──────────────────────
        return {
            "answer": answer,
            "cost_usd": cost_usd,
            "chunks_used": chunks_used
        }
