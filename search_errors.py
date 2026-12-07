import json
import numpy as np
from sentence_transformers import SentenceTransformer


def format_error_chunk(item: dict) -> str:
    title_or_sig = (
        item.get("error_title")
        or item.get("error_signature")
        or item.get("topic")
        or ""
    )
    tags = item.get("tags") or []
    tag_str = ", ".join(str(t) for t in tags if t)

    parts = [
        f"ID: {item.get('id', '')}",
        f"Language: {item.get('language', '')}",
        f"Topic: {item.get('topic', '')}",
        f"Error: {title_or_sig}",
        f"Symptom: {item.get('symptom', '')}",
        f"Root Cause: {item.get('root_cause', '')}",
        f"Fix: {item.get('fix', '')}",
        f"Tags: {tag_str}",
    ]
    cleaned = [str(p).strip() for p in parts if p and str(p).split(":", 1)[-1].strip()]
    return " | ".join(cleaned)


def load_errors(json_path: str = "errors_log.json") -> tuple[list[dict], list[str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = data if isinstance(data, list) else data.get("errors", [])
    chunks = [format_error_chunk(item) for item in records if isinstance(item, dict)]
    return records, chunks


class ErrorRetriever:
    def __init__(self, records: list[dict], chunks: list[str], model_name: str = "all-MiniLM-L6-v2"):
        self.records = records
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.embeddings = np.asarray(
            self.model.encode(chunks, normalize_embeddings=True),
            dtype=np.float32,
        )

    def search(self, query: str, top_k: int = 3, language: str | None = None) -> list[dict]:
        query_vec = np.asarray(
            self.model.encode([query], normalize_embeddings=True)[0],
            dtype=np.float32,
        )
        scores = self.embeddings @ query_vec

        ranked = []
        for idx, score in enumerate(scores):
            rec = self.records[idx]
            if language and str(rec.get("language", "")).lower() != language.lower():
                continue
            ranked.append((float(score), rec))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        results = []
        for score, rec in ranked[:top_k]:
            results.append({
                "score": round(score, 4),
                "id": rec.get("id"),
                "language": rec.get("language"),
                "error": rec.get("error_title") or rec.get("error_signature") or rec.get("topic"),
                "root_cause": rec.get("root_cause"),
                "fix": rec.get("fix"),
            })
        return results


if __name__ == "__main__":
    records, chunks = load_errors("errors_log.json")
    retriever = ErrorRetriever(records, chunks)

    test_query = "index out of range while checking next element in array"
    matches = retriever.search(test_query, top_k=2)
    for m in matches:
        print(m)
