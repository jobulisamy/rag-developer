import argparse
import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from retrieval.retriever import get_retriever
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("eval/results")
TEST_SUITE_PATH = Path("eval/test_suite.json")


def load_test_suite() -> list[dict]:
    with open(TEST_SUITE_PATH) as f:
        return json.load(f)


def compute_precision_at_5(docs: list[Document], ground_truth: str) -> float:
    if not docs:
        return 0.0
    hits = sum(1 for doc in docs if ground_truth.lower() in doc.page_content.lower())
    return hits / len(docs)


def llm_judge(query: str, answer: str, context: str, aspect: str) -> float:
    llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0)
    if aspect == "faithfulness":
        prompt = (
            f"Rate 0-1 how faithful this answer is to the context.\n"
            f"1.0 = fully grounded, 0.0 = hallucinated.\n"
            f"Context: {context[:2000]}\nAnswer: {answer}\nReturn only a number."
        )
    else:
        prompt = (
            f"Rate 0-1 how relevant this answer is to the question.\n"
            f"1.0 = perfectly on-topic, 0.0 = off-topic.\n"
            f"Question: {query}\nAnswer: {answer}\nReturn only a number."
        )
    resp = llm.invoke(prompt)
    try:
        return max(0.0, min(1.0, float(resp.content.strip())))
    except ValueError:
        logger.warning("LLM judge returned non-numeric: %r", resp.content)
        return 0.0


def run_evaluation(retriever_type: str, chunk_size: int) -> dict:
    retriever = get_retriever(retriever_type=retriever_type, k=5)
    test_cases = load_test_suite()
    llm = ChatOpenAI(model=config.LLM_MODEL, temperature=0)
    rows = []

    for i, case in enumerate(test_cases, 1):
        query = case["question"]
        ground_truth = case["answer"]
        logger.info("[%d/%d] Evaluating: %s", i, len(test_cases), query[:60])

        docs = retriever.invoke(query)
        precision = compute_precision_at_5(docs, ground_truth)
        context = "\n\n".join(doc.page_content for doc in docs)
        answer = llm.invoke(f"Context: {context}\n\nQuestion: {query}\n\nAnswer:").content
        faithfulness = llm_judge(query, answer, context, "faithfulness")
        relevance = llm_judge(query, answer, context, "relevance")

        rows.append({
            "question": query,
            "precision_at_5": precision,
            "faithfulness": faithfulness,
            "relevance": relevance,
        })

    return {
        "precision_at_5": sum(r["precision_at_5"] for r in rows) / len(rows),
        "faithfulness": sum(r["faithfulness"] for r in rows) / len(rows),
        "relevance": sum(r["relevance"] for r in rows) / len(rows),
        "details": rows,
    }


def save_results(metrics: dict, retriever_type: str, chunk_size: int) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"eval_{ts}_{retriever_type}_cs{chunk_size}.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "precision_at_5", "faithfulness", "relevance"])
        writer.writeheader()
        writer.writerows(metrics["details"])

    print("\n=== Evaluation Results ===")
    print(f"Precision@5:  {metrics['precision_at_5']:.3f}  (target >= 0.87)")
    print(f"Faithfulness: {metrics['faithfulness']:.3f}  (target >= 0.80)")
    print(f"Relevance:    {metrics['relevance']:.3f}")
    print(f"Saved to:     {csv_path}")
    return csv_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument("--retriever", default="chroma", choices=["chroma", "pinecone"])
    parser.add_argument("--chunk-size", type=int, default=512)
    args = parser.parse_args()
    metrics = run_evaluation(args.retriever, args.chunk_size)
    save_results(metrics, args.retriever, args.chunk_size)
