import json
from pathlib import Path

import pandas as pd
from transformers import pipeline

from qa_utils import (
    build_qa_pipeline,
    exact_match,
    get_qa_model_name,
    predict_one,
    token_f1,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
ARTICLES_PATH = ROOT_DIR / "data" / "tech_news_articles.csv"
TEST_SET_PATH = Path(__file__).resolve().parent / "qa_test_set.csv"
PREDICTIONS_PATH = Path(__file__).resolve().parent / "compose_predictions.csv"
METRICS_PATH = Path(__file__).resolve().parent / "compose_metrics.json"


def split_into_chunks(text: str, max_chunk: int = 384, overlap: int = 64):
    words = str(text).split()

    if len(words) <= max_chunk:
        return [str(text)]

    chunks = []
    step = max_chunk - overlap

    for start in range(0, len(words), step):
        end = start + max_chunk
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(words):
            break

    return chunks


def qa_full_article(qa, question: str, article: str, max_chunk: int = 384) -> str:
    """
    Strategy A:
    Run QA on the full article.
    If the article is too long, split it into overlapping chunks and return
    the answer with the highest QA score.
    """
    chunks = split_into_chunks(article, max_chunk=max_chunk, overlap=64)

    best_answer = ""
    best_score = -1.0

    for chunk in chunks:
        result = predict_one(qa, question, chunk)
        answer = result.get("answer", "")
        score = float(result.get("score", 0.0))

        if score > best_score:
            best_score = score
            best_answer = answer

    return best_answer


def qa_via_summary(
    qa,
    summ,
    question: str,
    article: str,
    max_summary_length: int = 120,
) -> str:
    """
    Strategy B:
    Summarize first, then run QA on the summary.
    """
    summary_result = summ(
        article,
        max_length=max_summary_length,
        min_length=30,
        do_sample=False,
        num_beams=4,
        truncation=True,
    )

    if isinstance(summary_result, list):
        summary = summary_result[0].get("summary_text", "")
    else:
        summary = str(summary_result)

    result = predict_one(qa, question, summary)
    return result.get("answer", "")


def evaluate_strategies(qa, summ, test_set: pd.DataFrame, articles_df: pd.DataFrame):
    """
    Evaluate Strategy A and Strategy B on the full QA test set.
    """
    articles_lookup = {
        str(row["article_id"]): str(row["text"])
        for _, row in articles_df.iterrows()
    }

    predictions = []

    a_em_scores = []
    a_f1_scores = []
    b_em_scores = []
    b_f1_scores = []

    for _, row in test_set.iterrows():
        qid = str(row["qid"])
        article_id = str(row["article_id"])
        question = str(row["question"])
        gold_answer = str(row["gold_answer"])

        if article_id not in articles_lookup:
            raise KeyError(f"Article ID not found: {article_id}")

        article = articles_lookup[article_id]

        strategy_a_pred = qa_full_article(qa, question, article)
        strategy_b_pred = qa_via_summary(qa, summ, question, article)

        strategy_a_em = exact_match(strategy_a_pred, gold_answer)
        strategy_a_f1 = token_f1(strategy_a_pred, gold_answer)

        strategy_b_em = exact_match(strategy_b_pred, gold_answer)
        strategy_b_f1 = token_f1(strategy_b_pred, gold_answer)

        a_em_scores.append(strategy_a_em)
        a_f1_scores.append(strategy_a_f1)
        b_em_scores.append(strategy_b_em)
        b_f1_scores.append(strategy_b_f1)

        predictions.append(
            {
                "qid": qid,
                "question": question,
                "strategy_a_pred": strategy_a_pred,
                "strategy_b_pred": strategy_b_pred,
                "gold_answer": gold_answer,
                "strategy_a_em": strategy_a_em,
                "strategy_a_f1": strategy_a_f1,
                "strategy_b_em": strategy_b_em,
                "strategy_b_f1": strategy_b_f1,
            }
        )

    n = len(test_set)

    return {
        "strategy_a": {
            "em": sum(a_em_scores) / n,
            "f1": sum(a_f1_scores) / n,
            "n": n,
        },
        "strategy_b": {
            "em": sum(b_em_scores) / n,
            "f1": sum(b_f1_scores) / n,
            "n": n,
        },
        "predictions": predictions,
    }


def main():
    articles_df = pd.read_csv(ARTICLES_PATH)
    test_set = pd.read_csv(TEST_SET_PATH)

    required_columns = [
        "qid",
        "article_id",
        "question",
        "gold_answer",
        "gold_evidence_in_article",
    ]

    missing = [col for col in required_columns if col not in test_set.columns]

    if missing:
        raise ValueError(f"qa_test_set.csv is missing columns: {missing}")

    if len(test_set) != 20:
        raise ValueError("qa_test_set.csv must contain exactly 20 rows.")

    qa_model_name = get_qa_model_name()
    qa = build_qa_pipeline(qa_model_name)

    summ = pipeline("summarization", model="sshleifer/distilbart-cnn-6-6")

    result = evaluate_strategies(qa, summ, test_set, articles_df)

    predictions_df = pd.DataFrame(result["predictions"])
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    metrics = {
        "strategy_a": result["strategy_a"],
        "strategy_b": result["strategy_b"],
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Saved:", PREDICTIONS_PATH)
    print("Saved:", METRICS_PATH)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
