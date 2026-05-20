import os
import json
from pathlib import Path

import pandas as pd
from transformers import pipeline
from rouge_score import rouge_scorer


def get_summarizer_model_name() -> str:
    """
    Return the summarization model name.

    The autograder may set SUMM_MODEL_FOR_CI to use a small substitute model
    during smoke tests. If it is not set, we use the default assignment model.
    """
    return os.environ.get("SUMM_MODEL_FOR_CI", "sshleifer/distilbart-cnn-6-6")


def _articles_path() -> str:
    return os.environ.get("ARTICLES_PATH", "data/tech_news_articles.csv")


def _references_path() -> str:
    return os.environ.get(
        "REFERENCES_PATH",
        "data/tech_news_summaries_reference.csv",
    )


def _output_path() -> str:
    return os.environ.get("OUTPUT_PATH", "summary_predictions.csv")


def build_summarizer(model_name: str):
    """
    Build a Hugging Face summarization pipeline.

    Parameters
    ----------
    model_name:
        The Hugging Face model id.

    Returns
    -------
    A transformers pipeline for summarization.
    """
    return pipeline("summarization", model=model_name)


def summarize_one(
    summ,
    text: str,
    max_length: int = 120,
    min_length: int = 30,
) -> str:
    """
    Summarize a single article.

    We use deterministic decoding:
    - do_sample=False means the model does not randomly sample words.
    - num_beams=4 means beam search checks several possible summaries
      and chooses a stronger one.
    """
    result = summ(
        text,
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
        num_beams=4,
    )

    return result[0]["summary_text"]


def compute_rouge(pred: str, ref: str) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.

    Important:
    rouge_scorer.score expects:
        scorer.score(reference, prediction)

    Returns
    -------
    dict with float values:
        {
            "rouge1": ...,
            "rouge2": ...,
            "rougeL": ...
        }
    """
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    scores = scorer.score(ref, pred)

    return {
        "rouge1": float(scores["rouge1"].fmeasure),
        "rouge2": float(scores["rouge2"].fmeasure),
        "rougeL": float(scores["rougeL"].fmeasure),
    }


def evaluate_summaries(summ, articles_df: pd.DataFrame, refs_df: pd.DataFrame) -> dict:
    """
    Summarize each article and score the generated summary against
    its reference summary.

    articles_df columns:
        article_id, text

    refs_df columns:
        article_id, reference_summary

    Returns aggregate ROUGE scores and per-article predictions.
    """
    merged = articles_df.merge(refs_df, on="article_id", how="inner")

    predictions = []

    for _, row in merged.iterrows():
        article_id = str(row["article_id"])
        article_text = str(row["text"])
        reference_summary = str(row["reference_summary"])

        predicted_summary = summarize_one(summ, article_text)
        rouge = compute_rouge(predicted_summary, reference_summary)

        predictions.append(
            {
                "article_id": article_id,
                "reference_summary": reference_summary,
                "predicted_summary": predicted_summary,
                "rouge1": rouge["rouge1"],
                "rouge2": rouge["rouge2"],
                "rougeL": rouge["rougeL"],
            }
        )

    n = len(predictions)

    if n == 0:
        return {
            "rouge1": 0.0,
            "rouge2": 0.0,
            "rougeL": 0.0,
            "n": 0,
            "predictions": [],
        }

    rouge1_mean = sum(row["rouge1"] for row in predictions) / n
    rouge2_mean = sum(row["rouge2"] for row in predictions) / n
    rougeL_mean = sum(row["rougeL"] for row in predictions) / n

    return {
        "rouge1": float(rouge1_mean),
        "rouge2": float(rouge2_mean),
        "rougeL": float(rougeL_mean),
        "n": n,
        "predictions": predictions,
    }


def main() -> None:
    articles_path = _articles_path()
    references_path = _references_path()
    output_path = _output_path()

    articles_df = pd.read_csv(articles_path)
    refs_df = pd.read_csv(references_path)

    model_name = get_summarizer_model_name()
    summ = build_summarizer(model_name)

    results = evaluate_summaries(summ, articles_df, refs_df)

    predictions_df = pd.DataFrame(results["predictions"])
    predictions_df.to_csv(output_path, index=False)

    metrics = {
        "rouge1": results["rouge1"],
        "rouge2": results["rouge2"],
        "rougeL": results["rougeL"],
        "n": results["n"],
        "model": model_name,
    }

    output_file = Path(output_path)
    metrics_path = output_file.with_name(
        output_file.stem.replace("_predictions", "") + "_metrics.json"
    )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Wrote predictions to {output_path}")
    print(f"Wrote metrics to {metrics_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()