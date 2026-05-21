# Compose Analysis: Summarize-then-QA

## 1. Test Set Design

I created a 20-question extractive QA test set using articles from `data/tech_news_articles.csv`. Each row includes a question ID, article ID, question, gold answer, and a supporting evidence span from the original article. The goal was to keep the task extractive, so every gold answer was selected from the article text itself.

The test set focuses on factual and entity-based questions, including questions about named entities and years mentioned in the article. These question types are useful for comparing whether the QA model performs better when it receives the full article or when it receives only a generated summary.

## 2. Strategy A Results

Strategy A runs QA directly on the full article. If the article is longer than the QA context window, the article is split into overlapping chunks. The QA model runs on each chunk, and the final answer is selected from the chunk with the highest QA score.

Strategy A achieved:

- EM: 0.10
- F1: 0.10
- n: 20

Strategy A is useful because it preserves access to the full article evidence. This is important when the answer appears later in the article or when the answer is a small detail that a summarizer might remove. However, in this test set, Strategy A performed weakly because several questions were broad, such as asking for any named entity in the article. Broad questions can produce multiple reasonable answer spans, which makes exact-match evaluation difficult.

## 3. Strategy B Results

Strategy B summarizes the article first and then runs QA on the generated summary. This gives the QA model a shorter context and reduces the amount of text it needs to process.

Strategy B achieved:

- EM: 0.15
- F1: 0.15
- n: 20

Strategy B performed slightly better than Strategy A in this run. This likely happened because many of the questions targeted central information such as major names, dates, or events. Since summaries usually preserve the main topic and main entities, the QA model sometimes had enough information to answer correctly from the summary.

## 4. Faithfulness Analysis

A major risk with Strategy B is summarization-induced information loss. If the summary removes the sentence that contains the answer, the QA model cannot recover that answer because it only sees the summary, not the original article.

For example, if the original article contains a detailed sentence about a specific legal event, organization, person, or date, the full-article strategy can still search for that evidence through chunking. The summary strategy may omit that sentence if it is not central to the overall article. In that case, Strategy B fails not because the QA model is broken, but because the summarization step removed the evidence before QA started.

This shows that summarization can reduce compute cost, but it can also reduce faithfulness and answer accuracy for detail-based questions.

## 5. Recommendation

Based on these results, I recommend using Strategy A when the article is longer than 800 words and the question asks for a specific detail, especially when the answer location is unknown. Full-article QA with chunking costs more compute, but it is safer because it keeps more evidence available.

I recommend using Strategy B when the article is longer than 2,000 words and the question is high-level, such as asking about the main person, company, year, or central event. In this run, Strategy B achieved EM 0.15 and F1 0.15, compared with Strategy A at EM 0.10 and F1 0.10, so summarization-first QA was slightly better for this broad-question test set.

Overall, Strategy A is safer for detail-sensitive extractive QA, while Strategy B is useful when compute savings matter and the question targets the main idea of the article.
