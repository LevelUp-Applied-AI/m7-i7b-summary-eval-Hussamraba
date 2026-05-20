# Module 7 Integrated Evaluation Report

## 1. Comparison Table

| Task | Approach | Model | Training cost | Inference cost | Quality metric | Value |
|---|---|---|---|---|---|---|
| Sentiment classification (Lab 7A) | Fine-tuning | DistilBERT | ~30 min CPU + 3K labels | ~50 ms / example | Macro-F1 | INSERT_LAB7A_MACRO_F1 |
| Domain transfer of fine-tuned classifier (Integration 7A) | Fine-tuned model on out-of-domain data | Same fine-tuned DistilBERT | Already trained | ~50 ms / example | Domain-shift judgment | Visible domain shift on tech-news articles |
| Extractive QA (Lab 7B) | Pre-trained inference | distilbert-base-cased-distilled-squad | 0 | ~50 ms / example | EM / token-F1 | INSERT_QA_EM / INSERT_QA_F1 |
| Abstractive summarization (Integration 7B) | Pre-trained inference | sshleifer/distilbart-cnn-6-6 | 0 | ~3 sec / example | ROUGE-1 / ROUGE-2 / ROUGE-L F1 | 0.37 / 0.16 / 0.27 |

## 2. Findings

- The pre-trained summarization model achieved ROUGE-1 / ROUGE-2 / ROUGE-L F1 scores of 0.37 / 0.16 / 0.27 on 120 tech-news articles. This shows that the model can produce useful summaries without task-specific training, but the scores also show a clear gap between generated summaries and reference summaries.

- The summarization model performed better when the article had a clear central event and a named person or entity. The high-ROUGE examples included articles about Heidi Pratt, John Mayer, and Jack Wagner.

- The low-ROUGE examples show that the model sometimes focuses on a different part of the article than the reference summary. For example, NEWS_0042 had a ROUGE-L score of only 0.08 because the generated summary focused on new graduates and jobs, while the reference summary focused on a high-profile film producer.

- Fine-tuning is strongest when labeled data matches the target task. Pre-trained inference is faster to deploy, but it needs stronger review when the output will be used in production.

- Overall, pre-trained summarization is useful for low-stakes internal summaries, but human review is still important because ROUGE does not fully measure factual faithfulness.

## 3. Faithfulness Check

### Example 1 — Low ROUGE

**Article ID:** NEWS_0042  
**ROUGE-L:** 0.08

**Reference summary:**  
> One high-profile film producer has fired hundreds...

**Predicted summary:**  
> New grads are looking for jobs near their coll...

**Faithfulness judgment:** Needs review

**Comment:**  
This summary received very low ROUGE-L because the predicted summary appears to focus on a different topic than the reference summary. The reference summary is about a high-profile film producer, while the predicted summary is about new graduates looking for jobs. ROUGE correctly caught the low overlap, but a human check is needed to decide whether the prediction is faithful to another part of the article or simply off-topic.

### Example 2 — Mid ROUGE

**Article ID:** NEWS_0083  
**ROUGE-L:** 0.24

**Reference summary:**  
> NEW: At concert, Michelle Obama urges young pe...

**Predicted summary:**  
> Michelle Obama calls on young people to play a...

**Faithfulness judgment:** Likely faithful

**Comment:**  
This summary has a mid-level ROUGE-L score because the main entity and main idea overlap: Michelle Obama encouraging young people. ROUGE captures some of this overlap, but the score is not very high because the wording and details are not identical. This shows that a summary can still be useful even when ROUGE is only moderate.

### Example 3 — High ROUGE

**Article ID:** NEWS_0079  
**ROUGE-L:** 0.62

**Reference summary:**  
> Heidi Pratt was rushed to a hospital in Costa...

**Predicted summary:**  
> Heidi Pratt was taken to a hospital for an un...

**Faithfulness judgment:** Likely faithful

**Comment:**  
This summary received high ROUGE-L because the predicted summary closely matches the reference summary in the main entity, event, and wording. ROUGE works well here because the generated summary and the reference summary describe the same central event using similar language. However, even with high ROUGE, a final faithfulness check should verify that every detail appears in the original article.

## 4. Production Decision Matrix

| Scenario | Recommendation | Justification |
|---|---|---|
| Real-time app-review sentiment dashboard for trading desk | Fine-tuning | Fine-tuning is the better choice because the task is domain-specific and labeled app-review data exists, so the model can be optimized directly for the target decision. |
| Internal tech / entertainment news summary digest for a newsroom team | Pre-trained inference with human review | The summarizer achieved 0.37 / 0.16 / 0.27 ROUGE-1/2/L on 120 articles, which is useful for internal drafts, but human review is still needed because ROUGE does not guarantee faithfulness. |
| Domain-expert QA on legal contracts | Fine-tuning or domain adaptation | Legal contracts require high precision and faithfulness, so a general pre-trained QA model should not be trusted without legal-domain evaluation and likely domain-specific fine-tuning. |

## 5. What I Would Do Differently

If I had a labeled summarization dataset for the tech / entertainment news domain, I would fine-tune a summarization model directly on that dataset instead of relying only on a general pre-trained model. The current model achieved ROUGE-1 / ROUGE-2 / ROUGE-L scores of 0.37 / 0.16 / 0.27, which is useful but not strong enough for fully automatic publication. I would also add a faithfulness audit because ROUGE measures word overlap, not whether every generated claim is supported by the article.

## 6. Limits of the Evaluation

The main limitation is that ROUGE does not fully measure faithfulness. A summary can share many words with the reference and still contain an unsupported claim, or it can be faithful but receive a lower score because it uses different wording. The evaluation also does not measure latency under production load; the reported inference cost is only an approximate single-request CPU estimate. For production use, I would combine ROUGE with human faithfulness checks and latency testing under realistic traffic.