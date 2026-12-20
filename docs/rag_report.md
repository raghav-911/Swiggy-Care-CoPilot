# Retrieval-augmented generation — Part D

## Chunking

Section chunking produced **12 chunks**; each retains a policy ID.
Fixed-size chunking at 200 characters produced **8 chunks**.

Three fixed-size boundaries that split a word:

- offset 200: `...n: 30 to 59 minute|s
For verified del...`
- offset 800: `...y cases before dec|iding on an approp...`
- offset 1000: `...take 5 to 7 busine|ss days to process...`

## Local embeddings and cosine check

MiniLM embedding dimension: 384. Largest absolute difference from scikit-learn cosine similarity over 100 seeded vector pairs: **5.55111512313e-17**.
The section and fixed-size chunk embeddings are persisted in `data/processed/policy_chunk_store.pkl`.

## Retrieval evaluation

- **section** Hit@1: 12/12 (1.000); Hit@3: 12/12 (1.000).
- **fixed** Hit@1: 10/12 (0.833); Hit@3: 12/12 (1.000).
- **keyword** Hit@1: 11/12 (0.917); Hit@3: 12/12 (1.000).

| ID | Question | Correct ID | Section top-1 / score | Fixed top-1 / score | Keyword top-1 / score |
|---|---|---|---|---|---|
| Q01 | My order was 20 minutes late. Is there compensation? | P01 | P01 / 0.5396 | P01 / 0.5154 | P01 / 0.3333 |
| Q02 | My order arrived 30 minutes late. What compensation applies? | P01 | P01 / 0.6825 | P01 / 0.6243 | P01 / 0.3333 |
| Q03 | The delivery was delayed by 55 minutes. How much compensation? | P01 | P01 / 0.6857 | P01 / 0.6421 | P01 / 0.3000 |
| Q04 | My order was delayed by 60 minutes. What compensation is due? | P01 | P01 / 0.7001 | P01 / 0.6745 | P01 / 0.3636 |
| Q05 | The delivery was 104 minutes late. What compensation is due? | P01 | P01 / 0.6275 | P01 / 0.5462 | P01 / 0.4000 |
| Q06 | How soon must I report a missing item? | P02 | P02 / 0.6529 | P02 / 0.5612 | P02 / 0.3750 |
| Q07 | Can I get money back for a missing item? | P02 | P02 / 0.5302 | P02 / 0.4695 | P02 / 0.3333 |
| Q08 | When should I report a food quality issue? | P03 | P03 / 0.7488 | P03 / 0.7005 | P03 / 0.6250 |
| Q09 | Will support automatically refund a poor quality meal? | P03 | P03 / 0.4173 | P03 / 0.3946 | P02 / 0.3750 |
| Q10 | How long does an approved refund take? | P04 | P04 / 0.8578 | P03 / 0.6115 | P04 / 0.5714 |
| Q11 | What happens if I was charged twice? | P05 | P05 / 0.4991 | P04 / 0.4275 | P05 / 0.2857 |
| Q12 | My payment failed but the money was deducted. What should I do? | P05 | P05 / 0.6407 | P05 / 0.5444 | P05 / 0.4167 |

Fixed-size chunks can cross policy boundaries, so their top chunk may include multiple IDs; evaluation counts a hit when the correct ID is among them. Keyword overlap can miss paraphrases such as ‘money back’ versus ‘refund’ and can be diluted by short queries. Semantic embeddings reduce this vocabulary gap, although broad queries can still retrieve a neighboring policy.

## Prompt and deterministic answer behavior

`build_prompt` supplies Goal, Context, Constraint, Format, and Example sections, then adds retrieved policy chunks and an optional `[MEMORY]` block. `mock_llm` uses only the first `[POLICY]` chunk, cites its ID, and can carry a tagged memory note; it makes no network calls.

## Refusal threshold and hallucination checks

Chosen `MIN_SCORE`: **0.336448**, from the observed in-scope and out-of-scope top-1 score distributions.
The lowest in-scope top-1 score is 0.417314; the highest out-of-scope top-1 score is 0.255583. The threshold is the midpoint because these observed score ranges are separated.
A deterministic subtopic selector resolves numeric P01 delay tiers and related handbook subsections after semantic policy retrieval; the mock LLM receives only the selected first chunk.

| In-scope ID | Expected policy | Top-1 score | Citation | Answer excerpt | Refused? |
|---|---|---:|---|---|---|
| Q01 | P01 | 0.5396 | P01 | According to policy P01, For a verified delivery delay below 30 minutes, compensation is INR 0. [P01]. | False |
| Q02 | P01 | 0.6825 | P01 | According to policy P01, For verified delays of 30 to 59 minutes inclusive, compensation is INR 50. [P01]. | False |
| Q03 | P01 | 0.6857 | P01 | According to policy P01, For verified delays of 30 to 59 minutes inclusive, compensation is INR 50. [P01]. | False |
| Q04 | P01 | 0.7001 | P01 | According to policy P01, For verified delays of 60 minutes or more, compensation is INR 100. [P01]. | False |
| Q05 | P01 | 0.6275 | P01 | According to policy P01, For verified delays of 60 minutes or more, compensation is INR 100. [P01]. | False |
| Q06 | P02 | 0.6529 | P02 | According to policy P02, Report missing items within 24 hours of delivery. [P02]. | False |
| Q07 | P02 | 0.5302 | P02 | According to policy P02, Support verifies the order and may refund the value of a confirmed missing item. [P02]. | False |
| Q08 | P03 | 0.7488 | P03 | According to policy P03, Report food quality concerns within 24 hours and include a description of the issue. [P03]. | False |
| Q09 | P03 | 0.4173 | P03 | According to policy P03, Support reviews food quality cases before deciding on an appropriate remedy. [P03]. | False |
| Q10 | P04 | 0.8578 | P04 | According to policy P04, An approved refund may take 5 to 7 business days to process. [P04]. | False |
| Q11 | P05 | 0.4991 | P05 | According to policy P05, A confirmed duplicate charge is reversed. Contact support if it remains after 7 business days. [P05]. | False |
| Q12 | P05 | 0.6407 | P05 | According to policy P05, If a failed payment was deducted, contact support with the transaction details; allow up to 7 business days for reversal. [P05]. | False |

Incorrect in-scope refusals/citations: **0**.

### Out-of-scope questions

| Question | Top-1 similarity | Answer |
|---|---:|---|
| Which restaurants are open right now? | 0.2320 | `No policy found for this question.` |
| Who owns Swiggy? | 0.0777 | `No policy found for this question.` |
| Can you recommend a dish for dinner? | 0.2556 | `No policy found for this question.` |

Correct out-of-scope refusals: **3/3**.

## Retrieval versus fine-tuning

Retrieval fits a policy handbook because the policy text can change independently of the answering code.
A revised compensation rule can be re-chunked and re-embedded without collecting new training labels.
The retrieved context provides a direct source for the answer and its policy citation.
A similarity threshold can refuse questions when no handbook section is relevant.
Local embeddings keep the system usable without a paid API or cloud account.
Versioning the chunk store alongside the handbook makes policy updates traceable.
Retrieval is less suitable for mapping varied ticket wording to a fixed support category.
Part C's classifier learns labeled examples and can return a routing category with a confidence score.
