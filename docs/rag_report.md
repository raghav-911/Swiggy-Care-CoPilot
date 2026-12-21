# Retrieval-augmented generation — Part D

## Chunking

Section chunking produced **12 chunks**; each retains a policy ID.
Fixed-size chunking at 200 characters produced **15 chunks**.

Three fixed-size boundaries that split a word:

- offset 400: `... the original paym|ent method. Wallet...`
- offset 600: `...n the order was pl|aced.

## P03 - Mi...`
- offset 1000: `...ints receive a ref|und of up to 100 p...`

## Local embeddings and cosine check

MiniLM embedding dimension: 384. Largest absolute difference from scikit-learn cosine similarity over 100 seeded vector pairs: **5.55111512313e-17**.
The section and fixed-size chunk embeddings are persisted in `data/processed/policy_chunk_store.pkl`.

## Retrieval evaluation

- **section** Hit@1: 10/12 (0.833); Hit@3: 11/12 (0.917).
- **fixed** Hit@1: 5/12 (0.417); Hit@3: 11/12 (0.917).
- **keyword** Hit@1: 6/12 (0.500); Hit@3: 9/12 (0.750).

| ID | Question | Correct ID | Section top-1 / score | Fixed top-1 / score | Keyword top-1 / score |
|---|---|---|---|---|---|
| Q01 | My food reached after an hour, do I get anything for the wait? | P01 | P04 / 0.4460 | P03 / 0.4105 | P01 / 0.3077 |
| Q02 | How long until the money is back in my bank account after cancelling? | P02 | P02 / 0.5340 | P02 / 0.4818 | P05 / 0.3077 |
| Q03 | They forgot to include my raita | P03 | P03 / 0.3080 | P02 / 0.2740 | P02 / 0.1667 |
| Q04 | The biryani was stone cold and soggy when it arrived | P04 | P04 / 0.2763 | P03 / 0.2488 | P01 / 0.4000 |
| Q05 | Amount debited from my UPI but the order did not go through | P05 | P05 / 0.5190 | P04 / 0.4708 | P02 / 0.4167 |
| Q06 | Can I pay by cash for a 3000 rupee order? | P06 | P06 / 0.5507 | P06 / 0.4994 | P07 / 0.3000 |
| Q07 | I changed my mind right after placing the order, any charge? | P07 | P07 / 0.4088 | P07 / 0.4781 | P07 / 0.4545 |
| Q08 | Can I use two coupons together? | P08 | P08 / 0.4246 | P07 / 0.3796 | P07 / 0.1667 |
| Q09 | I got a new SIM and need to update my registered number | P09 | P09 / 0.4905 | P08 / 0.3646 | P09 / 0.4167 |
| Q10 | The app freezes whenever I open the cart | P10 | P10 / 0.5306 | P10 / 0.4110 | P10 / 0.2857 |
| Q11 | Do Gold members pay delivery fee on small orders? | P11 | P11 / 0.6623 | P06 / 0.4840 | P11 / 0.5556 |
| Q12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 / 0.3322 | P12 / 0.3044 | P12 / 0.2500 |

Fixed-size chunks can cross policy boundaries, so their top chunk may include multiple IDs; evaluation counts a hit when the correct ID is among them. Keyword overlap can miss paraphrases such as ‘money back’ versus ‘refund’ and can be diluted by short queries. Semantic embeddings reduce this vocabulary gap, although broad queries can still retrieve a neighboring policy.

## Prompt and deterministic answer behavior

`build_prompt` supplies Goal, Context, Constraint, Format, and Example sections, then adds retrieved policy chunks and an optional `[MEMORY]` block. `mock_llm` uses only the first `[POLICY]` chunk, cites its ID, and can carry a tagged memory note; it makes no network calls.

## Refusal threshold and hallucination checks

Chosen `MIN_SCORE`: **0.207178**, from the observed in-scope and out-of-scope top-1 score distributions.
The lowest in-scope top-1 score is 0.276282; the highest out-of-scope top-1 score is 0.138074. The threshold is the midpoint because these observed score ranges are separated.
A deterministic subtopic selector resolves numeric P01 delay tiers and related handbook subsections after semantic policy retrieval; the mock LLM receives only the selected first chunk.

| In-scope ID | Expected policy | Top-1 score | Citation | Answer excerpt | Refused? |
|---|---|---:|---|---|---|
| Q01 | P01 | 0.4460 | P01 | According to policy P01, When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]. | False |
| Q02 | P02 | 0.5340 | P02 | According to policy P02, Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]. | False |
| Q03 | P03 | 0.3080 | P03 | According to policy P03, A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]. | False |
| Q04 | P04 | 0.2763 | P04 | According to policy P04, Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]. | False |
| Q05 | P05 | 0.5190 | P05 | According to policy P05, If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]. | False |
| Q06 | P06 | 0.5507 | P06 | According to policy P06, Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]. | False |
| Q07 | P07 | 0.4088 | P07 | According to policy P07, An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]. | False |
| Q08 | P08 | 0.4246 | P08 | According to policy P08, Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]. | False |
| Q09 | P09 | 0.4905 | P09 | According to policy P09, The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]. | False |
| Q10 | P10 | 0.5306 | P10 | According to policy P10, For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]. | False |
| Q11 | P11 | 0.6623 | P11 | According to policy P11, Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]. | False |
| Q12 | P12 | 0.3322 | P12 | According to policy P12, A ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection. [P12]. | False |

Incorrect in-scope refusals/citations: **0**.

### Out-of-scope questions

| Question | Top-1 similarity | Answer |
|---|---:|---|
| What is the capital of Australia? | 0.0207 | `No policy found for this question.` |
| Recommend a good laptop under 60000 rupees | 0.1381 | `No policy found for this question.` |
| How do I invest in mutual funds? | 0.0462 | `No policy found for this question.` |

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
