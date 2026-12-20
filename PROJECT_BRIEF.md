# Swiggy Care Copilot — reconstructed project brief

> This brief was authored from the user's pasted project instructions because no original `PROJECT_BRIEF.md` or supplied generator was available. The generator and evaluation inputs in this repository are therefore project-authored synthetic fixtures, not copied from an external specification. The pasted instructions remain the source for the required stages, restrictions, and acceptance criteria.

## Objective and constraints

Build a reproducible, local Python application for synthetic food-delivery analytics, customer segmentation, refund-risk prediction, ticket classification, policy retrieval, a tool-using support agent with memory, and a FastAPI interface. Use CPU-compatible libraries, INR, `random_state=42` where required, a local sentence embedding model, and a deterministic `mock_llm`. Do not use paid APIs, API keys, cloud services, or real customer data. Never fabricate experimental results. Keep raw generated data in `data/raw/` and derived data in `data/processed/`.

## Part A data contract

`python src/generate_data.py` deterministically writes 4,000 unique synthetic orders plus one exact duplicate row, 1,200 synthetic ticket examples, and a policy handbook to `data/raw/`. The cleaned order table must contain exactly 4,000 rows. Order IDs follow `ORD` plus six digits. `order_date` is formatted `%Y-%m-%d`. Orders include IDs, customer demographics, city and tier, cuisine, payment mode, weather, item count, membership, order value in INR, delivery distance, promised and actual delivery minutes, restaurant rating, and refund label. The generator injects missing ages and ratings, skewed order values, and plausible late-delivery/refund relationships using seed 42.

The generated order columns are: `order_id`, `customer_id`, `order_date`, `city`, `city_tier`, `cuisine_category`, `payment_mode`, `weather`, `item_count`, `membership_level`, `customer_age`, `order_value_inr`, `delivery_distance_km`, `promised_delivery_min`, `actual_delivery_min`, `restaurant_rating`, and `refund_requested`. Ticket columns are `ticket_id`, `order_id`, `customer_id`, `ticket_text`, and `category`. About eight percent of ticket messages use one of two shared low-context phrases across categories to create realistic ambiguity for evaluation. Authored delay fixtures are `ORD000266` (104 minutes), `ORD000267` (29 minutes), `ORD000268` (30 minutes), and `ORD000269` (60 minutes). The handbook is arranged into 12 subsections retaining IDs P01 through P05. P01 delay compensation is INR 0 below 30 minutes, INR 50 for 30–59 minutes, and INR 100 for 60 minutes or more.

Clean orders by removing exact duplicates (keep first), parsing the explicit date format, imputing restaurant ratings and ages with their medians, and adding the 1.5×IQR high-value indicator without removing outliers. Feature engineering adds month, day of week, weekend, delay, delay ratio, value per item, distance band, ordinal membership code (Basic < Silver < Gold), and one-hot encodings of city tier, cuisine, payment mode, and weather. Keep customer ID, order ID, and refund label; do not scale in Part A.

## Later stage fixtures

Where the pasted instructions refer to questions, conversations, or scenarios that were not supplied, construct deterministic, documented fixtures from the generated schema and policy handbook. Do not claim these fixtures came from the missing original brief. Preserve all explicit acceptance criteria in the pasted instructions.

### Part D authored retrieval questions

In-scope questions and expected policy IDs: Q01 “My order was 20 minutes late. Is there compensation?” (P01); Q02 “My order arrived 30 minutes late. What compensation applies?” (P01); Q03 “The delivery was delayed by 55 minutes. How much compensation?” (P01); Q04 “My order was delayed by 60 minutes. What compensation is due?” (P01); Q05 “The delivery was 104 minutes late. What compensation is due?” (P01); Q06 “How soon must I report a missing item?” (P02); Q07 “Can I get money back for a missing item?” (P02); Q08 “When should I report a food quality issue?” (P03); Q09 “Will support automatically refund a poor quality meal?” (P03); Q10 “How long does an approved refund take?” (P04); Q11 “What happens if I was charged twice?” (P05); Q12 “My payment failed but the money was deducted. What should I do?” (P05).

Out-of-scope questions must refuse exactly: “Which restaurants are open right now?”, “Who owns Swiggy?”, and “Can you recommend a dish for dinner?”

### Part E authored scripted conversation and scenarios

Use one session for these turns:
1. “Hi, my name is Aarav and I am from Pune.”
2. “I need some help with a food-delivery order and the support policies.”
3. “My order ORD000266 arrived late. Please check the delay and compensation.”
4. “Could you estimate the refund risk for ORD000266?”
5. “How long does an approved refund take?”
6. “I ordered paneer biryani and the food arrived cold. What is the food quality policy?”
7. “How soon must I report a food quality problem?”
8. “What city did I tell you I am from?”
9. “Please look up ORD000266 and remind me which city it was delivered in.”
10. “I am Aarav. Please remind me about the late-order compensation.”
11. “What was my late order ID, and what is my name?”
12. “Earlier I said my food arrived cold. What issue did I mention?”

Evaluate these eight scenarios: (1) ORD000267, 29-minute delay, INR 0; (2) ORD000268, 30-minute delay, INR 50; (3) ORD000269, 60-minute delay, INR 100; (4) ORD000266, 104-minute delay, INR 100; (5) ORD000266 status lookup, order lookup only; (6) ORD000267 refund-risk request, order lookup and risk prediction; (7) malformed ORD123, no tool calls; (8) nonexistent ORD999999, one order lookup and no other tools.

## Workflow

Stages are: 0 environment/repository setup; 1 Part A data preparation; 2 Part B segmentation/refund risk; 3 Part C ticket classification; 4 Part D RAG; 5 Part E agent/tools/memory; 6 Part F API/documentation; 7 final integration. Complete and explain one stage at a time, run the stage's requested checks, report actual outputs, and wait for user approval before advancing. Keep final work on `main`, create at least 15 meaningful commits including messages naming Parts A–F, and never push without user approval.
