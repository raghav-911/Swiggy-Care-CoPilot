# Swiggy Care Copilot — reconstructed project brief

> This brief was authored from the user's pasted project instructions because no original `PROJECT_BRIEF.md` or supplied generator was available. The generator and evaluation inputs in this repository are therefore project-authored synthetic fixtures, not copied from an external specification. The pasted instructions remain the source for the required stages, restrictions, and acceptance criteria.

## Objective and constraints

Build a reproducible, local Python application for synthetic food-delivery analytics, customer segmentation, refund-risk prediction, ticket classification, policy retrieval, a tool-using support agent with memory, and a FastAPI interface. Use CPU-compatible libraries, INR, `random_state=42` where required, a local sentence embedding model, and a deterministic `mock_llm`. Do not use paid APIs, API keys, cloud services, or real customer data. Never fabricate experimental results. Keep raw generated data in `data/raw/` and derived data in `data/processed/`.

## Part A data contract

`python src/generate_data.py` deterministically writes 4,000 unique synthetic orders plus one exact duplicate row, 1,200 synthetic ticket examples, and a policy handbook to `data/raw/`. The cleaned order table must contain exactly 4,000 rows. Order IDs follow `ORD` plus six digits. `order_date` is formatted `%Y-%m-%d`. Orders include IDs, customer demographics, city and tier, cuisine, payment mode, weather, item count, membership, order value in INR, delivery distance, promised and actual delivery minutes, restaurant rating, and refund label. The generator injects missing ages and ratings, skewed order values, and plausible late-delivery/refund relationships using seed 42.

The generated order columns are: `order_id`, `customer_id`, `order_date`, `city`, `city_tier`, `cuisine_category`, `payment_mode`, `weather`, `item_count`, `membership_level`, `customer_age`, `order_value_inr`, `delivery_distance_km`, `promised_delivery_min`, `actual_delivery_min`, `restaurant_rating`, and `refund_requested`. Ticket columns are `ticket_id`, `order_id`, `customer_id`, `ticket_text`, and `category`. About eight percent of ticket messages use one of two shared low-context phrases across categories to create realistic ambiguity for evaluation. The handbook contains policy sections P01 through P05, including P01 delay compensation: under 30 minutes gives INR 0; 30–59 minutes gives INR 50; 60 minutes or more gives INR 100.

Clean orders by removing exact duplicates (keep first), parsing the explicit date format, imputing restaurant ratings and ages with their medians, and adding the 1.5×IQR high-value indicator without removing outliers. Feature engineering adds month, day of week, weekend, delay, delay ratio, value per item, distance band, ordinal membership code (Basic < Silver < Gold), and one-hot encodings of city tier, cuisine, payment mode, and weather. Keep customer ID, order ID, and refund label; do not scale in Part A.

## Later stage fixtures

Where the pasted instructions refer to questions, conversations, or scenarios that were not supplied, construct deterministic, documented fixtures from the generated schema and policy handbook. Do not claim these fixtures came from the missing original brief. Preserve all explicit acceptance criteria in the pasted instructions.

## Workflow

Stages are: 0 environment/repository setup; 1 Part A data preparation; 2 Part B segmentation/refund risk; 3 Part C ticket classification; 4 Part D RAG; 5 Part E agent/tools/memory; 6 Part F API/documentation; 7 final integration. Complete and explain one stage at a time, run the stage's requested checks, report actual outputs, and wait for user approval before advancing. Keep final work on `main`, create at least 15 meaningful commits including messages naming Parts A–F, and never push without user approval.
