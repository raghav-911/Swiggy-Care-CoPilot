# Care agent, tools, and memory — Part E

## Tool-selection rules

1. Empty or whitespace-only messages are politely refused without calling tools.
2. A malformed `ORD` token is rejected before any order tool is called.
3. A well-formed order ID always calls `get_order_details` first; if it does not exist, the agent stops after that single lookup and politely refuses.
4. A lateness or compensation request calls `check_delay_compensation` regardless of ticket classifier category, then searches policy P01 for a citation.
5. A refund-risk request with a valid order ID also calls `predict_refund_risk`.
6. A policy question without an order ID calls `search_policy` and uses the Part D answer path.
7. Direct name, city, order-ID, and recalled-turn questions use conversation memory; stored key facts remain available after old buffer lines leave the prompt window.

## Scripted 12-turn conversation

| Turn | User message | Agent answer | Tools called | Buffer tokens | Older turns dropped? | Recalled turns |
|---:|---|---|---|---:|---|---|
| 1 | Hi, my name is Aarav and I am from Pune. | Your name is Aarav. | none | 16 | False | none |
| 2 | I need some help with a food-delivery order and the support policies. | I can help with an order lookup or a question about the care policies. | none | 44 | False | turn 1 (similarity 0.0333) |
| 3 | My order ORD000266 arrived late. Please check the delay and compensation. | Order ORD000266 was delayed by 104 minutes. The P01 compensation is INR 100. I remember your name is Aarav. According to policy P01, For verified delays of 60 minutes or more, compensation is INR 100. [P01]. | get_order_details, check_delay_compensation, search_policy | 93 | False | turn 2 (similarity 0.4386); turn 1 (similarity 0.2039) |
| 4 | Could you estimate refund risk for ORD000266? | The refund-risk probability is 0.5574; the risk flag is True at threshold 0.20. | get_order_details, predict_refund_risk | 115 | False | turn 3 (similarity 0.3186); turn 2 (similarity 0.1443) |
| 5 | How long does an approved refund take? | I remember your name is Aarav. According to policy P04, An approved refund may take 5 to 7 business days to process. [P04]. | search_policy | 147 | False | turn 4 (similarity 0.4095); turn 3 (similarity 0.2952) |
| 6 | I ordered paneer biryani and the food arrived cold. What is the food quality policy? | I remember your name is Aarav. According to policy P03, Report food quality concerns within 24 hours and include a description of the issue. [P03]. | search_policy | 145 | True | turn 2 (similarity 0.4561); turn 3 (similarity 0.2237) |
| 7 | How soon must I report a food quality problem? | I remember your name is Aarav. According to policy P03, Report food quality concerns within 24 hours and include a description of the issue. [P03]. | search_policy | 132 | True | turn 6 (similarity 0.5744); turn 2 (similarity 0.4559) |
| 8 | What city did I tell you I am from? | You told me you are from Pune. | none | 150 | True | turn 1 (similarity 0.2358); turn 3 (similarity 0.0885) |
| 9 | Please look up ORD000266 and remind me which city it was delivered in. | Order ORD000266 is listed in Mumbai with Card payment. Its delivery delay was 104 minutes. | get_order_details | 150 | True | turn 3 (similarity 0.4854); turn 8 (similarity 0.4076) |
| 10 | I am Aarav. Please remind me about the late-order compensation. | Order ORD000266 was delayed by 104 minutes. The P01 compensation is INR 100. I remember your name is Aarav. According to policy P01, For verified delays of 60 minutes or more, compensation is INR 100. [P01]. | get_order_details, check_delay_compensation, search_policy | 132 | True | turn 3 (similarity 0.6391); turn 2 (similarity 0.3761) |
| 11 | What was my late order ID, and what is my name? | Your last mentioned order ID is ORD000266; your name is Aarav. | none | 146 | True | turn 3 (similarity 0.5422); turn 10 (similarity 0.4391) |
| 12 | Earlier I said my food arrived cold. What issue did I mention? | You mentioned: I ordered paneer biryani and the food arrived cold. What is the food quality policy? (recalled from turn 6). | none | 145 | True | turn 6 (similarity 0.5942); turn 7 (similarity 0.5329) |

Turn 3 check: delay 104 minutes and compensation INR 100 are included in the answer: **yes**.
Turn 11 recovered ORD000266 and Aarav: **yes**; older buffer messages were dropped: **True**.
Turn 12 recalled turn 6: **yes** at similarity 0.594168.

## Eight scenario checks

| Scenario | Expected compensation (INR) | Actual compensation (INR) | Expected tools | Actual tools | Passed? |
|---|---:|---:|---|---|---|
| 29-minute delay | 0 | 0 | get_order_details, check_delay_compensation, search_policy | get_order_details, check_delay_compensation, search_policy | True |
| 30-minute delay | 50 | 50 | get_order_details, check_delay_compensation, search_policy | get_order_details, check_delay_compensation, search_policy | True |
| 60-minute delay | 100 | 100 | get_order_details, check_delay_compensation, search_policy | get_order_details, check_delay_compensation, search_policy | True |
| 104-minute delay | 100 | 100 | get_order_details, check_delay_compensation, search_policy | get_order_details, check_delay_compensation, search_policy | True |
| Order status lookup | — | — | get_order_details | get_order_details | True |
| Refund risk request | — | — | get_order_details, predict_refund_risk | get_order_details, predict_refund_risk | True |
| Malformed order ID | — | — | none | none | True |
| Unknown order ID | — | — | get_order_details | get_order_details | True |

## One agent versus multiple agents

A single agent is adequate because the project has a short, fixed tool set and one conversation state.
Explicit rules make order, compensation, risk, and policy tool selection easy to audit.
One memory object keeps customer facts and recalled turns consistent across the support flow.
A single loop avoids coordination overhead for this synthetic local workload.
Multiple agents could help if independent teams handled orders, policies, refunds, and fraud reviews.
An order specialist could send verified order facts and delay minutes to a policy specialist.
A policy specialist could return cited rules and an uncertainty score to a response planner.
A supervisor agent could compare the evidence, preserve the shared session ID, and decide when a human review is needed.
