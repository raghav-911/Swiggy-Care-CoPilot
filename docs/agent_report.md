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
| 1 | Hi, I am Aarav from Pune. | I can help with an order lookup or a question about the care policies. | none | 22 | False | none |
| 2 | My order ORD000266 was very late. | Order ORD000266 was delayed by 104 minutes. The P01 compensation is INR 100. I remember your name is Aarav. According to policy P01, When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]. | get_order_details, check_delay_compensation, search_policy | 103 | False | turn 1 (similarity 0.1524) |
| 3 | Will I get any compensation for it? | Order ORD000266 was delayed by 104 minutes. The P01 compensation is INR 100. I remember your name is Aarav. According to policy P01, When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]. | get_order_details, check_delay_compensation, search_policy | 82 | True | turn 2 (similarity 0.1132); turn 1 (similarity 0.0451) |
| 4 | Also what is the refund timeline for UPI? | I remember your name is Aarav. According to policy P02, Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]. | search_policy | 147 | True | turn 2 (similarity 0.2707); turn 3 (similarity 0.2178) |
| 5 | Can I use two promo codes next time? | I remember your name is Aarav. According to policy P08, Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]. | search_policy | 112 | True | turn 2 (similarity 0.2399); turn 3 (similarity 0.1533) |
| 6 | How do I change my registered mobile number? | I remember your name is Aarav. According to policy P09, The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]. | search_policy | 101 | True | turn 5 (similarity 0.2203); turn 2 (similarity 0.1347) |
| 7 | Do Gold members get free delivery? | I remember your name is Aarav. According to policy P11, Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]. | search_policy | 142 | True | turn 2 (similarity 0.1921); turn 3 (similarity 0.1879) |
| 8 | The app freezes on the cart page. | I remember your name is Aarav. According to policy P10, For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]. | search_policy | 148 | True | turn 2 (similarity 0.1882); turn 7 (similarity 0.1296) |
| 9 | What is the cancellation fee after the restaurant accepts? | I remember your name is Aarav. According to policy P07, An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]. | search_policy | 117 | True | turn 4 (similarity 0.3241); turn 7 (similarity 0.3065) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | I remember your name is Aarav. According to policy P06, Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]. | search_policy | 117 | True | turn 7 (similarity 0.4200); turn 9 (similarity 0.2303) |
| 11 | Remind me which order I complained about and what is my name? | Your last mentioned order ID is ORD000266; your name is Aarav. | none | 142 | True | turn 2 (similarity 0.4922); turn 3 (similarity 0.1880) |
| 12 | What did I ask earlier about changing my number? | You mentioned: How do I change my registered mobile number? (recalled from turn 6). | none | 103 | True | turn 6 (similarity 0.5552); turn 11 (similarity 0.3059) |

Turn 3 check: delay 104 minutes and compensation INR 100 are included in the answer: **yes**.
Turn 11 recovered ORD000266 and Aarav: **yes**; older buffer messages were dropped: **True**.
Turn 12 recalled turn 6: **yes** at similarity 0.555209.

## Eight scenario checks

| Scenario | Expected compensation (INR) | Actual compensation (INR) | Expected tools | Actual tools | Passed? |
|---|---:|---:|---|---|---|
| 104-minute delay | 100 | 100 | get_order_details, check_delay_compensation, search_policy | get_order_details, check_delay_compensation, search_policy | True |
| 58-minute delay | 50 | 50 | get_order_details, check_delay_compensation, search_policy | get_order_details, check_delay_compensation, search_policy | True |
| 30-minute delay | 50 | 50 | get_order_details, check_delay_compensation, search_policy | get_order_details, check_delay_compensation, search_policy | True |
| 29-minute delay | 0 | 0 | get_order_details, check_delay_compensation, search_policy | get_order_details, check_delay_compensation, search_policy | True |
| 8-minute status lookup | 0 | 0 | get_order_details, check_delay_compensation, search_policy | get_order_details, check_delay_compensation, search_policy | True |
| Unknown order ID | — | — | get_order_details | get_order_details | True |
| Malformed order ID | — | — | none | none | True |
| Card refund timeline | — | — | search_policy | search_policy | True |

## One agent versus multiple agents

A single agent is adequate because the project has a short, fixed tool set and one conversation state.
Explicit rules make order, compensation, risk, and policy tool selection easy to audit.
One memory object keeps customer facts and recalled turns consistent across the support flow.
A single loop avoids coordination overhead for this synthetic local workload.
Multiple agents could help if independent teams handled orders, policies, refunds, and fraud reviews.
An order specialist could send verified order facts and delay minutes to a policy specialist.
A policy specialist could return cited rules and an uncertainty score to a response planner.
A supervisor agent could compare the evidence, preserve the shared session ID, and decide when a human review is needed.
