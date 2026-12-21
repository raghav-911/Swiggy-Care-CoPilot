Submission Guidelines (read first)
Submission window: 8 December 2026 until the end of 23 December 2026. Work submitted after the window closes is not graded.
One submission for the whole project. Submit exactly one public GitHub repository link. There are no per-Part submissions.
One branch. All of your work must live on a single branch named main, and the link you submit must point to that exact branch (for example https://github.com/<your-username>/<repo-name>/tree/main). A link to any other branch, or a link that does not clearly resolve to the main branch, will not be graded. You may use feature branches while working, but they must be merged into main before you submit, and the graded state is whatever is on main.
Nothing outside the one link is graded. Do not place any other link (a deployed app, a hosted notebook, a shared sheet, a dashboard, a second repository, a cloud drive folder) in your README or reports for the grader to open. Any other link inside the submission will not be opened or graded. Work you do in other tools must be captured as text inside the repository (tables, pasted outputs, written logs).
Text only. No images, screenshots, PDFs, slide decks, presentations, video, or audio are required or accepted. Charts are optional exploration aids in a notebook and are never graded; every finding you are asked to report must be written in the Markdown reports as numbers, tables, or sentences.
Originality and integrity. The work must be your own. You may consult documentation. Do not copy another student's repository. Graders may re-run your code.
Everything must run for free. No paid service, API key, cloud account, or deployment is needed or allowed as the only way to complete any task. See "Free resources" below.
Do not hard-code secrets. The repository must contain no keys, tokens, or passwords.
Free resources (no paid service is required anywhere)
Dependency	How it stays free
Python libraries (pandas, NumPy, scikit-learn, XGBoost, PyTorch CPU build, sentence-transformers, FastAPI, an ASGI server such as uvicorn, joblib)	Free and open source; all run on a laptop CPU.
Sentence embedding model all-MiniLM-L6-v2	Free, keyless, downloaded once from the public Hugging Face model hub and then cached and run locally.
The "LLM" used in Parts D to F	You implement a deterministic mock LLM function (mock_llm) in plain Python. No LLM API, key, or account is needed. You may optionally try a real model on the side with your own free-tier account, but the repository, every report, and every acceptance criterion must work with the mock only, and nothing about a real LLM is graded.
Serving (Part F)	Runs only on localhost. Do not deploy to any cloud or hosting service.
Setup note (macOS): run brew install libomp before using XGBoost. On Intel Macs, PyTorch 2.2.2 is the latest build and needs numpy<2, transformers<5 and sentence-transformers<6; the generator output is identical either way.

Required repository layout
Create this structure (you may add files, but every file named here must exist at the stated path). The folder layout separates raw data, processed data, exploration, reusable code, and trained models.

<repo>/
├── README.md
├── requirements.txt
├── app.py                          # Part F
├── data/
│   ├── raw/                        # orders.csv, tickets.csv, policies.md (never edited by hand)
│   └── processed/                  # all derived files
├── notebooks/                      # optional exploration, not graded
├── src/
│   ├── generate_data.py            # the script given below, unchanged
│   ├── data.py                     # Part A
│   ├── features.py                 # Part A
│   ├── segments.py                 # Part B
│   ├── train.py                    # Part B
│   ├── predict.py                  # Parts B and F
│   ├── text.py                     # Part C
│   ├── rag.py                      # Part D
│   ├── llm.py                      # Part D (mock LLM and prompt builder)
│   ├── tools.py                    # Part E
│   ├── memory.py                   # Part E
│   └── agent.py                    # Part E
├── models/                         # serialized models and models/model_registry.md
├── prompts/
│   └── system_prompt.md            # Part D
└── docs/
    ├── data_audit.md               # Part A
    ├── eda_findings.md             # Part A
    ├── modelling_report.md         # Part B
    ├── text_report.md              # Part C
    ├── rag_report.md               # Part D
    ├── agent_report.md             # Part E
    └── api_log.md                  # Part F
requirements.txt must list every third-party package your code imports, each with a pinned version (package==x.y.z).

The data generator (save as src/generate_data.py, unchanged)
Run it from the repository root with python src/generate_data.py. It writes data/raw/orders.csv, data/raw/tickets.csv, and data/raw/policies.md. The seed is fixed.

"""Generate the synthetic Swiggy-style care dataset. Run:  python src/generate_data.py
Writes data/raw/orders.csv, data/raw/tickets.csv, data/raw/policies.md (seed fixed)."""
import os
import numpy as np
import pandas as pd

SEED = 2604
rng = np.random.default_rng(SEED)
OUT = os.path.join("data", "raw")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- customers
N_CUST = 1200
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai",
          "Jaipur", "Lucknow", "Indore", "Coimbatore"]
CITY_P = [0.18, 0.17, 0.15, 0.12, 0.08, 0.07, 0.08, 0.06, 0.05, 0.04]
METRO = set(CITIES[:6])

ctype = rng.choice(3, size=N_CUST, p=[0.35, 0.25, 0.40])
orders90 = np.where(ctype == 0, rng.normal(14, 3, N_CUST),
           np.where(ctype == 1, rng.normal(5, 1.5, N_CUST), rng.normal(2, 1, N_CUST)))
aov = np.where(ctype == 0, rng.normal(280, 40, N_CUST),
      np.where(ctype == 1, rng.normal(750, 90, N_CUST), rng.normal(320, 50, N_CUST)))
tenure = np.where(ctype == 0, rng.normal(700, 200, N_CUST),
         np.where(ctype == 1, rng.normal(500, 150, N_CUST), rng.normal(60, 30, N_CUST)))
cust = pd.DataFrame({
    "customer_id": [f"C{i:04d}" for i in range(1, N_CUST + 1)],
    "city": rng.choice(CITIES, size=N_CUST, p=CITY_P),
    "customer_age": rng.integers(18, 66, N_CUST).astype(float),
    "customer_tenure_days": np.clip(tenure, 3, 1500).round().astype(int),
    "orders_last_90d": np.clip(orders90, 1, None).round().astype(int),
    "avg_order_value_inr": np.clip(aov, 120, None).round(0).astype(int),
})
cust["membership_level"] = np.where(cust.orders_last_90d >= 12, "Gold",
                            np.where(cust.orders_last_90d >= 4, "Silver", "Basic"))
cust.loc[rng.random(N_CUST) < 0.05, "customer_age"] = np.nan   # missing ages

# ------------------------------------------------------------------- orders
N_ORD = 4000
w = (cust.orders_last_90d + 1).to_numpy(float)
idx = rng.choice(N_CUST, size=N_ORD, p=w / w.sum())
o = cust.iloc[idx].reset_index(drop=True).copy()
o.insert(0, "order_id", [f"ORD{i:06d}" for i in range(1, N_ORD + 1)])
start = pd.Timestamp("2026-01-01")
o["order_date"] = (start + pd.to_timedelta(rng.integers(0, 181, N_ORD), unit="D")).strftime("%d-%m-%Y")
o["order_hour"] = rng.choice(np.arange(10, 24), size=N_ORD,
                             p=np.array([2, 4, 6, 4, 3, 3, 3, 4, 6, 9, 10, 8, 5, 3], float) / 70)
o["city_tier"] = np.where(o.city.isin(METRO), "Metro", "Tier-2")
o["cuisine_category"] = rng.choice(["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
                                   size=N_ORD, p=[0.24, 0.16, 0.2, 0.2, 0.08, 0.12])
o["payment_mode"] = rng.choice(["UPI", "Card", "Cash on Delivery", "Wallet"], size=N_ORD, p=[0.55, 0.18, 0.17, 0.10])
o["weather"] = rng.choice(["Clear", "Rain"], size=N_ORD, p=[0.8, 0.2])
o["items_count"] = np.clip(rng.poisson(2.6, N_ORD) + 1, 1, 9)
o["order_value_inr"] = (o.avg_order_value_inr * np.exp(rng.normal(0, 0.25, N_ORD))).round(0).astype(int)
out_rows = rng.choice(N_ORD, size=8, replace=False)
o.loc[out_rows, "order_value_inr"] = rng.integers(4500, 9000, 8)          # injected outliers
o["delivery_distance_km"] = np.clip(rng.gamma(3.0, 1.4, N_ORD), 0.4, 14).round(1)
o["promised_eta_min"] = (20 + 4 * o.delivery_distance_km + rng.normal(0, 3, N_ORD)).round().astype(int)
peak = o.order_hour.between(19, 22).to_numpy()
delay = (rng.normal(4, 7, N_ORD) + 11 * peak + 9 * (o.weather == "Rain").to_numpy()
         + 7 * (o.city_tier == "Tier-2").to_numpy())
delay = delay + (rng.random(N_ORD) < 0.07) * rng.exponential(35, N_ORD)
o["actual_delivery_min"] = (o.promised_eta_min + np.clip(delay, -6, None)).round().astype(int)
rating = np.clip(rng.normal(4.1, 0.5, N_ORD), 2.5, 5.0).round(1)
o["restaurant_rating"] = rating
o.loc[rng.random(N_ORD) < 0.04, "restaurant_rating"] = np.nan                # missing ratings

d = (o.actual_delivery_min - o.promised_eta_min).clip(lower=0).to_numpy()
logit = (-3.45 + 0.065 * d - 0.9 * (rating - 4.1) + 0.35 * (o.items_count >= 5).to_numpy()
         + 0.25 * (o.payment_mode == "Wallet").to_numpy() - 0.015 * np.minimum(o.customer_tenure_days, 400) / 40)
p = 1 / (1 + np.exp(-logit))
o["refund_requested"] = (rng.random(N_ORD) < p).astype(int)

cols = ["order_id", "customer_id", "order_date", "order_hour", "city", "city_tier", "cuisine_category",
        "membership_level", "payment_mode", "weather", "items_count", "order_value_inr",
        "delivery_distance_km", "promised_eta_min", "actual_delivery_min", "restaurant_rating",
        "customer_age", "customer_tenure_days", "orders_last_90d", "avg_order_value_inr", "refund_requested"]
o = o[cols]
dups = o.sample(80, random_state=SEED)                                       # 80 exact duplicate rows
o = pd.concat([o, dups]).sample(frac=1, random_state=SEED).reset_index(drop=True)
o.to_csv(os.path.join(OUT, "orders.csv"), index=False)

# ------------------------------------------------------------------ tickets
CATS = {
 "late_delivery": [
  "my order is very late, it was supposed to arrive {m} minutes ago",
  "food still has not reached me after waiting so long",
  "the delivery partner is taking forever and the tracker is stuck",
  "order delayed by almost an hour, nobody is updating me",
  "I have been waiting since {m} minutes beyond the promised time",
  "delivery time showed 30 minutes but it has already been much longer",
  "rider keeps circling and my order has not arrived yet",
  "why is my dinner so delayed, the eta keeps increasing"],
 "wrong_or_missing_item": [
  "one item is missing from my bag, I ordered {i} but it was not there",
  "you sent the wrong dish, I asked for {i} and received something else",
  "my {i} was not in the package at all",
  "received a different order, half of the items are not mine",
  "the {i} I paid for is missing in the delivery",
  "they packed the wrong item and forgot the extra side",
  "incomplete order delivered, the {i} is absent",
  "got paneer instead of chicken, wrong item delivered"],
 "payment_failure": [
  "money got debited from my account but the order was not confirmed",
  "payment failed twice and the amount was still deducted",
  "upi transaction stuck, the order shows unpaid but my bank charged me",
  "card was charged and the app says payment pending",
  "double payment taken for a single order",
  "transaction declined error but balance reduced",
  "the wallet payment did not go through yet money is gone",
  "paid {a} rupees online and no order was placed"],
 "refund_status": [
  "where is my refund, it has been {d} days since the cancellation",
  "I was promised a refund but nothing has come back to my account",
  "refund still not credited, please check the status",
  "cancelled my order last week and the money has not returned",
  "how many more days will the refund take to reflect",
  "waiting for my money back from a cancelled order",
  "refund shows processed but I have not received it in my bank",
  "please share the refund reference, amount not received"],
 "food_quality": [
  "the food was cold and tasted stale when it arrived",
  "found a hair in my {i}, this is unhygienic",
  "the {i} was spilled everywhere and the packing was leaking",
  "food quality was terrible, soggy and undercooked",
  "the biryani smelled bad and the rice was not fresh",
  "portion size was tiny and the taste was awful",
  "the {i} was burnt and inedible",
  "quality is bad, vegetables were rotten in the curry"],
 "app_or_account": [
  "the app crashes every time I open the cart",
  "cannot log in, the otp never arrives on my phone",
  "I want to change my registered mobile number",
  "the app keeps freezing on the payment page",
  "my account got locked after a password reset attempt",
  "kyc verification is stuck and I cannot continue",
  "the promo code field does not load and the screen goes blank",
  "unable to update my delivery address in the application"],
}
ITEMS = ["raita", "butter naan", "veg biryani", "masala dosa", "gulab jamun", "fried rice", "paneer tikka", "cold coffee"]
NOISE = ["thanks", "please help", "this is urgent", "very disappointed", "need a quick solution", "kindly resolve"]
cat_names = list(CATS)
rows = []
tid = 1
for c in cat_names:
    for _ in range(150):
        t = CATS[c][rng.integers(len(CATS[c]))].format(
            m=int(rng.integers(20, 90)), i=ITEMS[rng.integers(len(ITEMS))],
            a=int(rng.integers(150, 900)), d=int(rng.integers(3, 12)))
        if rng.random() < 0.25:                                              # cross-category distractor clause
            oc = cat_names[rng.integers(len(cat_names))]
            if oc != c:
                t += ", also " + CATS[oc][rng.integers(len(CATS[oc]))].split(",")[0].format(
                    m=30, i="item", a=300, d=5)
        if rng.random() < 0.5:
            t += ", " + NOISE[rng.integers(len(NOISE))]
        r = rng.random()
        if r < 0.10:
            t = t.upper()
        elif r < 0.22:
            t = t.capitalize() + "!!!"
        if rng.random() < 0.10:
            t += " order #ORD%06d" % int(rng.integers(1, N_ORD + 1))
        if rng.random() < 0.05:
            t += " https://help.example.com/t/%d" % int(rng.integers(1000, 9999))
        if rng.random() < 0.05:
            t += " @support #worstservice"
        rows.append((f"T{tid:04d}", f"ORD{int(rng.integers(1, N_ORD + 1)):06d}", t, c))
        tid += 1
tk = pd.DataFrame(rows, columns=["ticket_id", "order_id", "ticket_text", "category"])
tk = tk.sample(frac=1, random_state=SEED).reset_index(drop=True)
tk.to_csv(os.path.join(OUT, "tickets.csv"), index=False)

# ----------------------------------------------------------------- policies
POLICIES = """# Care Policy Handbook

## P01 - Late Delivery Compensation
When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.

## P02 - Refund Timelines
Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers.

## P04 - Food Quality Complaints
Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review.

## P05 - Failed Payments with Amount Deducted
If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.

## P06 - Cash on Delivery Rules
Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.

## P07 - Order Cancellation
An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.

## P08 - Promo Codes and Discounts
Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.

## P09 - Account and Mobile Number Changes
The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.

## P10 - App Problems
For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number.

## P11 - Gold Membership Benefits
Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days.

## P12 - Escalation
A ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection.
"""
with open(os.path.join(OUT, "policies.md"), "w", encoding="utf-8") as f:
    f.write(POLICIES)
print("orders", o.shape, "tickets", tk.shape)
What the generator produces (reference run on Python 3 with NumPy 2.5.5 and pandas 3.1.1). The synthetic orders are not guaranteed to obey the policy handbook (for example, one injected outlier is a Cash on Delivery order above the handbook's cap).

File	Content
orders.csv	4,080 rows and 21 columns. 80 rows are exact duplicates of other rows, so there are 4,000 unique orders and 1,048 distinct customers. restaurant_rating has 169 missing cells and customer_age has 195 missing cells in the raw file (165 and 189 after duplicates are removed). Eight order_value_inr values between 4,500 and 9,000 are injected outliers. The target column is refund_requested (1 = the customer asked for a refund): 427 of the 4,000 unique orders (10.675 percent) are 1. order_date is a text column in DD-MM-YYYY form.
tickets.csv	900 rows, 150 for each of six categories: late_delivery, wrong_or_missing_item, payment_failure, refund_status, food_quality, app_or_account. Texts contain mixed case, punctuation, a few web addresses, mentions, and hashtags, and about a quarter contain a second, distracting complaint.
policies.md	A handbook of 12 policies headed ## P01 to ## P12.
If a different library version makes your counts differ slightly from the table, record your Python, NumPy and pandas versions and your actual counts in README.md and docs/data_audit.md, and use your own committed files consistently. The brief's agent scenarios in Part E quote the promised and actual delivery times of the named orders so you can confirm you are working with the same rows.

Commit the generated raw files. Never edit anything under data/raw/ by hand or by code after generation; all cleaning writes new files into data/processed/.

Working rules that apply to every Part
Reusable code lives in src/. Notebooks are optional. Each function you are asked for must be importable (for example from src.data import clean_orders).
Fixed seed and split. Wherever a random split or random model behaviour is needed, use random_state=42. Wherever the brief says "the test set", it means the 20 percent stratified hold-out created in Part B task 2 (for orders) or Part C task 4 (for tickets); never tune or choose anything using a test set. The two exceptions are the decision-threshold table in Part B task 6 and the routing-classifier choice in Part C task 6, both explicitly made on the test set with that limitation stated.
Commit as you go on main. Commit after finishing each task with a descriptive message. The history must show work across the whole window and cover every Part (see Part A).
Money is stated in INR everywhere in code, data, and reports.
Every report is a Markdown file in docs/ whose numbers come from your own code run. Paste the real output; do not paraphrase numbers from memory.
Part A: Repository foundation, data audit, cleaning and feature engineering (18 marks)
This Part builds the skeleton and the clean, feature-rich order table that Parts B, E and F all consume. The functions you write here (clean_orders, build_features) are imported by the model training code in Part B, the agent tools in Part E, and the API in Part F.

Tasks

Create the repository with the layout above, a requirements.txt (pinned versions), and a README.md containing at least these headings: Overview, Setup, How to reproduce (the ordered commands that regenerate every file), Repository layout, Versions used. Save the generator as src/generate_data.py exactly as given, run it, and commit data/raw/.
Initialise Git, work on main, and make commits as you finish each task. By submission the history on main must contain at least 15 commits with descriptive messages (not "update" or "changes"), and at least one commit message that names each of Parts A to F.
In src/data.py, write read_orders(path) and read_tickets(path) (both return DataFrames) and a function audit_orders(df) that returns the shape, the data type of every column, the count of missing values per column, the number of fully duplicated rows, and df.describe() for the numeric columns. Run it on the raw orders and write the results into docs/data_audit.md as Markdown tables.
Explore the data and write docs/eda_findings.md containing, as numbers and short sentences: (a) the five-number summary (minimum, Q1, median, Q3, maximum) of order_value_inr, delivery_distance_km, actual_delivery_min and restaurant_rating, and which of the four is most skewed with a one-sentence reason; (b) for each of those four columns, the number of outliers by the 1.5 x IQR rule, using the lower fence Q1 - 1.5*IQR and the upper fence Q3 + 1.5*IQR; (c) the correlation of each numeric column with refund_requested, sorted by absolute value; (d) the refund rate (percent of orders with refund_requested = 1) by city_tier, by payment_mode, and by weather, using group-by aggregation.
In src/data.py, write clean_orders(df) that: removes exact duplicate rows keeping the first occurrence; converts order_date to a real datetime using an explicit format; fills missing restaurant_rating and customer_age with a value you choose and justify in docs/data_audit.md (state the statistic used and why it suits that column); and adds a boolean column is_high_value_order that marks outliers of order_value_inr by the IQR rule instead of deleting them (state in the audit why deleting them would be wrong or right here). The IQR rule flags about 10 percent of orders (about 410), far more than the 8 injected extreme values; that is expected, so flag them and do not delete them. It must return a DataFrame with 4,000 rows, no missing values, and no duplicate order_id. Save it to data/processed/orders_clean.csv.
In src/features.py, write build_features(df) that takes the cleaned orders and returns a new DataFrame containing all of the following, and save it to data/processed/orders_features.csv:
Date-time features from order_date: order_month, order_dayofweek, is_weekend.
Derived features: delay_min (actual_delivery_min - promised_eta_min), delay_ratio (delay_min / promised_eta_min), value_per_item (order_value_inr / items_count).
A binned feature distance_band made with manually chosen bin edges and labels covering the full range of delivery_distance_km (state the edges in the audit; every row must land in a band).
An ordinal encoding membership_level_code that preserves the order Basic < Silver < Gold (an explicit mapping you define; in docs/data_audit.md explain in two sentences why an alphabetical integer encoding would be wrong for this column).
One-hot columns for the nominal columns city_tier, cuisine_category, payment_mode and weather.
The original customer_id, order_id and refund_requested columns retained for later joins and for the target. Scaling is done later inside modelling (Part B), so do not scale in this function; explain in docs/data_audit.md why that choice keeps the test set honest (the cleaning and segmentation statistics in Parts A and B are computed on all rows by design; name this as a known simplification).
Acceptance criteria (your submission is complete when...)

The repository has every path in the layout; requirements.txt has pinned versions; README.md has all five headings and the reproduction commands are in the correct order.
data/raw/ is exactly what the generator writes (graders may re-run the script and compare), and no processed or edited file sits in data/raw/.
git log on main shows at least 15 commits with descriptive messages, and each of Parts A to F is named in at least one commit message.
docs/data_audit.md reports the raw shape, the 80 duplicates, and the per-column missing counts that match your committed raw file, and explains each cleaning choice in words.
docs/eda_findings.md contains all four items (a) to (d) with numbers that match what your code computes on the committed data.
clean_orders returns exactly 4,000 rows with zero missing values and unique order_id; build_features returns every listed column; distance_band has no missing values; membership_level_code follows Basic < Silver < Gold.
Part B: Customer segments and the refund-risk model (22 marks)
Using the feature table from Part A, this Part groups customers into segments, then trains, tunes, checks and versions a model that predicts refund_requested. The saved model is loaded by the agent tool in Part E and by the API endpoint in Part F, and the chosen decision threshold and fairness findings feed the model card in Part F.

Tasks

Segments (src/segments.py). Build a customer-level table with one row per customer_id (1,048 rows) holding orders_last_90d, avg_order_value_inr and customer_tenure_days. Standardise these three columns, run K-Means for every K from 2 to 6 (random_state=42), and record the inertia and the silhouette score for each K in docs/modelling_report.md. Choose K using both measures and justify your choice in two to four sentences. Fit the final model, attach a segment column to the order-level feature table by joining on customer_id, and write a profile table with, per segment, the number of customers, the mean of the three columns, and the order-level refund rate. Save the joined table to data/processed/orders_model.csv, the customer-to-segment mapping (customer_id, segment) to data/processed/customer_segments.csv, and the fitted scaler and K-Means model to models/segmenter.pkl, so that a single new order can be assigned its segment later by looking up its customer_id. Give each segment a short business name based on its profile.
Split. In src/train.py, split orders_model.csv into 80 percent train and 20 percent test using random_state=42, stratified on refund_requested so the 10.675 percent refund rate is preserved in both parts. Report the class counts of both parts. One-hot encode segment for modelling.
Baselines and the right metric. Report the accuracy of a model that always predicts "no refund" on the test set, and explain in two sentences why accuracy is a poor measure here. Then train a logistic regression on standardised features (the scaler is fitted on the training part only) and report its confusion matrix (as a Markdown table), precision, recall, F1 and ROC AUC on the test set.
Ensembles and cross-validation. Train a random forest (with oob_score=True) and an XGBoost classifier. For all three models (logistic regression, random forest, XGBoost) report in one Markdown table the test-set precision, recall, F1 and ROC AUC, and the mean and standard deviation of ROC AUC across 5-fold stratified cross-validation on the training part. State, for each model, whether the gap between its training score and its cross-validated score suggests overfitting, and by how much.
Tuning. Tune the random forest with GridSearchCV over at least two hyperparameters with at least three values each, and the XGBoost classifier with RandomizedSearchCV using a fixed n_iter. Both use 5-fold cross-validation on the training part and one scoring metric that you choose and justify for this imbalanced problem. Report: the number of combinations the grid evaluates versus the number the randomized search evaluates, the best_params_ of each, the cross-validated score of each, and the test-set metrics of each tuned model, obtained from best_estimator_. Pick the champion model by cross-validated score (not by test score) and say so.
Decision threshold with a cost. For the champion, take its predicted probabilities on the test set and, for thresholds 0.2, 0.3, 0.4 and 0.5, report the confusion counts, precision, recall and F1. Using the cost model "each false positive costs INR 15 (a proactive check on an order that would not have been refunded) and each false negative costs INR 120 (a refund that was not prevented)", compute the total test-set cost at each threshold, pick the cheapest threshold, and record it as RISK_THRESHOLD in src/predict.py.
Regularization and interpretation. Fit logistic regression once with L2 and once with L1 regularization (same data, comparable strength; L1 needs a solver that supports it, such as liblinear or saga, because the default lbfgs raises an error; note the solver you used in the report) and report how many coefficients are exactly zero in each and which features L1 removes. Report the random forest's out-of-bag score and its ten most important features (name and importance, as a table), and state in two sentences whether the top features make business sense. Because impurity importance can rank pure-noise columns highly, also report permutation importance on the test set with scoring="roc_auc" (accuracy barely moves on this imbalanced target, so the default scorer is uninformative) for the same ten features (for reporting only; nothing is chosen from it) and say which of them carry no real signal.
Fairness check. On the test set, using the champion at RISK_THRESHOLD, report for the groups Metro and Tier-2 of city_tier: the share of orders predicted as risky (demographic parity), and the recall and precision (equalized odds). Report the absolute gap for each, state whether you consider each gap acceptable, and state one concrete mitigation you would try if it were not. State each group's test sample size and positive count, and treat the gaps as indicative only (Tier-2 has only about 18 positive test orders).
Versioning. Save the best untuned baseline as models/model_v1.pkl and the champion as models/model_v2.pkl using joblib, and write models/model_registry.md with one row per version: file name, training data file, model type, key hyperparameters, test ROC AUC and F1, and date. In src/predict.py provide load_model(version) that loads either file, and predict_one(order_dict) and predict_batch(input_csv, output_csv) (specified in Part F task 3). predict_one takes the columns of a cleaned order (everything except refund_requested, including customer_id), builds the features with the Part A functions, looks up the segment from customer_segments.csv, and returns the risk probability.
Acceptance criteria

docs/modelling_report.md contains the inertia/silhouette table for K=2 to 6, the segment profile table, the split counts, the always-no-refund accuracy, the confusion matrix and metrics of all models, the cross-validation table, the tuning summary, the threshold-cost table, the L1/L2 comparison, the impurity and permutation feature-importance tables, and the fairness table; every number matches what the code in src/ prints when run.
The 5-fold stratified cross-validation is used where required, the modelling scaler is never fitted on test data, and no choice (model, hyperparameters, threshold) is made by looking at test metrics other than the final reporting of the threshold-cost table, which is stated as a decision made on the test set with that limitation acknowledged in one sentence.
Two serialized models exist, load_model("v1") and load_model("v2") both load them, and RISK_THRESHOLD equals the cheapest threshold in the cost table.
The registry file lists both versions with real metrics from the report.
Part C: Ticket text classification (16 marks)
Using data/raw/tickets.csv, this Part builds the text pipeline and two ticket classifiers. The cleaning function and the chosen classifier are called by the agent in Part E (to route each incoming message) and by the /triage endpoint in Part F, and the sentence-embedding code is reused in Parts D and E.

Tasks

Text cleaning (src/text.py). Write clean_text(s) that, in this order: lowercases; removes web addresses, user mentions, hashtags and order references like order #ORD000123 using regular expressions; removes punctuation and digits; and tokenises into words. Write preprocess(s) that additionally removes stop words and then applies either stemming or lemmatization (your choice, any free library; scikit-learn's built-in English stop-word list or NLTK are both free options). In docs/text_report.md show five original tickets next to their cleaned form, and give three words from this corpus where your chosen technique gives a different result than the other technique would, naming the one you chose and why it suits a care-routing task.
Bag of Words and TF-IDF. Build a Bag-of-Words matrix and a TF-IDF matrix over the preprocessed tickets. Report the vocabulary size, each matrix shape, and the percentage of zero cells in each. Write your own function tfidf_manual(corpus, doc_index, term) that computes term frequency as (count of the term in the document) / (total terms in the document) and inverse document frequency as log(total documents / documents containing the term), and returns their product. For one ticket of your choice and the term refund (or another term from that ticket if it has none), show the arithmetic step by step and the result, and list the five highest-scoring terms of that ticket under your function.
Class balance. Report the count of tickets per category.
Classifier 1: TF-IDF + logistic regression. Split tickets 80/20 with random_state=42, stratified on category. Train a logistic regression on TF-IDF features (vectoriser fitted on training tickets only). Report the per-class precision, recall and F1, the macro-F1, and the full 6 x 6 confusion matrix as a Markdown table. Save the fitted pipeline to models/ticket_tfidf_v1.pkl.
Classifier 2: sentence embeddings + a PyTorch network. Encode the (lightly cleaned, not stemmed) tickets with the all-MiniLM-L6-v2 model and assert in code that the embedding matrix has 384 columns. Using the same split, train a small neural network in PyTorch with: at least two nn.Linear layers with a ReLU between them, nn.CrossEntropyLoss applied to raw logits and integer class indices, an optimiser of your choice (state the learning rate), at least 100 epochs, the five-step loop (clear gradients, forward pass, loss, backward pass, parameter update) in that order, and at least one regularization technique from dropout, batch normalization, or weight decay (state which and why). Record the training loss every 10 epochs in a table, evaluate on the test set in evaluation mode, and report the same per-class metrics, macro-F1 and 6 x 6 confusion matrix. Save the network weights to models/ticket_mlp_v1.pt.
Compare and analyse. In one table compare the two classifiers' macro-F1 and their per-class F1. List at least five distinct test tickets that your classifiers got wrong, starting with your better classifier's errors and adding the other classifier's if it made fewer than five, and say which classifier made each (ticket text, true category, predicted category) and, for each, give a likely cause using ideas such as ambiguity, a second distracting complaint, or vocabulary overlap. State which classifier you choose for routing in Parts E and F and why. Implement classify_ticket(text) in src/text.py returning (category, confidence) using the chosen classifier.
Acceptance criteria

clean_text produces output with no web address, mention, hashtag, order reference, punctuation or digit on all 900 tickets (graders may test it).
tfidf_manual follows the stated formulas; the step-by-step arithmetic in the report matches the function's output to at least four decimal places.
Classifier 1 reaches a test macro-F1 of at least 0.85, and the confusion matrix rows sum to the true class counts of the test set (30 per class).
Classifier 2 meets every listed training-setup requirement, the loss table shows 10 or more recorded points, and the test-set evaluation uses evaluation mode with no gradient updates; no minimum score is required, but the report explains in two sentences what the loss values and the train-versus-test behaviour say about overfitting.
The error analysis lists at least five distinct wrong predictions with a cause each; classify_ticket("my order has not arrived and it is late") returns the late_delivery category.
Part D: Policy retrieval and grounded answers (RAG) (16 marks)
This Part makes the system answer care-policy questions from data/raw/policies.md instead of from guesswork. The retrieval function and the prompt builder are used by the agent in Part E (as its search_policy tool) and by the /ask endpoint in Part F. It also reuses the embedding setup from Part C.

Tasks

Chunking (src/rag.py). Write two chunkers: (a) a section chunker that makes one chunk per policy section (P01 to P12, keeping the policy ID with the chunk), and (b) a fixed-size chunker that cuts the whole handbook text into chunks of 200 characters. In docs/rag_report.md report the number of chunks from each, and show three chunks from the fixed-size chunker that begin or end in the middle of a word or sentence, explaining what that does to meaning.

Embeddings and similarity. Embed the chunks of both chunkers with all-MiniLM-L6-v2 and assert the matrices have 384 columns. Implement cosine_sim(a, b) yourself using the dot product and the vector magnitudes, and verify in code that it matches sklearn.metrics.pairwise.cosine_similarity to within 1e-6 on at least 20 vector pairs; report the largest absolute difference.

Store and retrieve. Persist the section-chunk store to data/processed/ as plain files in which every entry has a chunk ID, the original text, and its vector. Implement retrieve(query, k=3, store=...) that embeds the query with the same model, scores every chunk by cosine similarity, and returns the top k chunk IDs, texts and scores in descending order. No vector-database library is required.

Evaluate retrieval. The table below gives 12 labelled in-scope questions. For each chunker, report hit@1 (the correct policy is the top result) and hit@3 (the correct policy is among the top three; for fixed-size chunks, a chunk counts as correct if it overlaps the text of the correct policy section), as counts out of 12 and percentages. Also implement a keyword baseline that scores a chunk by the number of query words it contains (after lowercasing and removing stop words) and report its hit@1 and hit@3 the same way. Show every question with the top-1 result of each method in a table. For every question where the keyword baseline fails and semantic retrieval succeeds, say in one phrase what vocabulary gap caused the failure; for every question where semantic retrieval fails, state a likely reason.

#	Question	Correct policy
1	My food reached after an hour, do I get anything for the wait?	P01
2	How long until the money is back in my bank account after cancelling?	P02
3	They forgot to include my raita	P03
4	The biryani was stone cold and soggy when it arrived	P04
5	Amount debited from my UPI but the order did not go through	P05
6	Can I pay by cash for a 3000 rupee order?	P06
7	I changed my mind right after placing the order, any charge?	P07
8	Can I use two coupons together?	P08
9	I got a new SIM and need to update my registered number	P09
10	The app freezes whenever I open the cart	P10
11	Do Gold members pay delivery fee on small orders?	P11
12	Nobody solved my issue for three days, who do I talk to?	P12
Prompt and mock LLM (src/llm.py, prompts/system_prompt.md). Write build_prompt(query, chunks, history) that returns one string with these labelled sections: Goal, Context (the retrieved chunks, each prefixed with its source tag: policy ID, or [MEMORY] per Part E), Constraint (answer only from the context, cite the policy ID, say so plainly when the context does not contain the answer, and keep the answer under 80 words), Format (the exact output layout), and Example (at least two worked examples: one that answers with a citation, one that refuses because no policy applies). Save the static part of that prompt as prompts/system_prompt.md. Write mock_llm(prompt) as a deterministic function that parses the Context section of the prompt it is given and returns an answer built only from the first context chunk, ending with that chunk's source tag in square brackets: its policy ID (for example [P05]) for a policy chunk, or [MEMORY] for a key-facts or recalled-turn chunk that the agent places first (Part E); it returns exactly No policy found for this question. when the prompt marks the context as insufficient. Write answer(query) that retrieves the top chunks, decides whether the context is sufficient using a minimum top-1 cosine score MIN_SCORE that you choose from evidence, builds the prompt, and calls mock_llm.

Hallucination check. Run answer on the 12 in-scope questions and on these three out-of-scope questions: "What is the capital of Australia?", "Recommend a good laptop under 60000 rupees", "How do I invest in mutual funds?". Report the top-1 score for all 15 queries, the value of MIN_SCORE and the evidence that led to it, how many of the 12 return the correct policy ID, and how many of the 3 are correctly refused.

RAG versus fine-tuning. Write 6 to 10 lines in docs/rag_report.md explaining why retrieval, rather than retraining a model, suits a care policy handbook that changes often (policy thresholds such as the 30-minute and 60-minute delay limits can change), and name one task in this project where a trained model (Part B or Part C) is the better tool than retrieval, with the reason.

Acceptance criteria

Both chunkers work; the section chunker returns exactly 12 chunks, each carrying its policy ID; the fixed-size chunker's chunk count is reported and the three mid-word examples are real.
cosine_sim matches the library function to within 1e-6 and the report shows the largest difference.
retrieve returns results sorted by descending score, and the evaluation table is complete for all 12 questions and three methods, with correct hit counts.
build_prompt output contains all five labelled sections, the context with policy IDs, and two worked examples; mock_llm is deterministic (same prompt, same output) and never calls any network service.
The three out-of-scope questions are all answered with exactly No policy found for this question., using a single MIN_SCORE that is also applied to the 12 in-scope questions, and the report states how many in-scope questions that threshold wrongly refuses (zero is not required but must be reported honestly).
Part E: Care agent with tools and memory (18 marks)
This Part joins everything into an agent: it reads a customer message, classifies it (Part C), decides which tools to call, uses the order table (Part A), the refund-risk model (Part B) and policy retrieval (Part D), remembers the conversation, and answers through the mock LLM. The /ask endpoint in Part F exposes this agent.

Tasks

Tools (src/tools.py). Implement four plain Python functions with docstrings, each returning a dictionary:

get_order_details(order_id): looks the order up in data/processed/orders_clean.csv and returns its order ID, city, payment mode, promised and actual delivery minutes, delay_min, order value, and membership level; returns {"error": ...} when the ID is malformed (it must match ORD followed by exactly six digits) or not found.
check_delay_compensation(order_id): applies policy P01 exactly (delay of 30 minutes or more: INR 50; delay of 60 minutes or more: INR 100; otherwise INR 0) and returns the delay, the INR amount and the policy ID.
predict_refund_risk(order_id): builds the order's features with your Part A functions, loads models/model_v2.pkl, and returns the risk probability and whether it is at or above RISK_THRESHOLD.
search_policy(query): calls the Part D retrieval and returns the top-3 results.
The agent loop (src/agent.py). Write run_agent(message, session) that performs the four stages in order and returns a dictionary with the final answer and a trace:

Perceive: build an input dictionary with the raw text, any order ID found by a regular expression, and the ticket category from classify_ticket.
Reason: validate before acting (the order ID, if present, must be well-formed; the message must not be empty), then choose tools by an explicit rule table that you document in docs/agent_report.md: for example late_delivery with an order ID uses get_order_details and check_delay_compensation; any message that asks a policy question uses search_policy; any message with a valid order ID may also use predict_refund_risk. The class label only picks the policy-question path: any well-formed order ID in the message (or a remembered one when the message concerns lateness or compensation) must trigger get_order_details and check_delay_compensation regardless of class, and the example rules above are not exhaustive. Record the reasoning as a short "Thought" string.
Act: call the chosen tools.
Observe: collect the tool results and feed them to mock_llm through build_prompt (include tool results in the Context section) to produce the answer. For memory questions, put the key facts or the recalled turn as the first Context chunk, tagged [MEMORY]. Each trace entry must have the keys thought, action, action_input, observation (the Thought, Action, Observation pattern).
Validation behaviour. The agent must answer politely and refuse in three cases. A malformed order ID (for example ORD00026) or an empty or whitespace-only message is refused with no tool called. A well-formed order ID that is not found (for example ORD999999) calls get_order_details exactly once, which returns the not-found error, and must call no other tool before the polite refusal. Show all three in the report.

Memory (src/memory.py). Implement a Memory class with three parts:

Conversation buffer: a list of dictionaries with keys role (user or AI) and text, holding every turn.
Key facts: a dictionary updated each turn with the customer's name (when they say "I am " or "My name is "), city (when they say "from "), and the last order ID mentioned; all reads use the dictionary .get() method with a default so a missing fact never raises an error.
Vector memory: each user turn is embedded with the same sentence-embedding model and stored with its turn number; recall(query, k=2) returns the k most similar past turns by cosine similarity. Add a context-window guard: define MAX_CONTEXT_TOKENS = 150, approximating tokens as the number of whitespace-separated words, and have history_for_prompt() return the most recent turns that fit within that limit (older turns are dropped from the buffer view, but never deleted from the vector memory or key facts). run_agent must include in the prompt: the key facts, the buffer view, and the recalled turns.
Scripted session. Run this 12-turn conversation, in this order, in one session, and paste the full transcript (user text, answer, tools called, buffer size in tokens, whether older turns were dropped from the buffer view, and any recalled turns) into docs/agent_report.md:

Hi, I am Aarav from Pune.
My order ORD000266 was very late.
Will I get any compensation for it?
Also what is the refund timeline for UPI?
Can I use two promo codes next time?
How do I change my registered mobile number?
Do Gold members get free delivery?
The app freezes on the cart page.
What is the cancellation fee after the restaurant accepts?
Is Cash on Delivery allowed for a 2500 rupee order?
Remind me which order I complained about and what is my name?
What did I ask earlier about changing my number?
Turn 3 contains no order ID and must still be answered correctly from the remembered order; turn 11 must be answered from the key facts after the older turns have been dropped from the buffer view; turn 12 must be answered using vector-memory recall of turn 6 (state the recalled turn number and similarity score).

Scenario evaluation. Run the agent on these eight single-message scenarios (fresh session each) and report, in a table, the tools called, the compensation amount where relevant, and whether the result matches the expected value:

#	Message	Expected
1	ORD000266 was delivered so late, what do I get? (promised 30, actual 134 minutes)	delay 104, INR 100, policy P01
2	Order ORD000047 arrived late (promised 41, actual 99)	delay 58, INR 50, policy P01
3	ORD000009 reached after a long wait (promised 37, actual 67)	delay 30, INR 50, policy P01
4	ORD000001 was a bit late (promised 31, actual 60)	delay 29, INR 0
5	ORD000002 was fine, just checking the status (promised 29, actual 37)	delay 8, INR 0
6	ORD999999 never reached me	order not found: only get_order_details called (returns the not-found error), then a polite refusal
7	Where is ORD00026?	malformed ID rejected, no tool called at all
8	How long does a card refund take?	no order ID, search_policy used, policy P02 cited
Single agent or several. Write 6 to 10 lines in docs/agent_report.md explaining why you built a single agent here and under what conditions you would split it into several agents; if you split it, name the agents, what each is responsible for, and what information is handed from one to the next.
Acceptance criteria

All four tools exist with docstrings and the stated return keys; malformed and missing IDs return an error key instead of raising.
run_agent returns an answer and a trace whose every entry has thought, action, action_input and observation; the rule table is documented and matches the code's behaviour.
The three invalid-input cases are refused politely as shown in the report: malformed ID and empty message with no tool call, unknown ID with only the one get_order_details call.
The transcript covers all 12 turns; the buffer view never exceeds 150 approximated tokens; the transcript shows older turns dropped by turn 11. Turn 3's answer states a delay of 104 minutes and INR 100 for order ORD000266; turn 11's answer names ORD000266 and Aarav; turn 12's answer refers to the registered mobile number question from turn 6 and names turn 6 as the recalled turn; the report names the memory component that supplied each.
Scenarios 1 to 5 produce exactly the expected delay and INR amount (including the boundary cases 30 and 29), scenario 6 calls only get_order_details, scenario 7 calls no tool, and scenario 8 cites P02.
Part F: Serving, batch versus real-time prediction, and the model card (10 marks)
This final Part makes the working system available through an API and documents it honestly. It serves the model from Part B, the classifier from Part C and the agent from Part E, and records the monitoring plan that ties the whole repository together.

Tasks

API (app.py). Build a FastAPI application with: GET /health (returns a JSON status and the model version in use); POST /predict-risk (a pydantic input class with the cleaned-order fields that predict_one needs, including customer_id, returning the risk probability, the RISK_THRESHOLD used, and a boolean flag); POST /triage (ticket text in, category and confidence out, via classify_ticket); POST /ask (a message and a session_id in, the agent's answer and trace out; keep one Memory per session_id in a dictionary). Invalid input must be rejected with an error response, not a crash.
Request log. Start the app locally and write docs/api_log.md containing, for each of the three POST endpoints, at least three real request and response JSON pairs pasted as text (one of the three for each endpoint must be an invalid request showing the rejection), and the response time in milliseconds of each call. Include the exact command used to start the server.
Batch versus real-time (src/predict.py). Provide predict_one(order_dict) (a single record, immediate result) and predict_batch(input_csv, output_csv) (a whole file, writing probabilities and flags to the output file and also returning the probabilities as a DataFrame or array). In docs/api_log.md report: the average time of 100 predict_one calls, the total time of one predict_batch call over all 4,000 orders, and the per-order time in each mode as a table. State in three to five lines which care use cases in this project should use each mode (for example, a nightly list of orders to check proactively versus a live chat message) and why.
README and model card. Complete README.md with these additional headings: Results summary (a table with the Part B champion's metrics, the Part C classifiers' macro-F1, and the Part D hit@1 and hit@3 numbers, all copied from your reports), Model card (intended use; the data, stating that it is synthetic; metrics; the fairness findings from Part B; known limitations; and a human-oversight rule, for example which decisions a person must review), Monitoring and retraining (at least three signals you would monitor over time, for example the refund rate, the distribution of delivery delays, and the ticket category mix, each with a concrete trigger that would start retraining), Versioning (state which artefacts of this project belong under Git and which under a data-and-model version control system such as DVC, and why a model trained on one data version cannot be reproduced from code alone), and Responsible AI checklist (the eight items: data representativeness, missing data and outliers handled, bias evaluated on all groups, stability under cross-validation, explainability, privacy, human oversight for high-risk decisions, continuous monitoring; each marked "met" with the file or section that shows it, or "not met" with the reason).
Acceptance criteria

app.py defines the four endpoints with the stated methods; /predict-risk and /triage and /ask each reject an invalid payload; the start-up command is documented.
docs/api_log.md has at least three request/response pairs per POST endpoint including one rejection each, with millisecond timings, plus the timing table and the use-case reasoning.
predict_one and predict_batch both work and agree: for any 20 orders the in-memory probabilities returned by predict_batch equal those returned by predict_one to within 1e-9 (compared before any CSV is written; a written or re-read CSV of probabilities only needs to match to 1e-6).
The README has every listed heading, the results table matches the reports, all eight checklist items are addressed, and at least three monitoring signals have triggers.
