# What Are Customers Saying? Text Analytics of Google Reviews for Target (N Chouteau Trafficway, Kansas City)

**CIS 617 portfolio project.** This report summarizes a complete text-analytics workflow (collection, descriptive statistics, entity recognition, sentiment, topic modeling, summarization and retrieval-augmented question answering) applied to Google Maps reviews of one retail store. Every table and chart below was produced by the accompanying notebook.

**Notebook:** [`Target_Chouteau_Review_Analysis.ipynb`](Target_Chouteau_Review_Analysis.ipynb) (runs top to bottom in Google Colab; API token, run IDs and personal Drive paths removed).

## Contents

1. [Business analyzed](#1-business-analyzed)
2. [Review dataset](#2-review-dataset)
3. [Executive summary: what each step found and how to use it](#3-executive-summary-what-each-step-found-and-how-to-use-it)
4. [Text analytics + numerical analysis together](#4-text-analytics--numerical-analysis-together)
5. [Conclusion and operational steps](#5-conclusion-and-operational-steps)
6. [Limitations](#limitations) · [Repository contents](#repository-contents)

### Key takeaways

* The store looks healthy on average (3.94 stars, 55% five-star) but opinion is **polarized**: 15% of ratings are 1 star and only 3% are 2 stars.
* **Staff behavior is the swing factor.** The happiest reviews name helpful employees; the angriest describe staff who ignore, lock out or refuse customers.
* The recurring pain points are **checkout lines and self-checkout, returns and price matching, closing-time procedures, and stock that does not match the website.**
* Sentiment scores follow star ratings (Spearman 0.69), and written reviews lean more negative than the star-only ratings (average 3.67 vs. 4.33), so text is where the "why" behind the low scores lives.
* AI tools (summarization, question answering) are useful for exploring themes, but **must be verified**: one summarizer invented details, and the question-answering tool miscounted.

---

## 1. Business analyzed

**Target, 4375 N Chouteau Trafficway, Kansas City, MO 64117**, a big-box general-merchandise retail store. From the customers' own words it is a smaller Target located in a strip mall (a full grocery store is in the same center), with an optical department, a pharmacy, a recent remodel, and late holiday hours. Customers compare it with Walmart and with other Target locations in the Kansas City area.

For a store like this, online reviews are the main place where customers describe, unprompted, what service and shopping feel like. The business question for this project: **what drives satisfaction and dissatisfaction at this store, and what should store management change first?**

## 2. Review dataset

| Item | Value |
|---|---|
| Source | Google Maps reviews, downloaded with the Apify *Google Maps Reviews Scraper* actor |
| Collection | The newest 200 ratings, collected in early November 2026; reviews span roughly May 2023 to November 2026 |
| Fields | `rating` (1-5 stars), `iso_date`, `snippet` (review text) |
| Ratings collected | **200**; average rating **3.94** |
| Ratings with written text | **119** (81 are star-only, 40.5%) |
| Average rating, text reviews only | **3.67** (calculated from the counts below); star-only ratings average 4.33 |
| Review length | mean 31 words, median 16, 75th percentile 37.5, maximum 307 (very right-skewed) |

Rating distribution (all 200 ratings) and, for comparison, the reviews that include text:

| Stars | All ratings | Share | With text | Share of text reviews |
|---|---|---|---|---|
| 1 | 30 | 15% | 25 | 21% |
| 2 | 6 | 3% | 6 | 5% |
| 3 | 20 | 10% | 12 | 10% |
| 4 | 34 | 17% | 16 | 13% |
| 5 | 110 | 55% | 60 | 50% |

Unhappy customers write much more often: 31 of the 36 one- and two-star ratings (86%) include text, against 60 of 110 five-star ratings (55%).

<img src="images/fig01_rating_distribution.png" width="420" alt="Rating distribution"> <img src="images/fig02_reviews_per_month.png" width="420" alt="Reviews per month">

*Left: rating distribution (J-shaped: many 5s, a second bump at 1). Right: reviews per month. Volume is uneven, with a burst of roughly 15-18 reviews per month in autumn 2023 and another of up to about 17 per month in 2026; the axis shows only months that have reviews.*

<img src="images/fig03_review_length.png" width="420" alt="Review length histogram">

*Review length (words): most reviews are short, a few are long and detailed.*

**Data-quality notes:** some reviews contain HTML line breaks (`<br>`) that show up as the word "br"; one review is in Portuguese ("ótimo"); the sample is small (119 texts) and comes from a single store, so findings are directional rather than statistically conclusive.

---

## 3. Executive summary: what each step found and how to use it

### Step 1. Descriptive statistics and Bag of Words (Unit 2)

**What was done:** downloaded the reviews, summarized ratings, dates and length, and counted the most frequent words after removing stop words.

**Results:** see the tables and charts in Section 2. The ten most frequent words are *target, store, br* (an HTML artifact), *customer, service, clean, one, great, helpful, location*.

<img src="images/fig04_top_words.png" width="420" alt="Top 10 words">

**What it means:** customers talk mostly about **customer service**, **cleanliness** and **location**, and the tone of those words is positive. The rating distribution shows the average (3.94) hides a split: many delighted customers and a distinct group of very unhappy ones. A word count cannot tell "good" from "not good", so this step shows *what* is discussed but not *how customers feel*.

**How to apply it:** track the average rating and the share of 1-2 star ratings monthly; investigate months with unusual review volume; and ask satisfied star-only customers to leave a comment (for example a QR code on the receipt), since 40% of raters give no text and so give no reason.

### Step 2. Named Entity Recognition (Unit 3)

**What was done:** spaCy tagged people, organizations, places, dates and times in each review. Plain numbers (CARDINAL, ORDINAL) and platform names ("google", "yelp") were removed; **108 entity mentions** remained, found in **46 of the 119 reviews with text** (39%).

| Category | Mentions | Most common examples |
|---|---|---|
| ORG | 40 | Target (20), Walmart (2), KC (2) |
| DATE | 19 | Christmas Eve (3), Christmas (2), Today (2) |
| PERSON | 19 | Lauren, Brittany, Madi (2 each) |
| TIME | 14 | an hour, 15 / 20 / 40 minutes, 9pm |
| MONEY | 6 | prices mentioned in dollars |
| NORP, WORK_OF_ART | 4 and 2 | mostly tagging errors (see below) |
| GPE, FAC, LOC, QUANTITY | 1 each | Antioch Road (FAC), McFarlane (LOC), "n’t" (GPE, an error) |

<img src="images/fig06_entities_by_category.png" width="460" alt="Entities by category">

**What it means:** customers mention **employees by first name**, compare the store with **Walmart**, and refer to **holiday periods** (Christmas Eve) and **waiting times**. The tool also made mistakes that a person has to catch: "Covid" was tagged as a PERSON, "n’t" as a place, "Chouteau" (the street) as a PERSON, and "Love this Target" as a work of art.

**How to apply it:** use the named employees for recognition and coaching; staff holidays and late hours more carefully; set a wait-time target (reviews mention 15 to 40 minutes); and watch competitor mentions. Always check the entity list by hand before acting.

### Step 3. Sentiment analysis (Unit 4)

**What was done:** VADER scored each of the 119 text reviews (negative, neutral, positive shares and an overall *compound* score from -1 to +1) and the scores were compared with the star ratings.

| | neg | neu | pos | compound |
|---|---|---|---|---|
| mean | 0.046 | 0.691 | 0.263 | **0.303** |
| median | 0.000 | 0.724 | 0.171 | **0.440** |
| min / max | 0.000 / 0.387 | 0.103 / 1.000 | 0.000 / 0.897 | -0.976 / 0.991 |

<img src="images/fig07_sentiment_histograms.png" width="620" alt="Sentiment score histograms">

*Distributions of the negative, positive and neutral shares and the compound score. The compound score has a large strongly positive group, a spike near neutral, and a negative tail.*

**How the scores relate:** positive and neutral shares are almost mirror images (correlation -0.95, because the shares add to 1); positive and negative shares are moderately opposed (-0.42); the negative share moves most with the compound score (-0.71).

<img src="images/fig08_sentiment_pairs.png" width="760" alt="Pairwise sentiment density plots">

**Sentiment vs. star rating:**

| Stars | Reviews | Mean compound | Median compound |
|---|---|---|---|
| 1 | 25 | -0.27 | -0.44 |
| 2 | 6 | -0.47 | -0.30 |
| 3 | 12 | 0.13 | 0.00 |
| 4 | 16 | 0.35 | 0.53 |
| 5 | 60 | 0.64 | 0.73 |

<img src="images/fig09_sentiment_by_rating.png" width="460" alt="Sentiment by star rating">

**What it means:** text sentiment and stars mostly agree (**Spearman correlation 0.69**), but neighboring ratings overlap heavily. Some 1-star reviews read neutral or even mildly positive (they state facts or complain politely), one 5-star review reads negative (likely because it describes a problem that was then resolved), and 3-4 stars cannot be told apart by text. VADER reads emotional words and misses sarcasm and context.

**How to apply it:** use the compound score as an early-warning filter. Reviews with very negative text, or with a large gap between stars and tone, should be read by a manager. Track average sentiment per month as a second KPI next to the star average.

### Step 4. Topic modeling (Unit 5)

**What was done:** TF-IDF and LDA found themes in all 119 reviews, then separately in the 35 most negative reviews (highest negative share) and the 35 most positive reviews (highest positive share). Custom stop words removed words that appear everywhere: *target, store, service, customer, clean, helpful, friendly*. Three themes gave the clearest separation (two were too broad, four repeated words).

**All reviews (3 themes):**

| Theme | Top words | Reviews closest to it |
|---|---|---|
| Store stock and departments | love, good, always, stocked, shopping, department, location | 44 |
| Staff, prices and experience | staff, great, nice, experience, quiet, price, prices | 45 |
| Good, organized place | good, place, people, organized, location | 30 |

**The 35 most negative reviews:**

| Theme | Top words | Example |
|---|---|---|
| Returns and checkout problems | return, checkout, shift, support | a box bought as a decoration was empty; the return attempt turned into an accusation |
| Long lines, self-checkout, "lower tier" store | time, lower, tier, self, people | one register open, long lines, pushed toward self-checkout |
| Poor help from staff | help, walmart, lights, turned | keys left at the register, then locked doors and employees ignoring the customer |

**The 35 most positive reviews:** (1) an organized, well-maintained store with variety and deals, (2) a consistently good shopping experience, (3) friendly staff and a big selection.

**What it means:** **staff and service appear in both the praise and the complaints**: helpful associates create the best reviews and absent or unhelpful ones create the worst. Checkout and returns are the concrete pain points.

**How to apply it:** open more registers at busy times and rebalance self-checkout; simplify and standardize returns; keep and spread the service behaviors customers already like (being organized, stocked and helpful).

### Step 5. Text summarization (Unit 6)

**What was done:** the 10 longest 5-star and 10 longest 1-star reviews were summarized two ways: **TextRank** (extractive: copies the key sentences) and **Pegasus** (abstractive: writes a new sentence). Average length in words:

| Group | Original review | TextRank | Pegasus |
|---|---|---|---|
| Highest rated | 104 | 28 | 12 |
| Lowest rated | 87 | 22 | 12 |

Selected examples:

| Review (gist) | TextRank (copied) | Pegasus (generated) | Verdict |
|---|---|---|---|
| 5 stars: optical department, employee Lauren | "...Lauren took a lot of time with him to find the right look and fit." | "My husband and I have been looking for a new pair of glasses for more than a year." | Pegasus invented a detail and lost the praise |
| 1 star: open chips, moldy bread, unhelpful reps | "Costumer service reps not helpful." | "Sun Fresh has closed its doors for the season." | Pegasus is wrong |
| 1 star: cashiers removed after remodel | nearly the whole review | "I have been to this store a number of times and have never had a problem." | Pegasus reversed the meaning |
| 1 star: manager stopped honoring price matches | "The local manager here decided she will no longer honor price matches..." | "Target has changed its policy on price matching." | Pegasus correct and readable |

**What it means:** the high-rated reviews are mostly about **one helpful employee**, often named, plus open hours on Christmas Eve, the remodel and the selection. The low-rated reviews describe staff who ignore or refuse customers (including being locked out at closing), returns denied or treated as fraud, the end of price matching at the manager's discretion, no cashiers after the remodel, phones never answered, and items out of stock that the website shows in stock. TextRank was more trustworthy because it cannot invent text; Pegasus was shorter and easier to read but made things up in most rows.

**How to apply it:** use extractive summaries for management digests. **Retrain staff and managers on closing-time and returns procedures** and make helpfulness consistent. Two low-rated reviews make serious allegations (a customer who says they were attacked and then refused help by store staff at closing on Christmas Eve, and a customer who alleges discrimination by staff). These should go to a person for follow-up, not just into a summary.

### Step 6. Asking the reviews questions with RAG (Unit 7)

**What was done:** reviews were converted to embeddings (`all-MiniLM-L6-v2`), the closest reviews to a question are retrieved, and a small language model (`Qwen2.5-3B-Instruct`) answers using only those reviews and cites them by number.

* **Without the reviews**, the model gave generic advice that could not be checked (and even changed the street name to "Chouteau Avenue").
* **Meaning is measured, not just words:** "I waited forever" and "It took 4 hours" share no words but score 0.46 for closeness; "The staff was friendly" scores only 0.04-0.10 against either.

| Question | Reviews read | Result |
|---|---|---|
| What do customers say about the store? (broad) | 5 | "The reviews don't say": five reviews are too few for a broad question |
| What do customers say about Chris? | 5 | "The reviews don't say": a first name is a weak search signal |
| Are there complaints about appointments? | 5 | "The reviews don't say" |
| **What do happy customers mention most?** | 5 | **Useful, with citations:** helpful and friendly employees (Emily, Brittany named), a clean and organized store, support for visually impaired shoppers |
| How many customers complain about price? | 5 | "2": an undercount |
| Same question | 30 | "5": but only 3 of the 5 cited reviews ([1], [82], [112]) are really about price; [7] and [27] are not |
| Plain keyword count over all reviews | 119 | **12 of 119** mention price-related words, **7 of the 31** one- and two-star reviews (approximate: keyword matches can include false hits such as "costs" in "avoid at all costs") |

**What it means:** RAG is good for **"what do customers say about X?"** questions and for finding examples; it is **bad for counts, percentages and trends**, because it only reads the few reviews it retrieves, and it can mis-cite them.

**How to apply it:** give managers a "chat with our reviews" tool for exploring themes, always showing the cited reviews, and send counting questions to code or a dashboard. A person should check the cited reviews before acting, especially before anything involving a named employee.

---

## 4. Text analytics + numerical analysis together

**Example: sentiment (text) vs. star rating (numbers), Step 3.** The VADER score turns each review into a number, so it can be tested against the star rating with ordinary statistics: group means (-0.27 at 1 star rising to +0.64 at 5 stars), a Spearman rank correlation of **0.69**, and a boxplot of the spread.

**Further places where words and numbers meet in this project**

* **Selecting by a score, then reading the text (Step 4):** the 30% most negative and most positive reviews were chosen using the numeric sentiment shares, and topic modeling then explained *what* those groups talk about.
* **Counting with code (Step 6):** the keyword count (12 of 119 reviews; 7 of 31 low-rated ones) gave the number that RAG could not.
* **Ratings vs. who writes (Section 2):** the written reviews average 3.67 stars against 4.33 for star-only ratings, a numeric fact that tells us the text over-represents complaints.

**Benefits for this store**

1. **The numbers show how big a problem is; the text shows what it is.** An average of 3.94 looks fine. The numbers reveal that 18% of ratings are 1-2 stars and 26% of written reviews are; the text then names the causes (checkout lines, returns, price-match refusals, closing-time lockouts, out-of-stock items).
2. **The text checks the numbers.** Where stars and tone disagree (a 5-star review that reads negative, a 1-star review that reads neutral), a manager is pointed to reviews worth reading rather than trusting the star alone.
3. **The numbers keep the text honest.** Because angry customers write far more often than happy ones, text alone would exaggerate the complaints; the star data corrects for that.
4. **One trackable KPI set.** Average stars, share of 1-2 star ratings, average sentiment and the count of complaint keywords per topic can be tracked monthly to see whether fixes work.

---

## 5. Conclusion and operational steps

The store is generally liked, and its best reviews are driven by specific helpful employees. Its worst reviews come from a small set of repeatable process failures. The analysis supports the following operating plan.

| # | Operational step | Evidence from the analysis | How to measure it |
|---|---|---|---|
| 1 | **Staff checkout to demand, especially evenings and holiday periods:** keep enough registers open and do not push customers to self-checkout | Negative theme "long lines, self-checkout"; review about cashiers removed after the remodel; Christmas Eve and 15-40 minute waits in the entities | Average wait time; share of reviews mentioning lines or checkout |
| 2 | **Standardize returns and price matching:** one written procedure and a short script so staff do not treat a return as fraud or refuse price matches case by case | Negative theme "returns and checkout"; the empty-box return; the manager who stopped honoring price matches; 7 of 31 low-rated reviews mention price | Number of return/price complaints per month (keyword count) |
| 3 | **Retrain on closing-time procedures and escalation:** clear rules for customers inside or arriving at closing, and a same-week follow-up of any review that reports a safety incident or discrimination | Customers locked out at closing; a customer report of being refused help in an emergency on Christmas Eve; an allegation of discrimination | Time to respond to serious reviews; repeat incidents |
| 4 | **Make helpful service consistent:** recognize the employees customers name and turn what they do into the training standard | Named employees (Lauren, Brittany, Madi, Emily, Ashley P.) in 5-star reviews; "poor help from staff" in 1-star reviews | Average sentiment; share of 1-2 star ratings |
| 5 | **Fix stock accuracy and phone access:** make website availability match the shelf, and answer the store phone | "Always out of stock of things the website says are in stock"; reviews about unanswered phones | Out-of-stock complaint count |
| 6 | **Build a monthly review-monitoring routine:** collect reviews, score sentiment, find topics and count complaint keywords; offer managers a "chat with our reviews" tool that always shows citations, with counts coming from code, and a person checking before any decision about staff; encourage written comments | 40% of raters leave no text; RAG miscounts; Pegasus invents details | Monthly KPI dashboard (Section 4) |

## Limitations

* Only 119 written reviews from one store; findings should be read as directional, and single reviews should not drive staff decisions.
* Google reviews are self-selected and written text skews negative (see Section 2).
* VADER cannot detect sarcasm or context; spaCy made labeling errors that needed manual review; Pegasus invented details; RAG undercounts and can mis-cite; keyword counts are approximate.
* This analysis shows associations, not causes.

## Repository contents

```
├── README.md                                  this report
├── Target_Chouteau_Review_Analysis.ipynb      the full analysis (Units 2-7) with outputs
└── images/                                    charts used in this report
```

**To reproduce:** open the notebook in Google Colab, run the cells in order, and paste your own Apify API token into the token cell (never upload a real token). Parts 5 and 6 need a GPU runtime. The generated CSV files (`reviews.csv`, `reviews_sentiment.csv`, `name_entities.csv`, `summaries.csv`) are saved to your Google Drive and are not stored in this repository.
