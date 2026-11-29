# Alert audit: coding guide

**Purpose.** Estimate, for each queue policy, how often an alert points to a real
product or listing issue that a quality team would act on, and how long it takes
an analyst to decide. This gives an analyst-cost figure (minutes per verified
issue) that does not depend on the rating-spike label.

**Blinding.** Open only `audit/audit_packet.html` and `audit/coding_sheet.csv`.
Do not open `audit/audit_key.csv`, the queue ledgers or the paper's tables until
every row is coded. Code your own rows without discussing them.

**For each item.** Start a timer, read the reviews in the packet (before and after
the alert date), then fill in your row:

| Column | What to enter |
|---|---|
| `issue_type` | one letter for the main issue in the reviews (below) |
| `product_issue` | 1 if `issue_type` is D or L, else 0 |
| `evidence` | a short quote (≤ 15 words) that supports your code, or blank |
| `minutes` | time from opening the item to deciding, rounded to the nearest minute |

| Code | Meaning | Example |
|---|---|---|
| D | product defect or failure in use, mentioned by ≥ 2 reviewers | "stopped heating after two weeks", "leaks from the seal" |
| L | listing / compatibility / wrong item, ≥ 2 reviewers | "does not fit model X as listed", "received a different part" |
| S | shipping, packaging or delivery damage | "box crushed, arrived dented" |
| I | installation, seller or customer-service problem | "seller never replied", "installer could not fit it" |
| N | no recurring issue: mixed or isolated complaints | one-off complaints about different things |
| X | too few reviews to judge | fewer than ~3 informative reviews |

Use the issue most reviewers describe. Two reviewers describing the same failure
is the minimum for D or L.

**Who codes what.** The sheet assigns each item to a rater (`A`, `B`, `C`; agree
who is who). Some items appear twice under different raters - that is the
agreement check; code them independently.

**When finished.** Put all rows into one `audit/coding_sheet.csv` and run
`python src/14_audit_analysis.py`.

**Limits to state in the paper.** The audit uses the same public reviews as the
model, so it verifies that reviewers describe a specific, recurring issue - not
that a defect was confirmed by inspection, returns or warranty records.
