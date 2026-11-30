# Memo: How should we test the 5 homepage banners?

**To:** Product · **Re:** A/B test or "bandit"? · **Bottom line:** For this banner, use a bandit (Thompson Sampling). Use a classic A/B test when you need to *learn* something, not just *earn* during the test.

## What we compared
We simulated 5 banners with true conversion rates between 2% and 5% and ran each strategy 200 times. A **classic A/B test** splits traffic evenly until the result is statistically solid, then ships the winner. A **bandit** shifts traffic toward whichever banner is doing better as the data comes in, while still trying the others now and then.

## What it costs: lost conversions per 100,000 visitors
If we had magically known the best banner from day one, 100,000 visitors would have produced about **5,000 conversions**. Each strategy gives some of that up while it learns:

| strategy | conversions lost | share of the 5,000 |
|---|---|---|
| **Bandit (Thompson Sampling)** | **≈ 90** | **2%** |
| Classic A/B test (37k-visitor test), then ship winner | ≈ 560 | 11% |
| Keep splitting traffic evenly | ≈ 1,500 | 30% |

**On 100k visitors, the bandit loses about 90 conversions. A classic A/B test loses about 560, roughly 6× more.** The bandit also finds the winner fast: after 10,000 visitors, its most-shown banner is already the right one in 93% of our runs. The A/B test makes no call until its 37,000-visitor test ends. (The A/B test then stops losing once the winner ships. Even over 1 million visitors the bandit's total loss stays near 130.)

## When I would still run a classic A/B test
1. **You need a trustworthy number, not just a winner.** For example, "Banner C lifts conversion by 0.8 points ± 0.3" for a forecast, a business case, or a decision that reaches beyond this page. A bandit starves the losing banners of traffic, so its estimates for them stay fuzzy.
2. **The metric that matters arrives slowly or there are several.** Examples are 30-day retention, revenue per user, and guardrails such as unsubscribes. A bandit can only chase a quick signal like clicks. A clicky banner that hurts retention would win.
3. **Behaviour shifts by day of week or season.** In our weekend-effect simulation, the bandit lost about **9× more** than usual. It became confident on weekday data and was slow to notice that weekends differ. A classic test that runs for whole weeks averages this out by design. A "forgetful" bandit helps, cutting that loss by 20–30%, but it costs more when nothing is changing.
4. **The options are nearly identical.** Take 3.0% vs 3.1%: a valid A/B test needs about **930,000 visitors** to tell them apart. If the choice doesn't matter commercially, don't spend weeks on it. Either method loses very little here (the bandit about 30 per 100k), so pick one and move on.

## When a bandit is the better tool
- **Many variants, short shelf-life.** Examples are campaign banners, promos and headlines, where there's no time to run a full test for each.
- **Every lost conversion costs real money** while the test runs.
- **Feedback is fast and the goal is "show the best thing", not "measure exactly how much better it is".**

## Practical recommendation
- Run **Thompson Sampling** on the 5 banners, with conversions fed back as they arrive. A nightly batch upload also works: in our tests it raised the bandit's loss from about 90 to about 145 per 100k.
- **Keep about 5–10% of traffic on an even split** as a permanent holdout. That gives the trustworthy, unbiased read in point 1 at a small cost. (This hybrid is standard practice. We did not simulate it.)
- **Check whether the winner differs by device.** In our simulation, mobile and desktop users preferred different banners. A bandit that picks per device recovered about **1,000 more conversions per 100k** than any single "best banner" could.
- **Review weekly** whether the leader changes by weekday. If it does, switch on the "forgetful" version or go back to a full-week A/B test.

*Source: 200 simulated runs per strategy. Full method and caveats are in REPORT.md.*
