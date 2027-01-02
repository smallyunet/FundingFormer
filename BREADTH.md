# P11 supplementary market-wide check

Added after seeing the six-state results. This exploratory analysis leaves
the primary candidate, outcomes and decision rule unchanged. Use the two
main samples. Compute the median across the training source's permitted
training ticker pool of trailing seven-day funding SD, using only histories
ending before the target date. Require at least three completed histories.
An active market has median SD at least 1 bp, following the earlier rolling
market definition. Missing signals use the pooled policy. Avoid requiring
a complete target day in the indicator. Exclude held-out families.
For each source compare two policies with the same nested dates, family
split, loss and shrinkage as P11. One uses only the market flag, the
other crosses it with the target's three SD bins. Evaluate relative to
fixed 20, the Transformer blend and the main policy without retuning.
