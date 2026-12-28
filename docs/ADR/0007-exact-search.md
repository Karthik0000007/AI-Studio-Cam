# ADR 0007: Exact vector search

- Status: accepted
- Date: 2026-12-27

## Context

FAISS offers approximate indexes, which are faster with millions of vectors but can miss the best
match and need tuning. With the default limits of 7 days and 2 GB, the app holds roughly 10,000
memories.

## Decision

The app compares the question with every vector (`IndexFlatIP`). Objects and times are applied first, by
passing the allowed IDs to FAISS.

## Consequences

- The result is always the true best match, and deleting is simple.
- On the laptop in [BENCHMARKS.md](../BENCHMARKS.md), one search among 10,000 random vectors took about
  9 ms, and among 100,000 about 90 ms (medians). Turning the question into a vector takes about 20 ms.
- With far more memories than 100,000, this decision should be reconsidered.
