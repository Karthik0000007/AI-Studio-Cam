# ADR 0006: Sightings separate from memories

- Status: accepted
- Date: 2026-12-27

## Context

A picture is saved when something changes. A phone that lies still for two hours causes one picture, so
"When did I last see my phone?" would answer "two hours ago" while the phone is in view. Version 0.1
looked only at the newest 100 pictures, which covered about 25 minutes.

## Decision

A table `sightings` records when each kind of object was first and last in view, independently of
pictures. While an object is present, its entry is updated every 5 seconds. A pause of more than
10 seconds ends it, because nobody knows what happened in between.

## Consequences

- "Last seen" is right to within a few seconds, also without a picture.
- The app can know that something was there and have no picture of it. The answer then has only the time.
- It is one more kind of record about daily life, so it follows the same rules: nothing is recorded while
  saving is off, it is deleted after the same number of days, and **Delete everything** includes it.
- Kinds of objects are tracked, not single ones. Two phones share one entry.
