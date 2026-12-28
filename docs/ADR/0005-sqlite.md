# ADR 0005: SQLite as the source of truth

- Status: accepted
- Date: 2026-12-27

## Context

Version 0.1 kept a FAISS file and a separate file with the details. After the index was damaged, new
vectors were matched with old details, and searches returned the wrong picture without an error.
Its README also promised a backup in MongoDB that did not exist.

## Decision

SQLite holds the memories, sightings, vectors and preferences. Pictures are files next to it. FAISS lives
only in memory and is filled from SQLite at every start.

The file is written before the row and deleted after it, so a row always has a file. One thread writes.
A lock stops a second app from using the same folder.

## Consequences

- There is nothing to install or run, and a memory and its vector cannot get out of step.
- Filling the index takes little time: about 20 ms for 10,000 vectors.
- A crash can leave a picture without a row. The next start deletes it.
- Only one app at a time can use a data folder. Reading with `aisc search` is possible while it runs.
