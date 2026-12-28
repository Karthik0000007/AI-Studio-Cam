# Architecture

AI Studio Cam is one Python process. It reads a camera, saves memories and serves the web interface
on `127.0.0.1`. This page explains the parts, the threads and the rules that keep the data consistent.

## From the camera to an answer

```mermaid
flowchart LR
  camera[Camera or video] -->|capture thread| slot[Latest frame]
  slot -->|inference thread| yolox[YOLOX]
  yolox --> live[Live view]
  yolox --> select{Did something change?}
  yolox --> sightings[Sightings]
  select -->|memory thread| mask[Pixelate faces]
  mask --> file[JPEG file]
  file --> db[(SQLite)]
  sightings --> db
  file --> siglip[SigLIP2]
  siglip --> db
  db --> faiss[FAISS index]
  question[Question] --> parser[Parser]
  parser -->|objects and time| db
  parser -->|description| faiss
  db --> answer[Answer with pictures]
  faiss --> answer
```

1. **Capture.** A thread reads the camera and puts each frame in a slot that holds only the newest
   one. If the detector is slower than the camera, frames are skipped and the live view stays live.
   A lost camera is reopened after 1, 2, 4… and at most 10 seconds.
2. **Detection.** A second thread runs YOLOX and hands each result to the live view and the memory.
3. **Selection.** An object counts as present after 3 of 5 results and as gone after 10 results without
   it. A picture is saved when that changes or when the scene differs clearly from the last saved one,
   but at most every 5 seconds.
4. **Saving.** The memory thread pixelates faces, writes the file and then the database row.
5. **Encoding.** When nothing is waiting to be saved, the same thread turns new pictures into vectors.
6. **Answering.** The parser finds the kind of question, objects and times with fixed rules and the word
   list in `search/aliases.toml`. Objects and times filter the memories, and similarity only ranks
   what is left. The answer is a code with values, which the web interface turns into a sentence in
   the chosen language.

## Code

| Folder | Content | May import |
|---|---|---|
| `domain/` | Types, ports, errors and the rules for what is worth saving | Only the standard library and numpy |
| `adapters/` | Camera, models, SQLite, files, FAISS: everything that touches the outside | `domain` |
| `runtime/` | Threads, and `Studio`, which is the running app | `domain`, `search`, `voice`, `config.py` |
| `search/` | Parser and answers | `domain` |
| `voice/` | Speech to text, optional | `domain`, `search`, and `Component` from `runtime` |
| `api/` | HTTP and WebSocket on top of `Studio` | All of the above |
| `wiring.py`, `cli.py` | Build the parts from the settings, and the `aisc` command | Everything |
| `web/` | The interface, in React and TypeScript. Its types are generated from the API | |

The ports in `domain/ports.py` say what the core needs, for example a `Detector`. Tests use simple
fakes for them, so most tests need no camera and no model.

## Threads

| Thread | Work | Never does |
|---|---|---|
| `capture` | Opens, reads and closes the camera | Wait for the detector |
| `inference` | Runs the detector, decides what to save | Write to the disk |
| `memory` | The only one that writes to the database. Masks, saves, encodes, deletes | Run two tasks at once |
| Server | Answers requests in worker threads. Database reads use their own connections | Block the live view |

Pictures that wait to be saved are limited to 32. If more arrive, automatic ones are dropped and
counted, and a manual one gets an error. The voice models are loaded on first use and unloaded after
one minute without a question.

## Rules for the data

- **A row always has a picture file.** The file is written first and the row is deleted first. After a
  crash there can be a file without a row, and the next start removes it. A test kills the app 20 times
  while it saves.
- **SQLite is the source of truth.** The vectors are stored there too, and FAISS is filled from it at
  every start.
- **A deleted memory cannot come back.** A vector is saved only if its row still exists, and searches
  pass only the IDs that are in the database.
- **One app per data folder.** A second one refuses to start, because two writers could delete each
  other's files.
- **Times** are stored in UTC and shown in the time zone of the user.

## When something fails

Each part has a state: off, starting, ready, limited or not working, with a code that the interface
translates. The others keep working:

| Problem | What still works |
|---|---|
| Camera missing or lost | Memories and search. The camera is tried again |
| Detector missing | Memories and search |
| Face model missing | Everything, but pictures with people are not saved |
| SigLIP2 missing | Search by object and time |
| Disk full, database damaged | Live view |
| Voice not installed | Everything else |

`aisc doctor`, **Settings** and `/readyz` show the same states. `/metrics` has counters for Prometheus.

## Decisions

| Record | Decision |
|---|---|
| [ADR 0001](ADR/0001-rebuild-scope.md) | Rebuild instead of repair, and stay with the MIT licence |
| [ADR 0002](ADR/0002-search-encoder.md) | SigLIP2 for search by description, for now |
| [ADR 0003](ADR/0003-onnx-runtime.md) | ONNX Runtime instead of PyTorch |
| [ADR 0004](ADR/0004-yolox.md) | YOLOX instead of Ultralytics YOLO |
| [ADR 0005](ADR/0005-sqlite.md) | SQLite as the source of truth |
| [ADR 0006](ADR/0006-sightings.md) | Sightings separate from memories |
| [ADR 0007](ADR/0007-exact-search.md) | Exact vector search |

See also [privacy design](PRIVACY_DESIGN.md) and [threat model](THREAT_MODEL.md).
