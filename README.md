# AI Studio Cam

A local-first visual memory app, being rebuilt from the ground up as version 2.0.

The goal is an app that watches a camera, saves a snapshot when the scene meaningfully
changes, and answers questions such as "when did I last see my phone?" in English and
Japanese, on an ordinary laptop with no cloud service.

> **Status: pre-alpha.** Detection, memories, search and the web interface work. See
> [BENCHMARKS.md](docs/BENCHMARKS.md) for its speed. An hour with a real camera has not been
> measured yet.

![The live view with detected objects](docs/screenshots/live-en.png)

## What works today

- `aisc serve` opens the app in your browser, in English or Japanese. Only this computer can
  reach it. You can watch the camera, turn saving on or off, search, open and delete memories,
  and export everything. A sign at the top always shows whether the camera is on and saving.
- `aisc run` detects objects in a camera or video with YOLOX on ONNX Runtime and prints one
  JSON line per result. If the camera is unplugged, it keeps trying to reconnect.
- `aisc run --memory` also saves a snapshot when an object appears or disappears, or when the
  scene changes, and records when each kind of object was last in view. Saving is off
  unless you turn it on.
- `aisc search "..."` answers questions in English and Japanese, such as "Where is my phone?",
  "昨日の机" or "What did you see 30 minutes ago?". It uses detected objects, times and a
  model that compares pictures with words. [EVALUATION.md](docs/EVALUATION.md) shows how well
  that works.
- `aisc cameras` lists the cameras that deliver an image.
- `aisc doctor` checks the data folder and the models, and suggests fixes.
- `aisc models fetch` downloads the models and verifies their checksums. It is the only
  command that uses the network.
- `aisc models list` shows which models are installed.
- Settings come from `AISC_` environment variables, listed in
  [.env.example](.env.example). What you choose in the app is saved and wins over them.

- With the optional voice extra, you can ask the same questions by voice in the app, or say
  "Pause the camera". It listens only between two presses of a button, for at most 10 seconds, and
  turns speech into text on your computer. Voice can never delete anything.

## Set up for development

You need [uv](https://docs.astral.sh/uv/). It installs a suitable Python version if you
do not have one. From a clone of this repository, run:

```shell
uv sync
uv run aisc models fetch
uv run aisc doctor
uv run python scripts/check.py
```

The web interface also needs [Node.js](https://nodejs.org/) 22.12 or newer. Build it once, then
start the app:

```shell
cd web
npm ci
npm run build
cd ..
uv run aisc serve
```

You can also work without the interface. Stop with Ctrl+C.

```shell
uv run aisc run --source camera:0
uv run aisc run --source file:clip.mp4
```

Add `--memory` to save memories, then search them, also while the app is running:

```shell
uv run aisc search "Where is my cup?"
uv run aisc search "コーヒーカップを探して"
```

To ask questions by voice, install the optional part and its models (about 315 MB), then start
the app with the same option. Open **Memories** and press **Ask by voice**.

```shell
uv sync --extra voice
uv run --extra voice aisc models fetch --voice
uv run --extra voice aisc serve
```

Windows 11 and Ubuntu are the supported systems.

`uv sync` installs the CPU version of ONNX Runtime. To use the NVIDIA GPU version instead:

```shell
uv sync --no-group cpu --extra gpu
```

This also needs NVIDIA's CUDA and cuDNN libraries, which this project does not install for you.
[BENCHMARKS.md](docs/BENCHMARKS.md#graphics-card) has the commands. With `AISC_PROVIDER=cuda`, the
app reports an error instead of silently using the processor.

The two versions cannot be installed together, so pass the same options to `uv run`.

## Your data

- Memories stay on your computer, in the standard data folder for your user account.
  `aisc doctor` checks that folder, and `AISC_DATA_DIR` changes it.
- Faces are pixelated before a snapshot is saved. This is not perfect: small, turned or
  covered faces can be missed.
- If the face model is missing, images in which a person was detected are not saved.
- Memories are deleted after 7 days, or earlier when they use more than 2 GB. Both limits
  can be changed.
- Snapshots are not encrypted. Use disk encryption if others can access your computer.
- To delete everything now, use **Delete everything** in Settings. Without the app, delete the
  `snapshots` folder and the `memory.db` files in the data folder.
- Other websites cannot read your memories: the server accepts requests only from its own
  address on this computer. Other programs on this computer are not kept out.

## Version 0.1

The original application was replaced, not repaired. Its code remains in the Git history.
[ADR 0001](docs/ADR/0001-rebuild-scope.md) explains the scope of the rebuild.

## Credits

Version 0.1 includes work by Hemanth Damineni, whose copyright notice is kept in the
licence. The 2.0 rebuild is by Sairam Karthik Malladi.

## Licence

[MIT](LICENSE)
