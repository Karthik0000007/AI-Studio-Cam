# AI Studio Cam

[日本語](docs/README.ja.md)

An app that remembers what your camera saw. Ask "When did I last see my phone?" in English or
Japanese and get the time and the picture. It runs on an ordinary laptop, without a graphics card,
an account or a cloud service.

![A tour of the app in 13 steps: start the camera, turn on saving, ask where the cup is, delete everything](docs/screenshots/demo-en.webp)

*76 seconds, recorded from the real app. Two public photos play as the camera.*

> **Status: release candidate.** Everything below works and is tested on Windows 11 and Ubuntu with
> videos as the camera. Still to be checked: an hour with a real camera, voice with real speakers, and
> NVIDIA graphics cards.

## What it does

- **Live view:** finds 80 kinds of everyday objects in the picture of the camera.
- **Memories:** saves a picture when an object appears or disappears or the scene changes, and
  remembers when each kind of object was last in view. Saving is off until you turn it on.
- **Questions** in English and Japanese, about objects, times and what a picture looked like.
- **Voice**, optional: ask the same questions by speaking. Speech is turned into text on your computer.
- **Privacy:** pixelates faces before saving, deletes memories after 7 days, and lets you export or
  delete everything. A sign always shows whether the camera is on and saving.

| English | Japanese |
|---|---|
| `When did I last see my phone?` | `スマホを最後に見たのはいつ？` |
| `Find the red cup` | `赤いカップを探して` |
| `What happened yesterday?` | `昨日何があった？` |
| `What did you see 30 minutes ago?` | `30分前に何を見た？` |
| `What do you see?` | `今、何が見えますか。` |

![The live view with a cup, two spoons and a table marked](docs/screenshots/live-en.png)

## Install

You need Windows 11 or Ubuntu, a camera, about 1.5 GB of free space, [Git](https://git-scm.com/),
[uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Node.js](https://nodejs.org/) 22.12 or newer. uv installs Python by itself if necessary.

```shell
git clone https://github.com/Karthik0000007/AI-Studio-Cam.git
cd AI-Studio-Cam
uv sync
uv run aisc models fetch
cd web
npm ci
npm run build
cd ..
uv run aisc serve
```

`aisc models fetch` downloads about 500 MB and verifies it. The last command opens the app in your
browser. From then on, only that command is needed. Stop the app with Ctrl+C.

1. Press **Start camera**.
2. Turn on **Save memories** and read what is saved.
3. Put a cup or your phone in front of the camera for a few seconds, then take it away.
4. Open **Memories** and ask where it is.

If something does not work, this checks every part and suggests what to do:

```shell
uv run aisc doctor --camera
```

### Voice

This adds about 310 MB of speech models. Then open **Memories** and press **Ask by voice**.

```shell
uv sync --extra voice
uv run --extra voice aisc models fetch --voice
uv run --extra voice aisc serve
```

The app listens only between two presses of the button, for at most 10 seconds. Voice can turn the
camera off, but it can never delete anything.

### Without the browser

```shell
uv run aisc cameras
uv run aisc run --source camera:0 --memory
uv run aisc search "Where is my cup?"
```

`aisc run` prints one JSON line per result. A video works as the source too, for example
`--source file:clip.mp4`.

### Settings

Privacy, language and time zone are in the app. Everything else, such as the camera, the faster
detector or the data folder, is set with environment variables, which are listed in
[.env.example](.env.example).

For NVIDIA graphics cards, see [BENCHMARKS.md](docs/BENCHMARKS.md#graphics-card).

## How fast and how good it is

Measured on a laptop with an Intel Core i5-12500H and 8 GB of memory, without a graphics card. A video
was playing as the camera, for one minute, with 10,000 saved memories.

| Detector | Pictures per second | Camera to screen, p95 | Search, p95 | Memory, peak | Right / found |
|---|---|---|---|---|---|
| `yolox_s` | 12 | 134 ms | 149 ms | 861 MB | 75% / 56% |
| `yolox_tiny` | 30 | 61 ms | 132 ms | 975 MB | 76% / 45% |

*p95: 95% of the measurements were faster. Right: the share of detections that are correct. Found:
the share of objects that were detected. Both on 500 public photos.*

When searching by description among 500 public photos, the right one was in the first five for 95%
of the English and 60% of the Japanese sentences. The methods and all numbers are in
[BENCHMARKS.md](docs/BENCHMARKS.md) and [EVALUATION.md](docs/EVALUATION.md).

## Limits

- **It misses things**, above all small or half-covered objects. "Not seen" does not mean "was not
  there".
- **It knows kinds of objects**, not whose they are. A notebook or a pen can only be found by
  description.
- **Japanese descriptions** work less well than English ones. Questions about known objects are not
  affected.
- **Some faces are not pixelated**, above all small, turned or covered ones.
- **Nothing is encrypted, and there is no password.** Turn on the disk encryption of your system. Do not
  run the app on a computer that you share with people you do not trust.
- **It is not for watching people**, for security or for safety.

## Your data

Everything stays on your computer. Only `aisc models fetch` uses the network, and other websites
cannot reach the app. Details:

- [Privacy design](docs/PRIVACY_DESIGN.md): what is saved, where, for how long, and the law in Japan
- [Threat model](docs/THREAT_MODEL.md): who could get at your memories, and what stops them
- [AI system card](docs/AI_SYSTEM_CARD.md): the models, their quality and their failures

To remove the app, use **Delete everything** in Settings, then delete the data folder shown there and
this folder.

## How it works

One Python process reads the camera, finds objects with YOLOX and stores memories in SQLite. SigLIP2
compares pictures with words. The web interface is made with React. [ARCHITECTURE.md](docs/ARCHITECTURE.md)
explains the parts and links to the reasons behind the main decisions.
[CONTRIBUTING.md](CONTRIBUTING.md) explains how to run the tests and change the code.

## Credits

- Version 0.1 includes work by Hemanth Damineni, whose copyright notice is kept in the licence.
- Version 2.0 is a new implementation by Sairam Karthik Malladi.
- The models are by Megvii (YOLOX), Shiqi Yu and others (YuNet), Google (SigLIP2), OpenAI (Whisper) and
  Reazon Human Interaction Lab (ReazonSpeech).

## Licence

[MIT](LICENSE). The libraries and models have their own licences, which are listed in
[THIRD_PARTY.md](docs/THIRD_PARTY.md).
