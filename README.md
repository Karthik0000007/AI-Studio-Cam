# AI Studio Cam

A local-first visual memory app, being rebuilt from the ground up as version 2.0.

The goal is an app that watches a camera, saves a snapshot when the scene meaningfully
changes, and answers questions such as "when did I last see my phone?" in English and
Japanese, on an ordinary laptop with no cloud service.

> **Status: pre-alpha.** Detection works from the command line. Memory, search and the web
> interface do not exist in this version yet.

## What works today

- `aisc run` detects objects in a camera or video with YOLOX on ONNX Runtime and prints one
  JSON line per result. If the camera is unplugged, it keeps trying to reconnect.
- `aisc cameras` lists the cameras that deliver an image.
- `aisc doctor` checks the data folder and the models, and suggests fixes.
- `aisc models fetch` downloads the models and verifies their checksums. It is the only
  command that uses the network.
- `aisc models list` shows which models are installed.
- Settings come from `AISC_` environment variables, listed in
  [.env.example](.env.example).

## What is planned

- Snapshots stored on your own computer, with faces pixelated before saving
- Search by object, time and description, in English and Japanese
- A local web interface
- Optional push-to-talk voice search

## Set up for development

You need [uv](https://docs.astral.sh/uv/). It installs a suitable Python version if you
do not have one. From a clone of this repository, run:

```shell
uv sync
uv run aisc models fetch
uv run aisc doctor
uv run python scripts/check.py
```

To detect objects, use one of these. Stop with Ctrl+C.

```shell
uv run aisc run --source camera:0
uv run aisc run --source file:clip.mp4
```

Windows 11 and Ubuntu are the supported systems.

`uv sync` installs the CPU version of ONNX Runtime. To use the NVIDIA GPU version instead:

```shell
uv sync --no-group cpu --extra gpu
```

The two versions cannot be installed together, so pass the same options to `uv run`.

## Version 0.1

The original application was replaced, not repaired. Its code remains in the Git history.
[ADR 0001](docs/ADR/0001-rebuild-scope.md) explains the scope of the rebuild.

## Credits

Version 0.1 includes work by Hemanth Damineni, whose copyright notice is kept in the
licence. The 2.0 rebuild is by Sairam Karthik Malladi.

## Licence

[MIT](LICENSE)
