# Third-party software and models

This repository contains none of the libraries and models below. They are downloaded when you
install the app, each under its own licence. If you pass on a copy that includes them, you must
follow those licences.

## Python packages

Everything that the app uses at run time, with all extras. The versions are in `uv.lock`.

| Package | Licence |
|---|---|
| `annotated-doc` | MIT |
| `annotated-types` | MIT |
| `anyio` | MIT |
| `click` | BSD-3-Clause |
| `faiss-cpu` | MIT |
| `fastapi` | MIT |
| `flatbuffers` | Apache-2.0 |
| `h11` | MIT |
| `idna` | BSD-3-Clause |
| `numpy` | BSD-3-Clause, with parts under 0BSD, MIT, Zlib and CC0-1.0 |
| `onnxruntime` | MIT |
| `onnxruntime-gpu` | MIT |
| `opencv-python-headless` | Apache-2.0 |
| `opentelemetry-api` | Apache-2.0 |
| `packaging` | Apache-2.0 or BSD-2-Clause |
| `platformdirs` | MIT |
| `protobuf` | BSD-3-Clause |
| `pydantic` | MIT |
| `pydantic-core` | MIT |
| `pydantic-settings` | MIT |
| `python-dotenv` | BSD-3-Clause |
| `sentencepiece` | Apache-2.0 |
| `sherpa-onnx` | Apache-2.0 |
| `sherpa-onnx-core` | Apache-2.0 |
| `starlette` | BSD-3-Clause |
| `typing-extensions` | PSF-2.0 |
| `typing-inspection` | MIT |
| `tzdata` | Apache-2.0, with public domain data |
| `uvicorn` | BSD-3-Clause |
| `websockets` | BSD-3-Clause |

### Libraries inside these packages

Some packages contain compiled libraries with other licences. They are separate files that are
loaded when needed:

| Library | Inside | Licence |
|---|---|---|
| FFmpeg | `opencv-python-headless` | LGPL-2.1 or later |
| ALSA library, only on Linux | `sherpa-onnx` | LGPL-2.1 or later |
| OpenBLAS | `numpy`, `faiss-cpu`, `opencv-python-headless` | BSD-3-Clause |
| GCC runtime libraries, only on Linux | `faiss-cpu`, `opencv-python-headless`, `sentencepiece` | GPL-3.0 with the GCC Runtime Library Exception. `libquadmath`: LGPL-2.1 or later |
| Microsoft Visual C++ runtime, only on Windows | `numpy`, `faiss-cpu`, `sentencepiece` | Microsoft's terms for redistribution |

The LGPL allows an MIT project to use these libraries. It adds duties for whoever passes them on, such
as naming them and letting people replace them.

NVIDIA's CUDA and cuDNN are not open source. They are only used if you install them yourself.

## Web interface

| Package | Licence |
|---|---|
| React and React DOM | MIT |

The other packages in `web/package.json` are used only to build and test.

## Models

The [AI system card](AI_SYSTEM_CARD.md#models) lists every model with its source and licence.

## Test pictures

[`tests/fixtures`](../tests/fixtures/README.md) names the source of each picture. All are in the
public domain or under CC0. The screenshots and the demo show two of them.
