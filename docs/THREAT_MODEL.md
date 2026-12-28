# Threat model

Who could get at the memories, what stops them, and what does not. The app protects a single user
on their own computer. It is not a server for several people.

## What is worth protecting

1. The live picture of the camera and the sound of the microphone
2. Saved pictures, and when things and people were in view
3. The ability to turn on the camera, change settings or delete memories

## 1. A malicious web page in your browser

Any page can send requests to `127.0.0.1`. In version 0.1, every website could delete the memories.

| Attack | What stops it |
|---|---|
| Sending commands to the API | Requests whose `Origin` or `Sec-Fetch-Site` names another site are refused. That includes other ports of this computer |
| Reading answers, pictures or the live view | The same check, for WebSocket connections too. There are no CORS headers, and `Cross-Origin-Resource-Policy` is `same-origin` |
| DNS rebinding: a domain of the attacker that points to `127.0.0.1` | The `Host` header must be `127.0.0.1` or `localhost`, with the right port |
| Showing the app in a hidden frame to steal clicks | `frame-ancestors 'none'` |
| Injecting scripts | A content security policy allows only the app's own files, and React escapes text |
| Attacking from the network | The server listens only on `127.0.0.1`, and no setting changes that |

**What remains:** a browser extension that may read all pages can read this one too.

## 2. Another person or program on the same computer

**There is no password.** While the app is running, any program on the computer can use its API,
even if it belongs to another user who is logged in. It could look through the camera or delete
memories.

The data folder has the normal permissions of your user account. The app does not restrict them
further. Programs that you start can always read your files.

**What to do:** do not run the app on a computer that you share with people you do not trust, and
close it when you do not need it.

## 3. A stolen or lost computer

Pictures and database are **not encrypted**. Whoever has the disk can read them.

**What to do:** turn on the encryption of the system, which is BitLocker or device encryption on
Windows and LUKS on Ubuntu. Shorter retention also limits the loss. The app does not encrypt by
itself, because a key stored next to the data would not protect it.

## 4. A tampered model or package

| Attack | What stops it |
|---|---|
| A model is replaced on the download server or on the way | The SHA-256 of every file is in [`models/manifest.toml`](../models/manifest.toml), and a different file is refused |
| A model on the disk is changed later | The SHA-256 is checked again whenever the model is loaded |
| A model that runs code | Only ONNX files, a tokenizer and text files are loaded. No Python pickle files, which can run code |
| A dependency is replaced | `uv.lock` pins the version and hash of every package. CI looks for known vulnerabilities and pins its own actions |

**What remains:** the checksums prove that a file is the one we chose, not that it is harmless. Someone
who can change files in your account can change the app itself. ONNX Runtime and OpenCV parse complex
files, so faults in them are possible.

## 5. Leaks by accident

| Leak | What stops it |
|---|---|
| Libraries that report usage | The telemetry of ONNX Runtime is turned off, see [privacy design](PRIVACY_DESIGN.md#what-leaves-the-computer) |
| Private content in logs | Images, questions and transcripts are not logged. A log can contain the path of the data folder, which may include your user name |
| Private content in the repository | `.gitignore` covers pictures, audio, databases and models. CI scans pull requests for secrets |
| Saving without noticing | A sign on every page shows whether the camera is on and saving. Voice can turn the camera off, but never on, and can never delete |

## Not covered

- An attacker with administrator rights, or malware on your computer
- Tricks to fool the models, such as printed patterns that hide an object or a face
- Someone who uses the app to secretly film others. The app cannot prevent that

## Reporting a problem

Please do not open a public issue for a vulnerability. Contact the project owner through the
[GitHub profile](https://github.com/Karthik0000007), and do not attach private pictures.
