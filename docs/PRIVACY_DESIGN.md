# Privacy design

What AI Studio Cam records, why, where it goes and how to get rid of it. This is a design note
for users and developers. It is not legal advice and does not show compliance with any law.

## In short

- Everything stays on your computer. There is no account, no cloud service and no usage tracking.
- Saving is off until you turn it on. The live view works without it.
- Faces are pixelated before a picture is saved, but **some faces are missed**.
- Saved pictures are **not encrypted**.
- Memories are deleted after 7 days, or earlier when the pictures use more than 2 GB.

## What is recorded

| Data | Purpose | Where | When it is deleted |
|---|---|---|---|
| Pictures (JPEG), with faces pixelated | To show you what was there | `snapshots/` | With the memory |
| Time, reason, objects and their positions, number of pixelated faces | To search | `memory.db` | With the memory |
| A list of numbers that describes the whole picture | To search by description | `memory.db` | With the memory |
| When each kind of object was first and last in view, including `person` | To answer "when did I last see…?" | `memory.db` | After the same number of days, or with **Delete everything** |
| Your choices in Settings | To keep them | `memory.db` | When you delete the file |
| Technical messages, such as "saved memory" with its time and random ID | To find faults | `logs/` | The oldest are overwritten after about 20 MB |

These are in the data folder of your user account, which **Settings** shows. `AISC_DATA_DIR`
changes it. The browser stores only the fact that you have read the explanation about saving.

## What is not recorded

- **The live view.** It is not pixelated, but it exists only in memory and in your browser window.
- **Sound.** With the optional voice part, the microphone is on between two presses of a button, for
  at most 10 seconds. The recording is turned into text in memory and then dropped.
- **Your questions.** What you type or say is not stored or written to the log.
- **Who is in a picture.** There is no face recognition and no tracking of people. The positions of
  faces are used to pixelate them and are not kept.

## What leaves the computer

Nothing, unless you start it. Only `aisc models fetch` uses the network. It downloads the models
from GitHub and Hugging Face, which see your IP address, as with any download. The web interface
loads nothing from other sites.

ONNX Runtime, the library that runs the models, sends usage events to Microsoft by default. The app
turns that off before loading it. This was checked on Ubuntu by watching the connections of the
running app: the library alone contacted a server after 9 seconds, and the app contacted none.

**Export everything** makes a zip file with all pictures. The app does not delete that copy.

## How a picture is saved

1. Something appears, disappears or changes, or you press **Save this picture**.
2. YuNet looks for faces. Each one, with a margin of a quarter of its size, is reduced to 8 x 8
   blocks. Masking is on by default, and you can turn it off in Settings.
3. Only the pixelated picture is written to disk and described for the search.

If the face model is missing or fails, pictures in which a person was detected are not saved, and
the app says so.

## Deletion

- You can delete one memory, or everything in Settings. Both work while saving is off.
- A deleted memory cannot be found again. The app checks every hour, and when it starts, for
  memories that are too old.
- The database overwrites what it deletes. Pictures are deleted like any other file, so special
  tools may recover them, especially from a backup.

## Limits

- **Masking misses faces.** Its authors report an average precision of 0.88 for easy and 0.75 for
  difficult faces on the WIDER FACE set. Small, turned, covered or badly lit faces are missed more
  often. We tested sizes with one frontal portrait: at 1280 x 720, a face was found from 20 to 600
  pixels high. At 1920 x 1080, a face that nearly filled the picture was missed.
- **A person can be recognised without a face**, by clothes, posture, a room or a name on a letter.
- **Two misses add up.** If the face model is missing *and* the detector overlooks a person, the
  picture is saved as it is.
- **Memories get old only while the app runs.** If you stop using it, delete them yourself.
- **Other people** in front of the camera do not see the sign in the app. Tell them, and do not
  use the app to watch people. It was not made for monitoring employees, customers or tenants.
- Other programs and users of the same computer are covered in the
  [threat model](THREAT_MODEL.md).

## Personal information in Japan

A picture in which a person can be recognised can be personal information (個人情報) under the
Act on the Protection of Personal Information (APPI, 個人情報保護法). Pixelating faces lowers that
risk but does not remove it. Most duties of the act apply to businesses that handle personal
information, so ask a specialist before you use this app in a business.

### The 2026 amendment

An amendment of the APPI (Act No. 56 of 2026) was enacted on 10 July and promulgated on
17 July 2026. Its main provisions come into force within two years, on a date set by cabinet order.
Among other things, it adds rules for facial-feature data (特定生体個人情報): people must be informed
beforehand, the data cannot be given to third parties under the opt-out rule, and people get a
wider right to have its use stopped.

According to the Personal Information Protection Commission (PPC), this means features extracted from
a face so that software can identify the person, and not a plain photo of a face.

**The app creates no such data:**

- YuNet only answers *where* a face is. The app uses that to destroy detail and then drops it.
- The numbers from SigLIP2 describe a whole picture, after pixelation, so that it can be compared
  with words. They are not made from faces and are not used to identify anyone.
- There is no list of known people and nothing that compares two faces.

If you turn masking off, faces are in the pictures and influence those numbers. The app still
does not extract or compare the features of a face.

The cabinet order and the detailed rules were still being prepared when this was checked on
27 December 2026, so check the PPC site for news:

- [The 2026 amendment](https://www.ppc.go.jp/personalinfo/legal/r8kaiseihogohou)
- [Next steps after the amendment, 31 July 2026](https://www.ppc.go.jp/files/pdf/260731_kongonotorikumi.pdf)
- [Basic approach, 16 September 2026](https://www.ppc.go.jp/files/pdf/260916_kihonntekinakanngaekatanitsuite_1.pdf)
- [Details under discussion, 25 November 2026](https://www.ppc.go.jp/files/pdf/261125_gutaitekinanaiyounitsuite_1.pdf)
