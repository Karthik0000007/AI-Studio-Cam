"""Decides what a spoken sentence asks for.

Questions are understood like typed ones. Voice can also pause the camera. It can never
delete anything: at most, the app opens the dialog in which the user has to confirm.
"""

import re
from datetime import datetime, tzinfo
from enum import StrEnum

from ai_studio_cam.search.parser import Intent, asks_to_find, normalise, parse


class VoiceAction(StrEnum):
    SEARCH = "search"
    PAUSE_CAMERA = "pause_camera"
    CONFIRM_DELETE_ALL = "confirm_delete_all"
    UNKNOWN = "unknown"


_PAUSE = re.compile(
    r"(?:please )?(?:(?:pause|stop|turn off|switch off)(?: the| my)? (?:camera|recording|video)"
    r"|(?:turn|switch)(?: the| my)? camera off)(?: now)?(?: please)?"
    r"|(?:カメラ|撮影|録画)を?(?:(?:一時)?停止(?:して)?|(?:止め|とめ|切っ|消し|オフにし)て)"
    r"(?:ください|下さい)?"
)
_THINGS = r"(?:memories|pictures|photos|images|snapshots|data)"
_JA_THINGS = r"(?:記憶|写真|画像|データ|思い出)"
_DELETE_ALL = re.compile(
    r"(?:please )?(?:delete|erase|remove|wipe) "
    rf"(?:everything|(?:all )?(?:of )?(?:my |the )?{_THINGS})(?: please)?"
    rf"|(?:{_JA_THINGS}を?)?(?:全部|ぜんぶ|全て|すべて)(?:の{_JA_THINGS})?を?"
    r"(?:消し|けし|削除し|消去し)て(?:ください|下さい)?"
)
_DELETE = re.compile(
    r"\b(?:delete|erase|remove|wipe)\b|消(?:して|す|せ|去|さな)|けし(?:て|た)|けさな|削除"
)


def understand(text: str, now: datetime, tz: tzinfo) -> VoiceAction:
    said = normalise(text)
    if _PAUSE.fullmatch(said):
        return VoiceAction.PAUSE_CAMERA
    if _DELETE_ALL.fullmatch(said):
        return VoiceAction.CONFIRM_DELETE_ALL
    if _DELETE.search(said):
        return VoiceAction.UNKNOWN
    query = parse(text, now, tz)
    is_question = (
        query.intent is not Intent.FIND or query.objects or query.time_range or asks_to_find(said)
    )
    return VoiceAction.SEARCH if is_question else VoiceAction.UNKNOWN
