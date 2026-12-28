"""Errors with a stable ``code`` that the interface translates."""

from typing import ClassVar


class AiscError(Exception):
    code: ClassVar[str] = "internal_error"


class CameraUnavailable(AiscError):
    code = "camera_unavailable"


class CameraDisconnected(AiscError):
    code = "camera_disconnected"


class SourceEnded(AiscError):
    code = "source_ended"


class ModelMissing(AiscError):
    code = "model_missing"


class ModelCorrupt(AiscError):
    code = "model_corrupt"


class StorageFull(AiscError):
    code = "storage_full"


class NotFound(AiscError):
    code = "not_found"


class InvalidSetting(AiscError):
    code = "invalid_setting"


class DownloadFailed(AiscError):
    code = "download_failed"


class StorageUnavailable(AiscError):
    code = "storage_unavailable"


class ProviderUnavailable(AiscError):
    code = "provider_unavailable"


class StorageDamaged(AiscError):
    code = "storage_damaged"


class FaceMaskingUnavailable(AiscError):
    code = "face_masking_unavailable"


class MemoryBusy(AiscError):
    code = "memory_busy"


class MemoryDisabled(AiscError):
    code = "memory_disabled"


class InvalidRequest(AiscError):
    code = "invalid_request"


class RequestRefused(AiscError):
    code = "request_refused"


class PortInUse(AiscError):
    code = "port_in_use"


class VoiceNotInstalled(AiscError):
    code = "voice_not_installed"
