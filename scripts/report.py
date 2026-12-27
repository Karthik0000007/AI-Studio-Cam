"""Writes measured results into a document, between two marker comments."""

import platform
from pathlib import Path

import psutil


def write_section(document: Path, name: str, content: str) -> None:
    text = document.read_text(encoding="utf-8")
    begin, end = f"<!-- begin {name} -->\n", f"<!-- end {name} -->"
    if begin not in text or end not in text:
        raise ValueError(f"{document} has no section {name}")
    before, rest = text.split(begin, 1)
    after = rest.split(end, 1)[1]
    document.write_text(
        f"{before}{begin}{content.strip()}\n{end}{after}", encoding="utf-8", newline="\n"
    )


def machine() -> str:
    """Name the hardware without the name of the computer or its user."""
    memory = round(psutil.virtual_memory().total / 1024**3)
    cores = f"{psutil.cpu_count(logical=False)} cores, {psutil.cpu_count()} threads"
    return f"{_processor()} ({cores}), {memory} GB RAM, {platform.system()} {platform.release()}"


def _processor() -> str:
    if platform.system() == "Windows":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.machine()


def peak_memory_mb() -> float:
    """Return the highest memory use of this process so far."""
    if platform.system() == "Windows":
        return float(psutil.Process().memory_info().peak_wset) / 1024**2
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
