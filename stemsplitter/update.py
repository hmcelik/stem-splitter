"""Asks GitHub once a day whether a newer version is out."""
from __future__ import annotations

import json
import re
import time

from PySide6.QtCore import QObject, QSettings, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from . import __version__

LATEST = "https://api.github.com/repos/hmcelik/stem-splitter/releases/latest"
DAY = 24 * 60 * 60


def parse(version: str) -> tuple[int, ...]:
    """(0, 5, 0) for "v0.5.0" or "0.5.0", and () for anything else."""
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", version)
    return tuple(map(int, m.groups())) if m else ()


class UpdateCheck(QObject):
    """Emits the version when it is newer than this one, and stays silent when anything goes wrong.
    The answer is remembered, so starting the app again the same day doesn't ask again."""
    found = Signal(str)

    def __init__(self, settings: QSettings, parent: QObject | None = None):
        super().__init__(parent)
        self.settings = settings
        self._net: QNetworkAccessManager | None = None

    @property
    def enabled(self) -> bool:
        return str(self.settings.value("update_check", True)).lower() in ("true", "1")

    def set_enabled(self, on: bool):
        self.settings.setValue("update_check", on)

    def start(self):
        if not self.enabled:
            return
        self._report()
        try:
            age = time.time() - float(self.settings.value("update_asked", 0))
        except (TypeError, ValueError):
            age = DAY
        if 0 <= age < DAY:
            return
        self._net = self._net or QNetworkAccessManager(self)
        request = QNetworkRequest(QUrl(LATEST))
        request.setRawHeader(b"User-Agent", b"StemSplitter")        # GitHub refuses requests without one
        request.setRawHeader(b"Accept-Language", b"en")             # Qt would send the system's language
        request.setTransferTimeout(10_000)
        reply = self._net.get(request)
        reply.finished.connect(lambda: self._on_reply(reply))

    def _on_reply(self, reply: QNetworkReply):
        reply.deleteLater()
        if reply.attribute(QNetworkRequest.HttpStatusCodeAttribute) is None:
            return                              # no connection: try again at the next start
        self.settings.setValue("update_asked", time.time())
        if reply.error() != QNetworkReply.NoError:
            return
        try:
            version = json.loads(bytes(reply.readAll()))["tag_name"]
            numbers = parse(version)
        except (ValueError, KeyError, TypeError):
            return
        if numbers:
            self.settings.setValue("update_latest", ".".join(map(str, numbers)))
            self._report()

    def _report(self):
        latest = str(self.settings.value("update_latest", ""))
        if self.enabled and parse(latest) > parse(__version__):
            self.found.emit(latest)
