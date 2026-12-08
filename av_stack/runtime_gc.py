"""Keep long-lived model graphs out of cyclic scans during opt-in driving.

Reference counting and cyclic collection of new objects remain active. The
permanent generation is owned only when no caller already froze a heap, and is
restored after the vehicle/recorder have stopped. No control/source gate changes.
"""
import gc


class RuntimeGcEpoch:
    def __init__(self,enabled):
        self.enabled=bool(enabled)
        self.owns_freeze=False
        self.started=False

    def start(self):
        if self.started:return
        self.started=True
        if not self.enabled or not gc.isenabled() or gc.get_freeze_count()!=0:return
        # Collect once while parked. Old model/module objects remain live but
        # need not be scanned on every incremental cyclic collection.
        gc.collect()
        self.owns_freeze=True
        try:gc.freeze()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.owns_freeze:
            self.owns_freeze=False
            gc.unfreeze()
