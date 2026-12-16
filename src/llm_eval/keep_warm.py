from dataclasses import dataclass
from datetime import datetime, timedelta
from threading import Event, Thread
from contextlib import contextmanager


@contextmanager
def scheduler(warmer, interval):
    if interval <= 0:
        raise ValueError("interval must be positive")
    stop = Event()
    worker = None
    if warmer and warmer.enabled:
        worker = Thread(target=warmer.run, args=(stop, interval), daemon=True)
        worker.start()
    try:
        yield
    finally:
        stop.set()
        if worker:
            worker.join()


@dataclass
class KeepWarm:
    ping: object
    enabled: bool = False
    start_hour: int = 8
    end_hour: int = 18
    idle_limit: timedelta = timedelta(minutes=30)
    last_activity: datetime | None = None
    savings: float = 0
    spend: float = 0

    @property
    def roi(self):
        return self.savings / self.spend if self.spend else None

    def tick(self, now):
        if not self.enabled:
            return False
        if self.roi is not None and self.roi < 1:
            self.enabled = False
            return False
        if self.last_activity is None or now - self.last_activity >= self.idle_limit:
            return False
        if (now.hour - self.start_hour) % 24 >= (self.end_hour - self.start_hour) % 24:
            return False
        self.spend += self.ping()
        if self.roi is not None and self.roi < 1:
            self.enabled = False
        return True

    def run(self, stop: Event, interval_seconds=300):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        while self.enabled and not stop.wait(interval_seconds):
            self.tick(datetime.now().astimezone())
