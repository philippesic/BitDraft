import threading
import time


class Monotonic:
    def now(self) -> float:
        return time.monotonic()


def now() -> float:
    return time.monotonic()


def pause(seconds: float) -> None:
    time.sleep(seconds)


def wait_or_stop(seconds: float, stop_event: threading.Event | None = None) -> bool:
    if seconds <= 0:
        return bool(stop_event is not None and stop_event.is_set())
    if stop_event is None:
        time.sleep(seconds)
        return False
    return stop_event.wait(timeout=seconds)


def cuda_sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
