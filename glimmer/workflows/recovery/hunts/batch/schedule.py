from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

Task = TypeVar("Task")
Reply = TypeVar("Reply")


def complete_batch(
    tasks: Sequence[Task],
    slots: int,
    complete: Callable[[Task], Reply],
    budget: Callable[[Task], int] | None = None,
) -> list[Reply]:
    order = list(range(len(tasks)))
    if budget is not None:
        order.sort(key=lambda i: budget(tasks[i]))
    replies: dict[int, Reply] = {}
    with ThreadPoolExecutor(slots) as pool:
        width = slots if budget is not None else max(1, len(order))
        for offset in range(0, len(order), width):
            wave = order[offset : offset + width]
            replies.update(zip(wave, pool.map(complete, (tasks[i] for i in wave)), strict=True))
    return [replies[i] for i in range(len(tasks))]
