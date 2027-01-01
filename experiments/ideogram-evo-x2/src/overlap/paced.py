from collections import deque
import time
import torch


def enable(obj, depth=5):
    # Keep several blocks queued while the host sleeps. The final wall
    # timer still synchronizes the whole pipeline and includes every wait.
    events = deque()

    def wrap(fn):
        def forward(x, mask, rope, adaln):
            if len(events) >= depth:
                event = events.popleft()
                while not event.query():
                    time.sleep(0.003)
            out = fn(x, mask, rope, adaln)
            end = torch.cuda.Event()
            end.record()
            events.append(end)
            return out

        return forward

    obj.clean_fns = [wrap(f) for f in obj.clean_fns]
