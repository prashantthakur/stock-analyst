"""Print a line when an agent or tool starts and when it finishes (or fails)."""
import functools
import time

_MAX_ARG_CHARS = 200


def _short(value) -> str:
    text = repr(value)
    return text if len(text) <= _MAX_ARG_CHARS else text[:_MAX_ARG_CHARS] + "..."


def logged(fn):
    """Wrap fn so each call prints its name and arguments, then its duration or error."""
    name = fn.__name__

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        arguments = ", ".join([_short(a) for a in args] + [f"{k}={_short(v)}" for k, v in kwargs.items()])
        print(f"[call] {name}({arguments})", flush=True)
        started = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            print(f"[error] {name} failed after {time.perf_counter() - started:.1f} s: {exc}", flush=True)
            raise
        print(f"[done] {name} in {time.perf_counter() - started:.1f} s", flush=True)
        return result

    return wrapper
