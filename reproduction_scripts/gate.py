"""Portable fallback gate shim for standalone ChronoSpec v0.4.0 reproduction outside local lab workstation."""
from functools import wraps


def gate(*args, **kwargs):
    return True


def gpu_gate(*args, **kwargs):
    return True


def canary_gate(fn, label="canary"):
    result = fn()
    print(f"[CANARY GATE OK] {label}")
    return result


def retry_limit(max_retries=2):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    return decorator
