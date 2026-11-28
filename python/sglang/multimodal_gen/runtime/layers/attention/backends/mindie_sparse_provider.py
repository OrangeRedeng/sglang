# SPDX-License-Identifier: Apache-2.0
"""Optional MindIE sparse provider with explicit installed-API diagnostics."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import inspect


def provider_version():
    try:
        return version("mindiesd")
    except PackageNotFoundError:
        return "unknown"


@lru_cache(maxsize=1)
def load_sparse_attention():
    try:
        from mindiesd import sparse_attention
    except ImportError as error:
        raise ImportError(
            "MindIE-SD sparse attention was selected but its provider is unavailable; native FA does not require it"
        ) from error
    if not callable(sparse_attention):
        raise ImportError("mindiesd.sparse_attention must be callable")
    return sparse_attention


def execute_sparse(query, key, value, **options):
    provider = load_sparse_attention()
    try:
        signature = inspect.signature(provider)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        try:
            signature.bind(query, key, value, **options)
        except TypeError as error:
            raise RuntimeError(
                f"Installed MindIE-SD {provider_version()} sparse API is incompatible with requested {options.get('sparse_type')}/{options.get('precision')}: {error}"
            ) from error
    # Do not remove unknown arguments, retry another precision or fall back to
    # dense: those would silently change the requested experimental lane.
    return provider(query, key, value, **options)
