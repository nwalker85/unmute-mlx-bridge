"""Unit tests for RAV-2057's MLX cache-limit helper and session teardown.

`mlx.core` is mocked throughout (via `sys.modules`) rather than imported for
real: these tests must run on portable CI, which has no MLX installed, and
must assert the exact byte-level calls the helper makes without depending on
real Metal buffer behavior.
"""

from __future__ import annotations

import sys
import types

import pytest


class _FakeMx:
    """Records calls the way a real `mlx.core` module would receive them.

    `set_memory_limit` is present here (unlike `apply_mlx_cache_limit`,
    which must never call it -- see that module's docstring) precisely so a
    test can assert it stays untouched even though the real `mlx.core` API
    does expose it.
    """

    def __init__(self) -> None:
        self.cache_limit_calls: list[int] = []
        self.memory_limit_calls: list[int] = []
        self.clear_cache_calls: int = 0

    def set_cache_limit(self, limit: int) -> int:
        self.cache_limit_calls.append(limit)
        return 0

    def set_memory_limit(self, limit: int) -> int:
        self.memory_limit_calls.append(limit)
        return 0

    def clear_cache(self) -> None:
        self.clear_cache_calls += 1


@pytest.fixture
def fake_mlx_core(monkeypatch):
    """Installs a fake `mlx`/`mlx.core` in `sys.modules` so `import mlx.core
    as mx` resolves to a fake we can assert against, on any platform."""
    fake_mx = _FakeMx()
    fake_mlx_pkg = types.ModuleType("mlx")
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    return fake_mx


def test_apply_mlx_cache_limit_sets_cache_limit_in_bytes(fake_mlx_core):
    from unmute_mlx_bridge.mlx_cache import apply_mlx_cache_limit

    apply_mlx_cache_limit(512, component="stt")

    assert fake_mlx_core.cache_limit_calls == [512 * 1024 * 1024]


def test_apply_mlx_cache_limit_never_touches_memory_limit(fake_mlx_core):
    """`set_memory_limit` bounds MLX's working-set guideline, not the buffer
    cache -- setting it to a cache-sized value would leave it permanently
    exceeded once model weights alone exceed that size (STT weights are
    2.4 GB; the default cache limit is 1 GB), paying a scheduler wait on
    every graph evaluation for no reason. `apply_mlx_cache_limit` must never
    call it, even though the installed mlx exposes it.
    """
    from unmute_mlx_bridge.mlx_cache import apply_mlx_cache_limit

    apply_mlx_cache_limit(512, component="stt")

    assert fake_mlx_core.memory_limit_calls == []


def test_apply_mlx_cache_limit_logs_effective_limit_at_info(fake_mlx_core, caplog):
    from unmute_mlx_bridge.mlx_cache import apply_mlx_cache_limit

    with caplog.at_level("INFO", logger="unmute_mlx_bridge.mlx_cache"):
        apply_mlx_cache_limit(1024, component="stt")

    assert any(
        "1024" in record.message and "stt" in record.message
        for record in caplog.records
    )


def test_stt_session_teardown_clears_mlx_cache(fake_mlx_core):
    """`SttSession.teardown` must call `mx.clear_cache()` and nothing else --
    called unbound (with a bare placeholder `self`) because it reads no
    session state, only releases the process-wide MLX cache.
    """
    from unmute_mlx_bridge.stt.engine import SttSession

    SttSession.teardown(object())

    assert fake_mlx_core.clear_cache_calls == 1


def test_tts_session_teardown_clears_mlx_cache(fake_mlx_core):
    from unmute_mlx_bridge.tts.engine import TtsSession

    TtsSession.teardown(object())

    assert fake_mlx_core.clear_cache_calls == 1
