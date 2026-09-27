"""Shared helper for bounding MLX's Metal buffer cache (RAV-2057).

MLX's buffer cache (checked against the installed mlx 0.26.5) is unbounded by
default: it keeps every Metal buffer it has ever allocated around for reuse,
so per-frame temporaries of varying shape accumulate for the life of the
process instead of being released back to the OS. This was observed on Odin
as a 17 GB `unmute-mlx-stt` process footprint after 3 days serving a 2.4 GB
model (`kyutai/stt-1b-en_fr`), with `footprint -p` attributing all 17 GB to
the `IOAccelerator` (Metal buffers) category.

`mx.set_cache_limit` bounds that growth in bytes, and `mx.clear_cache()`
releases whatever has accumulated once a session ends. Kept as a tiny shared
helper (rather than duplicated per-engine) so `stt/engine.py` and
`tts/engine.py` apply the exact same limit and emit the same shaped startup
log line.

Deliberately does **not** also call `mx.set_memory_limit`: that bounds the
working-set *guideline* MLX uses during graph evaluation itself, not the
reusable buffer cache -- when active memory exceeds it, MLX's scheduler waits
before allocating more, on the (documented) assumption that RAM/swap is
otherwise about to run out. The STT model's weights alone are already 2.4 GB,
so a `limit_mb` sized for the *cache* (default 1 GB) would leave the memory
limit permanently exceeded, and every frame's evaluation would pay a
scheduler wait for no reason -- the actual problem here is the unbounded
buffer cache, not working-set size.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_BYTES_PER_MB = 1024 * 1024


def apply_mlx_cache_limit(limit_mb: int, *, component: str) -> None:
    """Bound MLX's Metal buffer cache to `limit_mb` megabytes and log it.

    Deferred `mlx.core` import for the same reason as `stt/engine.py`/
    `tts/engine.py`: this module must stay importable on platforms without
    MLX, so it is only ever called from inside `SttModelBundle.load`/
    `TtsModelBundle.load`, never at import time.

    `component` is a short label ("stt"/"tts") so the two engines' startup
    logs stay distinguishable, matching every other startup log line in
    those modules (e.g. ``"stt: model ready in ..."``).
    """
    import mlx.core as mx

    limit_bytes = limit_mb * _BYTES_PER_MB
    mx.set_cache_limit(limit_bytes)
    # Deliberately not calling `mx.set_memory_limit` here -- see this
    # module's docstring: it bounds working-set size, not the buffer cache,
    # and setting it to a cache-sized value would leave it permanently
    # exceeded once model weights alone exceed `limit_mb`.
    logger.info(
        "%s: mlx cache limit set to %d MB (%d bytes)",
        component,
        limit_mb,
        limit_bytes,
    )
