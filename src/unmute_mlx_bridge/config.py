"""Environment-driven configuration for the STT and TTS servers.

Follows the same `@dataclass(frozen=True)` + `from_env()` convention used by
`puter/services/stt-shim` (`puter_stt_shim/config.py`).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal, cast


TtsDeliveryMode = Literal["streaming", "buffered_turn"]
LogFormat = Literal["json", "text"]


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError as exc:
        # `float("abc")` on its own raises `ValueError: could not convert
        # string to float: 'abc'`, which never names the offending
        # environment variable -- surfaced as-is, an operator debugging a bad
        # deploy config sees an error with no idea which of several env vars
        # is malformed (RAV-1552).
        raise ValueError(f"{name} must be a valid float, got {value!r}") from exc


def _env_optional_int(name: str) -> int | None:
    value = os.getenv(name)
    return int(value) if value else None


def _env_positive_int(name: str, default: int) -> int:
    """Same rationale as `_env_float` (RAV-1552): a bad value must name the
    offending environment variable rather than surface a bare `ValueError:
    invalid literal for int()`. Also rejects a syntactically valid but
    non-positive value (`0`, a negative number) -- used for
    `UNMUTE_MLX_CACHE_LIMIT_MB` (RAV-2057), where `0` or negative would be
    silently nonsensical as a cache-size bound.
    """
    value = os.getenv(name)
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid integer, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer, got {parsed}")
    return parsed


@dataclass(frozen=True)
class SttConfig:
    """Runtime configuration for `unmute-mlx-stt`.

    Mirrors the shape of `moshi-server`'s `stt.toml` (`[modules.asr]`), but the
    only fields that matter to us are the ones that change model behavior; MLX
    weight loading takes care of the rest via `hf_repo`.
    """

    host: str
    port: int
    hf_repo: str
    quantize_bits: int | None
    max_steps: int
    asr_delay_in_tokens: int | None
    """If unset, derived from the downloaded model's `stt_config.audio_delay_seconds`
    (falls back to 6, matching the real `kyutai/stt-1b-en_fr-candle` `stt.toml`)."""
    authorized_ids: frozenset[str]
    log_level: str
    log_format: LogFormat = "text"
    max_recv_queue: int = 1024
    """Maximum WebSocket receive queue depth (messages). Bounds backlog of audio frames."""
    max_input_frame_samples: int = 48_000
    """Maximum samples in a single Audio message. Frames exceeding this are rejected."""
    log_transcripts: bool = False
    """Gate full transcript text in structured logs.

    Default ``False`` (safe for general use). Set ``STT_LOG_TRANSCRIPTS=true``
    only for the private canary where Nate explicitly approved full transcript
    logging.

    **Sampled once at process startup** (via :meth:`from_env`).  Changing the
    environment variable after the process starts has no effect; a process
    restart is required.  This is intentionally different from the Unmute client
    ``UNMUTE_LOG_TRANSCRIPTS`` flag, which is evaluated at each session start.
    """
    mlx_cache_limit_mb: int = 1024
    """Bound on MLX's Metal buffer cache, in megabytes (RAV-2057).

    MLX's buffer cache (checked against the installed mlx 0.26.5) is
    unbounded by default, so per-frame temporaries of varying shape
    accumulate for the life of the process -- observed as a 17 GB process
    footprint on Odin after 3 days serving a 2.4 GB model. Applied via
    `mx.set_cache_limit`/`mx.set_memory_limit` at model-load time (see
    `stt/engine.py::SttModelBundle.load`) and released per-session via
    `mx.clear_cache()` at session teardown (see `stt/engine.py::SttSession.
    teardown`). Shares its env var name (`UNMUTE_MLX_CACHE_LIMIT_MB`) with
    `TtsConfig` -- both engines run in separate processes, so one shared
    knob still gives each its own effective per-process limit.
    """
    max_sessions: int = 4
    """Maximum concurrent WebSocket sessions admitted before rejecting with 'no free channels'."""
    max_active: int = 2
    """Maximum sessions stepping at once (with audio queued). Derived from measured RTF."""

    @classmethod
    def from_env(cls) -> SttConfig:
        authorized_ids = os.getenv("STT_AUTHORIZED_IDS", "public_token")
        return cls(
            host=os.getenv("STT_HOST", "127.0.0.1"),
            port=_env_int("STT_PORT", 8090),
            hf_repo=os.getenv("STT_HF_REPO", "kyutai/stt-1b-en_fr-candle"),
            quantize_bits=_env_optional_int("STT_QUANTIZE_BITS"),
            max_steps=_env_int("STT_MAX_STEPS", 32_768),
            asr_delay_in_tokens=_env_optional_int("STT_ASR_DELAY_IN_TOKENS"),
            authorized_ids=frozenset(
                x.strip() for x in authorized_ids.split(",") if x.strip()
            ),
            log_level=os.getenv("STT_LOG_LEVEL", "INFO"),
            log_format=cast(LogFormat, os.getenv("STT_LOG_FORMAT", "text")),
            max_recv_queue=_env_int("STT_MAX_RECV_QUEUE", 1024),
            max_input_frame_samples=_env_int("STT_MAX_INPUT_FRAME_SAMPLES", 48_000),
            log_transcripts=os.getenv("STT_LOG_TRANSCRIPTS", "").lower() in ("1", "true", "yes"),
            mlx_cache_limit_mb=_env_positive_int("UNMUTE_MLX_CACHE_LIMIT_MB", 1024),
            max_sessions=_env_positive_int("STT_MAX_SESSIONS", 4),
            max_active=_env_positive_int("STT_MAX_ACTIVE", 2),
        )


@dataclass(frozen=True)
class TtsConfig:
    """Runtime configuration for `unmute-mlx-tts`.

    Mirrors `moshi-server`'s `tts.toml` (`[modules.tts_py]`).
    """

    host: str
    port: int
    hf_repo: str
    voice_repo: str
    default_voice: str
    quantize_bits: int | None
    max_gen_length: int
    authorized_ids: frozenset[str]
    log_level: str
    log_format: LogFormat = "text"
    n_q: int = 24
    cfg_coef: float = 2.0
    """Session-default classifier-free-guidance conditioning strength, applied
    when a client omits the per-query ``cfg_alpha`` override.

    Defaults to ``2.0``, matching upstream `moshi-server`'s `tts.toml`
    (``[modules.tts_py.py] cfg_coef = 2.0``). Production Unmute itself passes
    ``cfg_alpha=1.5`` (`unmute/tts/voices.py`). The engine's own hardcoded
    ``1.0`` predecessor renders voices nearly flat and was never an upstream
    value. Validated at model-load time against the loaded model's
    ``valid_cfg_conditionings`` (see ``tts/engine.py::TtsModelBundle.load``);
    an unsupported value fails loudly at startup rather than silently
    clamping.
    """
    delivery_mode: TtsDeliveryMode = "streaming"
    max_buffered_chars: int = 4096
    max_buffered_audio_seconds: float = 60.0
    log_transcripts: bool = False
    """Gate full TTS text in structured logs.

    Default ``False`` (safe for general use). Set ``TTS_LOG_TRANSCRIPTS=true``
    only for the private canary where Nate explicitly approved full transcript
    logging.

    **Sampled once at process startup** (via :meth:`from_env`).  Changing the
    environment variable after the process starts has no effect; a process
    restart is required.  This is intentionally different from the Unmute client
    ``UNMUTE_LOG_TRANSCRIPTS`` flag, which is evaluated at each session start.
    """
    mlx_cache_limit_mb: int = 1024
    """Bound on MLX's Metal buffer cache, in megabytes (RAV-2057). See
    `SttConfig.mlx_cache_limit_mb` for the full rationale and the shared
    `UNMUTE_MLX_CACHE_LIMIT_MB` env var; applied via `tts/engine.py::
    TtsModelBundle.load` and released via `tts/engine.py::TtsSession.
    teardown`.
    """

    @classmethod
    def from_env(cls) -> TtsConfig:
        authorized_ids = os.getenv("TTS_AUTHORIZED_IDS", "public_token")
        delivery_mode = os.getenv("TTS_DELIVERY_MODE", "streaming")
        if delivery_mode not in ("streaming", "buffered_turn"):
            raise ValueError(
                "TTS_DELIVERY_MODE must be 'streaming' or 'buffered_turn'"
            )
        max_buffered_chars = _env_int("TTS_MAX_BUFFERED_CHARS", 4096)
        if max_buffered_chars <= 0:
            raise ValueError("TTS_MAX_BUFFERED_CHARS must be positive")
        max_buffered_audio_seconds = _env_float(
            "TTS_MAX_BUFFERED_AUDIO_SECONDS", 60.0
        )
        if max_buffered_audio_seconds <= 0:
            raise ValueError(
                "TTS_MAX_BUFFERED_AUDIO_SECONDS must be positive"
            )
        cfg_coef = _env_float("TTS_CFG_COEF", 2.0)
        if not math.isfinite(cfg_coef) or cfg_coef <= 0:
            # Cheap, model-independent validation that can run before any
            # Hugging Face download: this only rejects a structurally
            # nonsensical value (NaN/inf/<=0). Whether `cfg_coef` is one of
            # the *specific* values this model supports still requires the
            # loaded model's `valid_cfg_conditionings`
            # (`tts/engine.py::TtsModelBundle.load`) -- deriving that set
            # from the model's small `config.json` alone, before downloading
            # weights, was investigated and is not done in this change; see
            # the RAV-1552 report for why (`valid_cfg_conditionings` reads
            # off the loaded `Lm`'s condition provider, and reordering the
            # download/construction sequence in `TtsModelBundle.load` to
            # validate before the heavy weight downloads could not be
            # verified against real MLX weights in this environment).
            raise ValueError(
                f"TTS_CFG_COEF must be a positive finite number, got {cfg_coef}"
            )
        return cls(
            host=os.getenv("TTS_HOST", "127.0.0.1"),
            port=_env_int("TTS_PORT", 8089),
            hf_repo=os.getenv("TTS_HF_REPO", "kyutai/tts-1.6b-en_fr"),
            voice_repo=os.getenv("TTS_VOICE_REPO", "kyutai/tts-voices"),
            default_voice=os.getenv(
                # Nate's blind-audition pick (RAV-1613). `p329_022.wav` is
                # VCTK speaker p329, served from `unmute-prod-website/` but
                # licensed CC BY 4.0 (sourced from VCTK, not one of that
                # directory's own CC0 recordings -- see `kyutai/tts-voices`'
                # README: "p329_022.wav: comes from VCTK, so CC BY 4.0").
                # Commercially safe with attribution (see NOTICE), not CC0 --
                # a deliberate deviation from upstream `moshi-server`'s own
                # default (`rust/moshi-server/tts.py`'s
                # `Config.default_voice`, `unmute-prod-website/
                # default_voice.wav`, CC0), made because Nate's own listening
                # preferred this voice. The previous default (`expresso/...`)
                # is CC BY-NC 4.0 -- non-commercial only -- and must be an
                # explicit opt-in, not what a new deployment gets with no
                # configuration at all. See README.md's "Voice licensing"
                # section for the full per-directory licensing breakdown.
                "TTS_DEFAULT_VOICE",
                "unmute-prod-website/p329_022.wav",
            ),
            quantize_bits=_env_optional_int("TTS_QUANTIZE_BITS"),
            max_gen_length=_env_int("TTS_MAX_GEN_LENGTH", 30_000),
            authorized_ids=frozenset(
                x.strip() for x in authorized_ids.split(",") if x.strip()
            ),
            log_level=os.getenv("TTS_LOG_LEVEL", "INFO"),
            log_format=cast(LogFormat, os.getenv("TTS_LOG_FORMAT", "text")),
            n_q=_env_int("TTS_N_Q", 24),
            cfg_coef=cfg_coef,
            delivery_mode=cast(TtsDeliveryMode, delivery_mode),
            max_buffered_chars=max_buffered_chars,
            max_buffered_audio_seconds=max_buffered_audio_seconds,
            log_transcripts=os.getenv("TTS_LOG_TRANSCRIPTS", "").lower() in ("1", "true", "yes"),
            mlx_cache_limit_mb=_env_positive_int("UNMUTE_MLX_CACHE_LIMIT_MB", 1024),
        )
