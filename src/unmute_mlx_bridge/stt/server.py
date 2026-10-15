"""`unmute-mlx-stt`: a `moshi-server`-compatible `/api/asr-streaming` WebSocket server
backed by real MLX inference on Apple Silicon.

Session lifecycle matches the design doc
(`docs/design/architecture.md` §Session
Lifecycle and Cancellation): one WebSocket owns one model session; a second
concurrent connection is rejected with an `Error` and closed rather than queued;
disconnecting cancels inference and releases the slot.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from collections.abc import Callable

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from unmute_mlx_bridge.config import SttConfig
from unmute_mlx_bridge.observability import (
    CorrelationContext,
    Metrics,
    ServiceHealth,
    build_process_request,
    extract_client_conversation_id,
    extract_client_session_id,
    extract_otel_context,
    get_tracer,
    init_otel,
    log_clock_metadata,
    setup_logging,
)
from unmute_mlx_bridge.protocol.stt import (
    SttClientMessageAdapter,
    SttErrorMessage,
    SttMarkerEchoMessage,
    SttMarkerMessage,
    SttReadyMessage,
    SttStepMessage,
)
from unmute_mlx_bridge.protocol.stt import (
    SttEndWordMessage as SttEndWordOut,
)
from unmute_mlx_bridge.protocol.stt import (
    SttWordMessage as SttWordOut,
)
from unmute_mlx_bridge.protocol.wire import pack_message, unpack_message
from unmute_mlx_bridge.stt.engine import (
    FRAME_SIZE,
    GenerationLengthLimitError,
    SttModelBundle,
    SttSession,
    SttStepEvent,
)

logger = logging.getLogger(__name__)

PROTOCOL_PATH = "/api/asr-streaming"

#: Client-facing message for `stt.engine.GenerationLengthLimitError` (RAV-1552
#: S2): same rationale as `tts/server.py`'s `_LENGTH_LIMIT_MESSAGE`.
_LENGTH_LIMIT_MESSAGE = "session length limit reached; reconnect to start a fresh session"


def _event_to_message(event: SttStepEvent):
    if event.kind == "word":
        return SttWordOut(text=event.text or "", start_time=event.start_time or 0.0)
    if event.kind == "end_word":
        return SttEndWordOut(stop_time=event.stop_time or 0.0)
    if event.kind == "marker":
        return SttMarkerEchoMessage(id=event.marker_id or 0)
    if event.kind == "step":
        return SttStepMessage(step_idx=event.step_idx or 0, prs=event.prs or [])
    raise ValueError(f"unknown STT event kind: {event.kind}")


async def _send_rejection(connection: ServerConnection, message: SttErrorMessage) -> None:
    """Send a pre-`Ready` rejection `Error`, ignoring `ConnectionClosed` (RAV-1552):
    mirrors `tts/server.py::_send_rejection` -- see its docstring. STT's only
    pre-`Ready` rejection branch of this kind is the "still loading"/"failed to
    load" gate below ("no free channels" is a separate, pre-existing path not in
    scope here).
    """
    try:
        await connection.send(pack_message(message))
    except ConnectionClosed:
        pass


import collections

class SessionContext:
    """Tracks state and queues for one admitted STT WebSocket session."""

    def __init__(
        self,
        session_id: str,
        session: SttSession | object,
        correlation_ctx: CorrelationContext,
        otel_ctx: object | None,
        client_supplied: bool = False,
    ) -> None:
        self.session_id = session_id
        self.session = session
        self.correlation_ctx = correlation_ctx
        self.otel_ctx = otel_ctx
        self.client_supplied = client_supplied
        self.audio_frames: collections.deque[tuple[list[float], float]] = collections.deque()
        self.pcm_buffer: list[float] = []
        self.events_queue: asyncio.Queue[list[SttStepEvent] | Exception | None] = asyncio.Queue()
        self.first_audio_at: float | None = None
        self.first_output_sent: bool = False
        self.total_step_elapsed: float = 0.0
        self.total_audio_seconds: float = 0.0
        self.step_count: int = 0
        self.is_active_stepping: bool = False
        self.closed: bool = False

    def has_frame(self) -> bool:
        return len(self.audio_frames) > 0

    def pop_frame(self) -> tuple[list[float], float]:
        return self.audio_frames.popleft()

    def step_frame(self, frame: list[float]) -> list[SttStepEvent]:
        step_fn = getattr(self.session, "step_frame", None)
        if step_fn is not None:
            return step_fn(frame)
        return self.session.push_audio(frame)  # type: ignore[union-attr]


class SttServer:
    """Owns the shared model bundle, multi-session admission control, and the
    round-robin step scheduler for streaming STT.
    """

    def __init__(
        self,
        config: SttConfig,
        bundle_loader: Callable[[], SttModelBundle] | None = None,
        session_cls: type = SttSession,
    ) -> None:
        """`bundle_loader` and `session_cls` are only ever overridden by tests, so
        the portable conformance suite can exercise the full protocol/session
        state machine against a deterministic fake engine without downloading MLX
        weights. Production code always uses the defaults.
        """
        self.config = config
        self.health = ServiceHealth()
        self.metrics = Metrics()
        self.bundle: SttModelBundle | None = None
        self._bundle_loader = bundle_loader or (
            lambda: SttModelBundle.load(
                config.hf_repo,
                config.quantize_bits,
                config.asr_delay_in_tokens,
                mlx_cache_limit_mb=config.mlx_cache_limit_mb,
            )
        )
        self._session_cls = session_cls
        self._sessions: dict[str, SessionContext] = {}
        self._sessions_lock = asyncio.Lock()
        self._active_stepping_sessions: set[str] = set()
        self._frame_notify = asyncio.Event()
        self._rr_idx = 0
        self._running = True
        self._scheduler_task: asyncio.Task[None] | None = None

    def _ensure_scheduler_started(self) -> None:
        if self._scheduler_task is None or self._scheduler_task.done():
            self._scheduler_task = asyncio.create_task(self._scheduler_loop())

    async def _scheduler_loop(self) -> None:
        while self._running:
            ready_sessions = [
                s for s in list(self._sessions.values())
                if not s.closed and s.has_frame()
            ]

            if not ready_sessions:
                self.metrics.stepping_sessions.set(0)
                self.metrics.scheduler_lag_seconds.set(0.0)
                try:
                    await self._frame_notify.wait()
                    self._frame_notify.clear()
                except asyncio.CancelledError:
                    break
                continue

            self.metrics.stepping_sessions.set(len(ready_sessions))

            self._rr_idx = self._rr_idx % len(ready_sessions)
            session_ctx = ready_sessions[self._rr_idx]
            self._rr_idx = (self._rr_idx + 1) % len(ready_sessions)

            frame, arrival_time = session_ctx.pop_frame()
            now = time.monotonic()
            frame_duration = len(frame) / 24_000
            lag = max(0.0, now - (arrival_time + frame_duration))
            self.metrics.scheduler_lag_seconds.set(lag)

            # Step frame in worker thread (serialized MLX execution)
            step_start = time.monotonic()
            try:
                events = await asyncio.to_thread(session_ctx.step_frame, frame)
            except Exception as exc:
                await session_ctx.events_queue.put(exc)
                continue

            step_elapsed = time.monotonic() - step_start
            rtf = step_elapsed / frame_duration if frame_duration > 0 else 0.0

            self.metrics.inference_step_seconds.observe(step_elapsed)
            self.metrics.inference_step_rtf.observe(rtf)
            session_ctx.total_step_elapsed += step_elapsed
            session_ctx.total_audio_seconds += frame_duration
            session_ctx.step_count += 1

            # If this session's buffers have completely drained, release stepping slot
            if len(session_ctx.audio_frames) == 0 and len(session_ctx.pcm_buffer) == 0:
                self._active_stepping_sessions.discard(session_ctx.session_id)
                session_ctx.is_active_stepping = False

            await session_ctx.events_queue.put(events)

            total_pending = sum(len(s.audio_frames) for s in self._sessions.values())
            self.metrics.stt_inference_frames_active.set(total_pending)

    async def load_model(self) -> None:
        start = time.monotonic()
        try:
            self.bundle = await asyncio.to_thread(self._bundle_loader)
            self.health.mark_loaded()
            self.metrics.model_load_seconds.set(time.monotonic() - start)
            self.metrics.stt_recv_queue_bound.set(self.config.max_recv_queue)
            logger.info("stt: model ready in %.1fs", time.monotonic() - start)
            self._ensure_scheduler_started()
        except Exception:
            logger.exception("stt: model load failed")
            self.health.mark_load_failed("model load failed, see logs")
            raise

    async def handle_connection(self, connection: ServerConnection) -> None:
        self._ensure_scheduler_started()

        if self.bundle is None:
            self.metrics.stt_rejected_sessions_by_reason.labels(reason="loading").inc()
            if self.health.model_load_error is not None:
                await _send_rejection(
                    connection, SttErrorMessage(message="model failed to load")
                )
            else:
                await _send_rejection(
                    connection, SttErrorMessage(message="model still loading")
                )
            await connection.close()
            return

        async with self._sessions_lock:
            if len(self._sessions) >= self.config.max_sessions:
                self.metrics.rejected_sessions.labels(reason="max_sessions").inc()
                await connection.send(pack_message(SttErrorMessage(message="no free channels")))
                await connection.close()
                return

            client_sid = extract_client_session_id(connection.request.headers) if connection.request else None
            client_cid = extract_client_conversation_id(connection.request.headers) if connection.request else None
            ctx = CorrelationContext(
                session_id=client_sid,
                conversation_id=client_cid,
            ) if client_sid else CorrelationContext(conversation_id=client_cid)

            session = self._session_cls(bundle=self.bundle, max_steps=self.config.max_steps)
            session_ctx = SessionContext(
                session_id=ctx.session_id,
                session=session,
                correlation_ctx=ctx,
                otel_ctx=extract_otel_context(connection.request.headers) if connection.request else None,
                client_supplied=client_sid is not None,
            )
            self._sessions[ctx.session_id] = session_ctx
            self.health.set_session_active(True)
            self.metrics.active_sessions.set(len(self._sessions))

        try:
            await self._run_session(connection, session_ctx)
        except ConnectionClosed:
            self.metrics.cancellations.inc()
        finally:
            async with self._sessions_lock:
                session_ctx.closed = True
                self._sessions.pop(session_ctx.session_id, None)
                self._active_stepping_sessions.discard(session_ctx.session_id)
                self.metrics.active_sessions.set(len(self._sessions))
                if len(self._sessions) == 0:
                    self.health.set_session_active(False)
                    self.metrics.stepping_sessions.set(0)
                    self.metrics.scheduler_lag_seconds.set(0.0)

            # Signal writer task to stop
            await session_ctx.events_queue.put(None)
            self._frame_notify.set()

            # Teardown session and clear MLX buffer cache
            teardown = getattr(session_ctx.session, "teardown", None)
            if teardown is not None:
                teardown()

    async def _session_writer(
        self, connection: ServerConnection, sctx: SessionContext
    ) -> None:
        try:
            while True:
                item = await sctx.events_queue.get()
                if item is None:
                    break
                if isinstance(item, ConnectionClosed):
                    self.metrics.cancellations.inc()
                    break
                if isinstance(item, GenerationLengthLimitError):
                    self.metrics.stt_generation_failures.labels(reason="length_limit").inc()
                    await connection.send(
                        pack_message(SttErrorMessage(message=_LENGTH_LIMIT_MESSAGE))
                    )
                    await connection.close()
                    break
                if isinstance(item, Exception):
                    self.metrics.stt_generation_failures.labels(reason="generation").inc()
                    logger.exception("stt: generation failed")
                    await connection.send(
                        pack_message(SttErrorMessage(message="speech recognition failed"))
                    )
                    await connection.close()
                    break

                events: list[SttStepEvent] = item
                for event in events:
                    if not sctx.first_output_sent and event.kind in ("word", "step") and sctx.first_audio_at:
                        sctx.first_output_sent = True
                        self.metrics.time_to_first_output_seconds.observe(
                            time.monotonic() - sctx.first_audio_at
                        )
                    if event.kind == "word":
                        word_extra: dict[str, object] = {
                            "event": "stt_word",
                            "session_id": sctx.session_id,
                            "start_time": event.start_time,
                        }
                        if self.config.log_transcripts:
                            word_extra["text"] = event.text
                        logger.info("stt: word recognized", extra=word_extra)
                    await connection.send(pack_message(_event_to_message(event)))
        except ConnectionClosed:
            self.metrics.cancellations.inc()

    async def _run_session(self, connection: ServerConnection, sctx: SessionContext) -> None:
        await connection.send(pack_message(SttReadyMessage()))
        logger.info(
            "stt: session started",
            extra={
                "event": "stt_session_start",
                "session_id": sctx.session_id,
                "conversation_id": sctx.correlation_ctx.conversation_id,
                "client_supplied": sctx.client_supplied,
            },
        )

        tracer = get_tracer()
        with tracer.start_as_current_span(
            "stt.session",
            context=sctx.otel_ctx,
            attributes={
                "session.id": sctx.session_id,
                **({} if sctx.correlation_ctx.conversation_id is None else {"conversation.id": sctx.correlation_ctx.conversation_id}),
            },
        ):
            writer_task = asyncio.create_task(self._session_writer(connection, sctx))
            try:
                async for raw in connection:
                    if not isinstance(raw, (bytes, bytearray)):
                        continue  # Text frames are not part of this protocol; ignore.
                    try:
                        data = unpack_message(raw)
                        message = SttClientMessageAdapter.validate_python(data)
                    except Exception:
                        self.metrics.protocol_errors.inc()
                        logger.exception("stt: malformed client frame")
                        await connection.send(
                            pack_message(SttErrorMessage(message="malformed frame"))
                        )
                        continue

                    if message.type == "Marker":
                        marker: SttMarkerMessage = message  # type: ignore[assignment]
                        sctx.session.push_marker(marker.id)
                    else:  # Audio
                        n_samples = len(message.pcm)
                        if n_samples > self.config.max_input_frame_samples:
                            self.metrics.stt_oversized_frames_total.inc()
                            logger.warning(
                                "stt: oversized audio frame rejected",
                                extra={
                                    "event": "stt_oversized_frame",
                                    "session_id": sctx.session_id,
                                    "n_samples": n_samples,
                                    "limit": self.config.max_input_frame_samples,
                                },
                            )
                            await connection.send(
                                pack_message(SttErrorMessage(
                                    message=(
                                        f"audio frame too large: {n_samples} samples "
                                        f"(limit {self.config.max_input_frame_samples})"
                                    )
                                ))
                            )
                            continue

                        # Check admission for active stepping sessions
                        if not sctx.is_active_stepping:
                            async with self._sessions_lock:
                                if len(self._active_stepping_sessions) >= self.config.max_active:
                                    self.metrics.rejected_sessions.labels(reason="max_active").inc()
                                    await connection.send(
                                        pack_message(SttErrorMessage(message="no free channels"))
                                    )
                                    await connection.close()
                                    return
                                self._active_stepping_sessions.add(sctx.session_id)
                                sctx.is_active_stepping = True

                        if sctx.first_audio_at is None:
                            sctx.first_audio_at = time.monotonic()
                        audio_seconds = n_samples / 24_000
                        self.metrics.input_audio_seconds.inc(audio_seconds)

                        sctx.pcm_buffer.extend(message.pcm)
                        now = time.monotonic()
                        added_frames = 0
                        while len(sctx.pcm_buffer) >= FRAME_SIZE:
                            frame = sctx.pcm_buffer[:FRAME_SIZE]
                            sctx.pcm_buffer = sctx.pcm_buffer[FRAME_SIZE:]
                            sctx.audio_frames.append((frame, now))
                            added_frames += 1

                        if added_frames > 0:
                            total_pending = sum(len(s.audio_frames) for s in self._sessions.values())
                            self.metrics.stt_inference_frames_active.set(total_pending)
                            self._frame_notify.set()
            finally:
                writer_task.cancel()
                try:
                    await writer_task
                except asyncio.CancelledError:
                    pass


async def _serve(config: SttConfig) -> None:
    server = SttServer(config)
    load_task = asyncio.create_task(server.load_model())

    process_request = build_process_request(
        server.health, server.metrics, PROTOCOL_PATH, config.authorized_ids
    )

    async with serve(
        server.handle_connection,
        config.host,
        config.port,
        process_request=process_request,
        max_queue=config.max_recv_queue,
    ):
        logger.info("stt: listening on ws://%s:%d%s", config.host, config.port, PROTOCOL_PATH)
        try:
            await load_task
        except Exception:
            logger.error("stt: continuing to serve health probes despite load failure")
        await asyncio.Future()  # run forever


def run() -> None:
    parser = argparse.ArgumentParser(description="unmute-mlx-stt")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    config = SttConfig.from_env()
    if args.host:
        config = SttConfig(**{**config.__dict__, "host": args.host})
    if args.port:
        config = SttConfig(**{**config.__dict__, "port": args.port})

    setup_logging(config.log_level, config.log_format)
    init_otel("unmute-mlx-stt")
    log_clock_metadata()
    asyncio.run(_serve(config))


if __name__ == "__main__":
    run()
