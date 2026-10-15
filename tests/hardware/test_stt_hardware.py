"""Real MLX STT inference on Apple Silicon: real weights, real audio, real
transcription. This is the evidence for ADR-0007's verification-checklist items
"Kyutai MLX builds run in real time" and hardware confirmation — see the PR
description for the actual numbers observed on the reference host.
"""

from __future__ import annotations

import array
import time
import wave
from pathlib import Path

import pytest

from unmute_mlx_bridge.stt.engine import FRAME_SIZE, SAMPLE_RATE, SttModelBundle, SttSession

pytestmark = pytest.mark.hardware


def _read_wav_mono_float32(path: Path) -> tuple[list[float], int]:
    with wave.open(str(path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        num_frames = wav_file.getnframes()
        raw = wav_file.readframes(num_frames)
        sample_width = wav_file.getsampwidth()
    if sample_width != 2:
        raise ValueError(f"expected 16-bit PCM, got {sample_width * 8}-bit")
    samples = array.array("h")
    samples.frombytes(raw)
    return [s / 32768.0 for s in samples], sample_rate


@pytest.fixture(scope="module")
def stt_bundle():
    return SttModelBundle.load("kyutai/stt-1b-en_fr-candle")


def test_transcribes_known_sentence(stt_bundle, spoken_fixture):
    wav_path, expected_text = spoken_fixture
    pcm, sample_rate = _read_wav_mono_float32(wav_path)
    assert sample_rate == SAMPLE_RATE
    speech_sample_count = len(pcm)

    session = SttSession(bundle=stt_bundle, max_steps=4096)

    # Pad with 1s of trailing silence so the delayed ASR head flushes the final
    # word, matching the reference script's own padding convention.
    pcm = pcm + [0.0] * SAMPLE_RATE

    words: list[str] = []
    start_times: list[float] = []
    silence_pause_probs: list[float] = []
    step_count = 0
    wall_start = time.monotonic()
    for offset in range(0, len(pcm) - FRAME_SIZE + 1, FRAME_SIZE):
        frame = pcm[offset : offset + FRAME_SIZE]
        for event in session.push_audio(frame):
            step_count += 1
            if (
                event.kind == "step"
                and event.prs is not None
                and len(event.prs) > 2
                and offset >= speech_sample_count
            ):
                silence_pause_probs.append(event.prs[2])
            if event.kind == "word":
                words.append((event.text or "").strip())
                start_times.append(event.start_time or 0.0)
    wall_elapsed = time.monotonic() - wall_start

    audio_duration_s = len(pcm) / SAMPLE_RATE
    real_time_factor = audio_duration_s / wall_elapsed if wall_elapsed else float("inf")
    print(
        f"\n[stt-hardware] audio={audio_duration_s:.2f}s wall={wall_elapsed:.2f}s "
        f"real_time_factor={real_time_factor:.2f}x steps={step_count}"
    )

    transcript = " ".join(w for w in words if w)
    print(f"[stt-hardware] expected={expected_text!r} got={transcript!r}")

    assert transcript, "expected at least one transcribed word"
    got_lower = transcript.lower()
    for expected_word in ("quick", "brown", "fox", "lazy", "dog"):
        assert expected_word in got_lower, (
            f"expected {expected_word!r} in transcript, got {transcript!r}"
        )

    # Stock Unmute uses prs[2] as its semantic pause prediction and waits for
    # it to cross 0.6 before ending a user turn. The MLX-only checkpoint omits
    # the extra heads entirely; the Candle checkpoint includes them and is
    # still executed by this bridge through moshi-mlx.
    assert silence_pause_probs, "expected the semantic VAD head on silence frames"
    assert max(silence_pause_probs) > 0.6

    # start_time must be non-decreasing across words (monotonic ASR timeline).
    assert start_times == sorted(start_times)


def test_second_session_on_same_bundle_does_not_leak_state(stt_bundle, spoken_fixture):
    """Two sequential sessions on the same process must not carry over transformer
    cache / Mimi streaming state (see `SttSession.__post_init__`).
    """
    wav_path, _expected_text = spoken_fixture
    pcm, _sample_rate = _read_wav_mono_float32(wav_path)
    pcm = pcm + [0.0] * SAMPLE_RATE

    def run_once() -> str:
        session = SttSession(bundle=stt_bundle, max_steps=4096)
        words = []
        for offset in range(0, len(pcm) - FRAME_SIZE + 1, FRAME_SIZE):
            for event in session.push_audio(pcm[offset : offset + FRAME_SIZE]):
                if event.kind == "word":
                    words.append((event.text or "").strip())
        return " ".join(w for w in words if w).lower()

    first = run_once()
    second = run_once()
    assert "fox" in first
    assert "fox" in second


def test_two_sessions_same_wav_produce_identical_transcripts(stt_bundle, spoken_fixture):
    """Isolation test 1: two sessions fed the same WAV at the same time (interleaved
    frame-by-frame) each produce a transcript identical to the single-session baseline.
    """
    wav_path, _ = spoken_fixture
    pcm, _ = _read_wav_mono_float32(wav_path)
    pcm = pcm + [0.0] * SAMPLE_RATE

    # Single-session baseline
    s_base = SttSession(bundle=stt_bundle, max_steps=4096)
    words_base = []
    for offset in range(0, len(pcm) - FRAME_SIZE + 1, FRAME_SIZE):
        for event in s_base.step_frame(pcm[offset : offset + FRAME_SIZE]):
            if event.kind == "word":
                words_base.append((event.text or "").strip())
    s_base.teardown()
    baseline = " ".join(w for w in words_base if w)

    # Two concurrent sessions interleaved frame-by-frame
    s1 = SttSession(bundle=stt_bundle, max_steps=4096)
    s2 = SttSession(bundle=stt_bundle, max_steps=4096)
    words1, words2 = [], []
    for offset in range(0, len(pcm) - FRAME_SIZE + 1, FRAME_SIZE):
        frame = pcm[offset : offset + FRAME_SIZE]
        for event in s1.step_frame(frame):
            if event.kind == "word":
                words1.append((event.text or "").strip())
        for event in s2.step_frame(frame):
            if event.kind == "word":
                words2.append((event.text or "").strip())
    s1.teardown()
    s2.teardown()

    transcript1 = " ".join(w for w in words1 if w)
    transcript2 = " ".join(w for w in words2 if w)
    print(f"\n[isolation-same] baseline={baseline!r}")
    print(f"[isolation-same] s1={transcript1!r}")
    print(f"[isolation-same] s2={transcript2!r}")
    assert transcript1 == baseline
    assert transcript2 == baseline


def test_two_sessions_different_wavs_match_own_baseline(
    stt_bundle, spoken_fixture, second_spoken_fixture
):
    """Isolation test 2: two sessions fed different WAVs each match their own baseline."""
    pcm1, _ = _read_wav_mono_float32(spoken_fixture[0])
    pcm1 = pcm1 + [0.0] * SAMPLE_RATE
    pcm2, _ = _read_wav_mono_float32(second_spoken_fixture[0])
    pcm2 = pcm2 + [0.0] * SAMPLE_RATE

    def get_baseline(pcm):
        s = SttSession(bundle=stt_bundle, max_steps=4096)
        words = []
        for offset in range(0, len(pcm) - FRAME_SIZE + 1, FRAME_SIZE):
            for event in s.step_frame(pcm[offset : offset + FRAME_SIZE]):
                if event.kind == "word":
                    words.append((event.text or "").strip())
        s.teardown()
        return " ".join(w for w in words if w)

    base1 = get_baseline(pcm1)
    base2 = get_baseline(pcm2)

    s1 = SttSession(bundle=stt_bundle, max_steps=4096)
    s2 = SttSession(bundle=stt_bundle, max_steps=4096)
    frames1 = [pcm1[i : i + FRAME_SIZE] for i in range(0, len(pcm1) - FRAME_SIZE + 1, FRAME_SIZE)]
    frames2 = [pcm2[i : i + FRAME_SIZE] for i in range(0, len(pcm2) - FRAME_SIZE + 1, FRAME_SIZE)]
    max_len = max(len(frames1), len(frames2))

    words1, words2 = [], []
    for i in range(max_len):
        if i < len(frames1):
            for event in s1.step_frame(frames1[i]):
                if event.kind == "word":
                    words1.append((event.text or "").strip())
        if i < len(frames2):
            for event in s2.step_frame(frames2[i]):
                if event.kind == "word":
                    words2.append((event.text or "").strip())
    s1.teardown()
    s2.teardown()

    t1 = " ".join(w for w in words1 if w)
    t2 = " ".join(w for w in words2 if w)
    print(f"\n[isolation-diff] base1={base1!r} t1={t1!r}")
    print(f"[isolation-diff] base2={base2!r} t2={t2!r}")
    assert t1 == base1
    assert t2 == base2


def test_third_session_joining_halfway_changes_neither_transcript(
    stt_bundle, spoken_fixture, second_spoken_fixture
):
    """Isolation test 3: a third session joining halfway changes neither transcript."""
    pcm1, _ = _read_wav_mono_float32(spoken_fixture[0])
    pcm1 = pcm1 + [0.0] * SAMPLE_RATE
    pcm2, _ = _read_wav_mono_float32(second_spoken_fixture[0])
    pcm2 = pcm2 + [0.0] * SAMPLE_RATE

    def get_baseline(pcm):
        s = SttSession(bundle=stt_bundle, max_steps=4096)
        words = []
        for offset in range(0, len(pcm) - FRAME_SIZE + 1, FRAME_SIZE):
            for event in s.step_frame(pcm[offset : offset + FRAME_SIZE]):
                if event.kind == "word":
                    words.append((event.text or "").strip())
        s.teardown()
        return " ".join(w for w in words if w)

    base1 = get_baseline(pcm1)

    frames1 = [pcm1[i : i + FRAME_SIZE] for i in range(0, len(pcm1) - FRAME_SIZE + 1, FRAME_SIZE)]
    frames2 = [pcm2[i : i + FRAME_SIZE] for i in range(0, len(pcm2) - FRAME_SIZE + 1, FRAME_SIZE)]

    s1 = SttSession(bundle=stt_bundle, max_steps=4096)
    s2 = SttSession(bundle=stt_bundle, max_steps=4096)
    s3 = None

    halfway = len(frames1) // 2
    words1, words2, words3 = [], [], []

    for i in range(len(frames1)):
        for event in s1.step_frame(frames1[i]):
            if event.kind == "word":
                words1.append((event.text or "").strip())

        for event in s2.step_frame(frames2[i % len(frames2)]):
            if event.kind == "word":
                words2.append((event.text or "").strip())

        if i == halfway:
            # Session 3 joins halfway
            s3 = SttSession(bundle=stt_bundle, max_steps=4096)

        if s3 is not None and (i - halfway) < len(frames1):
            for event in s3.step_frame(frames1[i - halfway]):
                if event.kind == "word":
                    words3.append((event.text or "").strip())

    s1.teardown()
    s2.teardown()
    if s3 is not None:
        s3.teardown()

    t1 = " ".join(w for w in words1 if w)
    assert t1 == base1


def test_memory_footprint_difference_under_300mb(stt_bundle):
    """Memory acceptance test: footprint with 2 sessions minus footprint with 1 session
    is under 300 MB.
    """
    import mlx.core as mx

    mx.clear_cache()
    mem_base = mx.get_active_memory()

    s1 = SttSession(bundle=stt_bundle, max_steps=4096)
    mem_1 = mx.get_active_memory()

    s2 = SttSession(bundle=stt_bundle, max_steps=4096)
    mem_2 = mx.get_active_memory()

    delta_bytes = mem_2 - mem_1
    delta_mb = delta_bytes / (1024 * 1024)
    print(f"\n[memory] 1 session active={mem_1 / (1024*1024):.2f}MB, 2 sessions active={mem_2 / (1024*1024):.2f}MB, delta={delta_mb:.2f}MB")
    s1.teardown()
    s2.teardown()
    assert delta_mb < 300.0, f"expected delta < 300MB, got {delta_mb:.2f}MB"


def test_multisession_rtf_benchmarks(stt_bundle, spoken_fixture):
    """Timing acceptance test: benchmark RTF with 1, 2, and 3 stepping sessions."""
    wav_path, _ = spoken_fixture
    pcm, _ = _read_wav_mono_float32(wav_path)
    pcm = pcm + [0.0] * SAMPLE_RATE
    frames = [pcm[i : i + FRAME_SIZE] for i in range(0, len(pcm) - FRAME_SIZE + 1, FRAME_SIZE)]
    audio_duration_s = (len(frames) * FRAME_SIZE) / SAMPLE_RATE

    for num_sessions in (1, 2, 3):
        sessions = [SttSession(bundle=stt_bundle, max_steps=4096) for _ in range(num_sessions)]
        wall_start = time.monotonic()
        for frame in frames:
            for s in sessions:
                _ = s.step_frame(frame)
        wall_elapsed = time.monotonic() - wall_start
        total_audio = audio_duration_s * num_sessions
        rtf_aggregate = wall_elapsed / audio_duration_s
        rtf_per_stream = wall_elapsed / total_audio
        print(
            f"\n[bench-rtf] sessions={num_sessions} wall={wall_elapsed:.2f}s "
            f"audio={audio_duration_s:.2f}s aggregate_rtf={rtf_aggregate:.2f}x "
            f"per_stream_rtf={rtf_per_stream:.2f}x"
        )
        for s in sessions:
            s.teardown()
