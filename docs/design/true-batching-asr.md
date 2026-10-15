# True Batched ASR Design (Step B)

**Status:** Proposed (Design Only / Follow-up to RAV-2169)

**Date:** 2026-10-10

**Repository:** `nate/unmute-mlx-bridge`

**Issue:** Follow-up to RAV-2169 / Step B

---

## 1. Executive Summary

In Step A (RAV-2169), `unmute-mlx-bridge` achieved multi-client STT multiplexing via serialized round-robin step scheduling. Shared model weights remain singular in Apple Silicon unified memory (~2.37 GB footprint), while each session maintains its own lightweight KV caches and Mimi streaming state. 

Step A verified isolation and zero weight duplication (memory delta between 1 and 2 sessions measured at 0.00 MB). However, because steps are evaluated sequentially:
- 1 stream: mean RTF ~0.51x (real-time).
- 2 streams: aggregate RTF ~1.07x (per-stream 0.53x, just keeping pace).
- 3 streams: aggregate RTF ~1.59x (per-stream 0.53x, lags behind real time).

Step B outlines the architecture for **true batched inference**, executing $B$ concurrent streams within a **single forward pass** of the Mimi encoder and the LM (`LmGen(batch_size=B)`). This design leverages the vector execution units and high unified memory bandwidth of Apple Silicon (273 GB/s on M4 Pro) to achieve sub-realtime aggregate performance across 4–8 concurrent sessions.

---

## 2. Core Architectural Challenges

In Kyutai's reference Rust implementation (`batched_asr.rs`), batched ASR operates on preallocated tensor slots. Translating this to Python/MLX (`moshi_mlx`) introduces specific constraints:

### 2.1 Ragged Sequence Offsets and RoPE
In `moshi_mlx/modules/kv_cache.py`, both `KVCache` and `RotatingKVCache` track context progression with a **single scalar integer**:
```python
class KVCache:
    def __init__(self, ...):
        self.offset = 0  # Single integer across batch!
```
Because clients connect asynchronously, stream $i$ might be at frame 150 (offset = 150) while stream $j$ is at frame 12 (offset = 12). 
- **Rotary Position Embeddings (RoPE):** Frequencies are computed as a function of token position. In a naive batch forward pass, MLX applies a single contiguous position range across `axis=1`. With ragged offsets, RoPE must take a tensor of offsets `[B, 1]` or calculate position indices per row: `pos[b, t] = offset[b] + t`.
- **Slotted Ring Buffers:** `RotatingKVCache` uses modular arithmetic `idx = (offset + t) % max_len`. With a vector of offsets `offset: mx.array` of shape `[B]`, cache insertion requires per-slot indexed writes or vectorized slice updates along the batch dimension.

### 2.2 Cross-Session Attention Isolation
In a batched forward pass with shape `[B, T, D]`:
- Standard causal attention assumes all rows attend only across their temporal dimension $T$. When $T=1$ (autoregressive frame stepping), each token attends to past cached keys/values `[B, H, K_len, D_k]`.
- As long as batch slots are strictly partitioned in the key/value tensors (`keys[b]` only accessed by `queries[b]`), cross-stream leakage is impossible.
- However, empty slots (when fewer than $B$ streams are active) must be masked out to prevent invalid computation, NaNs, or softmax denominator corruption.

### 2.3 Per-Slot Dynamic Allocation & Teardown
Unlike batch processing of static audio files, live streams have unpredictable lifecycles:
- A new stream must occupy an open slot $s \in [0, B-1]$ without resetting slots $k \neq s$.
- Disconnecting a stream must zero its cache slot and Mimi encoder states so residual activations do not contaminate future sessions assigned to that slot.

---

## 3. Detailed Architecture

```
                  ┌──────────────────────────────────────────────┐
                  │           Client Audio Ingestion             │
                  │  (Session 0: ws)  ...  (Session B-1: ws)     │
                  └──────────────────────┬───────────────────────┘
                                         │ 1920-sample frames
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │             Slot Manager (Pool)              │
                  │  Slot 0: Active (offset 142)                 │
                  │  Slot 1: Active (offset 18)                  │
                  │  Slot 2: Idle                                │
                  │  Slot 3: Active (offset 95)                  │
                  └──────────────────────┬───────────────────────┘
                                         │ Stacked [B, 1, 1920]
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │        Batched Mimi Encoder Engine           │
                  │  Vectorized conv state buffers [B, ...]      │
                  │  Output: stacked discrete codes [B, 8, 1]    │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │     Slotted Transformer & Depformer LM       │
                  │  - Per-row RoPE: pos = offsets [B, 1]        │
                  │  - Slotted RotatingKVCache [B, H, max_len, D]│
                  │  - Masked softmax across active slots        │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │           Vectorized LmGen & VAD             │
                  │  - Argmax / temperature sampling per row     │
                  │  - Text token dequantization & VAD dispatch  │
                  └──────────────────────┬───────────────────────┘
                                         │ Per-slot token event
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │         Per-Client WebSocket Dispatch        │
                  └──────────────────────────────────────────────┘
```

### 3.1 Slotted Rotating KV Cache (`SlottedRotatingKVCache`)
Replace `RotatingKVCache` with a slotted implementation where offsets are tracked as an `mx.array` of shape `[B]`:

```python
class SlottedRotatingKVCache:
    def __init__(self, batch_size: int, max_size: int, num_heads: int, head_dim: int):
        self.batch_size = batch_size
        self.max_size = max_size
        self.offsets = mx.zeros((batch_size,), dtype=mx.int32)
        self.active_mask = mx.zeros((batch_size,), dtype=mx.bool_)
        self.keys = mx.zeros((batch_size, num_heads, max_size, head_dim))
        self.values = mx.zeros((batch_size, num_heads, max_size, head_dim))

    def reset_slot(self, slot_idx: int):
        self.offsets[slot_idx] = 0
        self.active_mask[slot_idx] = False
        self.keys[slot_idx] = 0.0
        self.values[slot_idx] = 0.0

    def assign_slot(self, slot_idx: int):
        self.reset_slot(slot_idx)
        self.active_mask[slot_idx] = True

    def update_and_fetch(self, new_keys: mx.array, new_values: mx.array):
        """
        new_keys: [B, H, 1, D]
        Writes into ring buffer at self.offsets % self.max_size per slot.
        Increments self.offsets for active slots.
        """
        ...
```

### 3.2 Vectorized Mimi Streaming Conv State
Mimi's streaming encoder uses temporal convolution buffers (`Conv1d` with left padding buffer).
- For batch size $B$, `Mimi.encoder` buffers are shaped `[B, channels, kernel_size - 1]`.
- When slot $s$ connects or resets, slice `buffer[s] = 0` is cleared.
- `encode_step` executes across all $B$ slots simultaneously in a single kernel call.

### 3.3 Dynamic Frame Alignment & Padding
Live audio arrives in variable packet bursts over WebSockets:
- If slot $s$ has a 1920-sample chunk ready in this 80ms tick, its audio is placed in `batch_audio[s]`.
- If slot $s$ is active but starved of audio (jitter), it is padded with silence or skipped via slot masking.
- Inactive slots are masked out of the LM generation step so sampling kernels do not compute tokens for idle slots.

---

## 4. Benchmark & Validation Plan

### 4.1 Target Environment
- **Host:** odin (Apple Mac mini M4 Pro, 24 GB unified memory, 273 GB/s memory bandwidth).
- **Concurrent Workload:** Qwen3-TTS (`:8093`) active and idle.

### 4.2 Benchmark Scenarios
1. **Capacity Scaling:** Measure step execution latency $T_{\text{step}}$ and RTF for $N \in \{1, 2, 4, 6, 8\}$ concurrent streams.
   - *Hypothesis:* Due to GPU compute parallelism, $T_{\text{step}}(N=4)$ should be substantially less than $4 \times T_{\text{step}}(N=1)$.
   - *Target:* Aggregate RTF for $N=4$ must remain $< 1.0\times$ (i.e. real-time across all 4 streams).
2. **Jitter & Staggered Join/Leave:**
   - Client 1 connects at $t=0$.
   - Client 2 connects at $t=5\text{s}$.
   - Client 3 connects at $t=10\text{s}$ and disconnects at $t=15\text{s}$.
   - Verify that Client 1's transcript and token timestamps match byte-for-byte against an isolated single-client run.
3. **Memory Footprint Profile:**
   - Preallocated slot buffers ($B=4$): ~120 MB overhead for all 4 slots.
   - Profile with `mx.metal.get_active_memory()` and `psutil` RSS to verify zero memory leaks over long multi-turn sessions (10,000+ frames).

### 4.3 Go / No-Go Transition Criteria
Proceed to implementation only if:
1. Slotted MLX kernel microbenchmark indicates $T_{\text{step}}(B=4) \le 2.2 \times T_{\text{step}}(B=1)$ on M4 Pro.
2. Cross-session isolation passes bit-for-bit equivalence in automated regression tests.
3. Idle slot overhead does not regress single-stream RTF by more than 5%.
