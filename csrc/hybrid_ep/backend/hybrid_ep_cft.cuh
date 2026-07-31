// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

// ============================================================================
// CFT (Counted Fabric Transport) device recipe for Hybrid-EP.
//
// Replaces the intra-node dispatch S2G handshake
//     cp_async_bulk(global <- shared)            // TMA store into a peer's buffer
//   + cp_async_bulk_wait_group(...)              // drain
//   + fence.release.sys                          // publish
//   + red.relaxed.sys.global.add.u32 [chunk_flag] // per-(peer, chunk) arrival flag
// with a single counted unicast fabric put:
//     fabric.try_put.async.counted::bytes ...    // smem -> remote, HW byte counter
// The destination endpoint carries an 8-byte hardware byte-counter that is
// atomically bumped by `size` when the payload lands, so the consumer's arrival
// gate becomes a plain `ld.acquire.sys.global.u64` of that counter. There is no
// producer-side fence and no software flag on the signal path at all.
//
// The recipe is lifted from the validated nccl-extensions PoC
// (.claude/cft/poc/cft_uni.cu, PASS on hecate sm_107 / CUDA 13.4) and its
// cleaned-up header (nccl_ep/device/cft.cuh). The non-negotiable correctness
// rules it encodes, each of which was originally paid for with an IMA or a
// multi-hour hang (see .claude/cft/CFT_LEARNINGS.md §4):
//   §4a the byte-counter may NOT live at offset 0 of the bound buffer; the
//       layout must be [data | counter] with the counter region 256B-aligned
//       and ABOVE the payload.
//   §4b the endpoint's prop.size must cover the ENTIRE bound buffer, not the
//       2 MiB bindAlign granularity, or puts above 2 MiB fault.
//   §4c the producer must poll cuLogicalEndpointQuery on the IMPORTED endpoint
//       until non-zero before its first put (Query progresses the connection).
//   §4d the tracking mbarrier must be initialized ONCE per warp and reused via
//       tracked phase parity. Re-initializing between puts clobbers the
//       previous put's still-in-flight async complete_tx report.
//   §4f the byte-counter is monotonic and is never reset, so consumers must
//       gate on a CUMULATIVE expected byte total, not a per-call one.
//
// Batched, pipelined submit API. `fabric.submit` pushes queued puts to the
// fabric. It is a queue-flush operation, not a free annotation, so issuing one
// per put stalls the path the puts travel down. Callers therefore enqueue
// several puts per batch. Each enqueue accumulates its transaction count with
// `mbarrier.expect_tx` but does NOT arrive -- the barrier carries an arrival
// count of 1, so one arrival per put would complete one phase per put and a
// single trailing wait would cover only the first.
//
// The publish and the wait are separate calls, and callers are expected to keep
// several batches in flight across distinct barriers:
//   put_enqueue x N -> submit_and_arrive(slot k)   // non-blocking
//   ... keep going ...
//   wait_batch(slot k-D)                           // reclaim, D batches later
// Waiting on the batch just submitted would hold the issuing warp at pipeline
// depth 1. Nothing downstream needs that wait -- the consumer's arrival signal
// is the destination byte-counter, not this barrier, which exists only so the
// source shared-memory tiles can be recycled.
// ============================================================================

#pragma once

#include <cstdint>
// <cuda.h> is what defines CUDA_VERSION. <cuda_runtime.h> alone only defines
// CUDART_VERSION, so including just the latter silently evaluates the version
// gate below to 0 and turns every put into an inert stub -- a no-op that still
// compiles and still runs, which is the worst possible failure mode here.
#include <cuda.h>
#include <cuda_runtime.h>

// Blackwell (sm_100+) + CUDA 13.3+ gate for the fabric put PTX and the fault
// builtin. On any other target the put helpers below are inert stubs: the
// runtime branch is gated off and only reachable on capable hardware, but the
// stubs must exist so the JIT compiles for every gencode.
#if defined(__CUDA_ARCH__) && defined(CUDA_VERSION) && (CUDA_VERSION >= 13030) && (__CUDA_ARCH__ >= 1000)
#define HYBRID_EP_CFT_DEVICE_SUPPORTED 1
#else
#define HYBRID_EP_CFT_DEVICE_SUPPORTED 0
#endif

namespace hybrid_ep {
namespace cft {

// Per-chunk byte-counter slot stride in the counter region. 256B because the
// counted-op endpoint requires each 8-byte counter to be 256B-aligned. Indexed
// by the same flattened global_chunk_id the chunk flags used, so producer and
// consumer address the identical slot with no new metadata.
static constexpr uint64_t kCounterStride = 256;

// Bound on the producer's per-flush completion wait. With the init-once
// mbarrier + tracked parity this normally completes on the first spin (the
// complete_tx report tracks the local smem->injection drain, not remote
// delivery), so this is only a safety valve against a dropped report.
#ifndef HYBRID_EP_CFT_PUT_WAIT_SPINS
#define HYBRID_EP_CFT_PUT_WAIT_SPINS 200000
#endif

// Bound on the consumer's byte-counter poll, so a dropped put degrades into a
// wrong answer rather than a permanent hang. Set to 0 to poll unbounded.
#ifndef HYBRID_EP_CFT_POLL_MAX_SPINS
#define HYBRID_EP_CFT_POLL_MAX_SPINS 2000000000ULL
#endif

// Debug instrumentation, off by default. HYBRID_EP_CFT_DEBUG prints a snapshot
// of the incoming byte-counters at permute-block entry and one line per consumer
// poll that gives up (with the chunk's expected and observed byte totals);
// HYBRID_EP_CFT_DEBUG_PROD adds the producer's per-(destination, chunk) byte
// totals so the two can be diffed directly. Turning HYBRID_EP_CFT_DEBUG on is
// only useful together with a much smaller HYBRID_EP_CFT_POLL_MAX_SPINS (1e6
// works well), so a stuck counter reports itself instead of hanging.
#ifndef HYBRID_EP_CFT_DEBUG
#define HYBRID_EP_CFT_DEBUG 0
#endif
#ifndef HYBRID_EP_CFT_DEBUG_PROD
#define HYBRID_EP_CFT_DEBUG_PROD 0
#endif

// How many counted-put batches a warp keeps in flight, each with its own
// tracking mbarrier. This is the fabric analogue of the TMA path's
// cp_async_bulk_wait_group_read<NUM_OF_IN_FLIGHT_S2G> window: a batch is
// submitted and left in flight while earlier batches drain, so the issuing warp
// is never blocked on the batch it just submitted.
//
// Depth 1 degenerates to "submit, then block until it completes before
// enqueuing anything else". Compile-time because the matching TMA read-drain
// depth has to be an immediate operand.
#ifndef HYBRID_EP_CFT_PIPE_DEPTH
#define HYBRID_EP_CFT_PIPE_DEPTH 2
#endif

// Token entries per batch. 0 => derive as NUM_OF_IN_FLIGHT_S2G / PIPE_DEPTH, so
// the CFT path holds the same number of shared-memory stages in flight as the
// TMA path it replaces.
//
// Set PIPE_DEPTH=1 and TOKENS_PER_BATCH=1 to reproduce the original
// submit-and-block-on-every-token behaviour for A/B. That combination is what
// the shipped default HYBRID_EP_CFT_FLUSH_BYTES=16384 produced in practice: one
// bf16 token at HIDDEN_DIM 7168 is 14336 B, plus 128 B of prob, so the byte
// threshold fired after every single token and the batching never engaged.
#ifndef HYBRID_EP_CFT_TOKENS_PER_BATCH
#define HYBRID_EP_CFT_TOKENS_PER_BATCH 0
#endif

// Consumer poll backoff in nanoseconds; 0 disables. The counters live in
// fabric-backed memory and up to num_of_blocks_permute blocks poll them
// concurrently, so an unthrottled spin is not free.
#ifndef HYBRID_EP_CFT_POLL_BACKOFF_NS
#define HYBRID_EP_CFT_POLL_BACKOFF_NS 32
#endif

// EXPERIMENTAL, off by default -- see wait_reads() below before enabling.
#ifndef HYBRID_EP_CFT_USE_WAIT_READS
#define HYBRID_EP_CFT_USE_WAIT_READS 0
#endif

// Generic -> shared 32-bit address.
__device__ __forceinline__ unsigned smem_u32(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// Consumer arrival gate: spin on the 8-byte hardware byte-counter (system
// scope, acquire) until it reaches expect_bytes. This is the whole cross-rank
// completion check -- it replaces the ld.relaxed.sys poll of
// intra_node_expert_output_chunk_flags. Valid on any sm_90+ target; no fabric
// gate is needed because this is an ordinary load.
//
// expect_bytes must be CUMULATIVE across calls (§4f): the counter is monotonic
// and never reset.
__device__ __forceinline__ unsigned long long poll_counter(const uint64_t* counter, uint64_t expect_bytes) {
  unsigned long long v = 0;
  unsigned long long spins = 0;
  // Poll relaxed and take the acquire once, on the way out. An acquire load per
  // iteration puts an ordering barrier inside the spin, which buys nothing: only
  // the final observation -- the one that releases the loop -- has to order the
  // payload reads that follow it. This is what the ld.relaxed.sys chunk-flag
  // poll it replaced already did.
  for (;;) {
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(counter) : "memory");
    if (v >= expect_bytes) break;
#if HYBRID_EP_CFT_POLL_MAX_SPINS
    if (++spins >= HYBRID_EP_CFT_POLL_MAX_SPINS) break;
#endif
#if HYBRID_EP_CFT_POLL_BACKOFF_NS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __nanosleep(HYBRID_EP_CFT_POLL_BACKOFF_NS);
#endif
  }
  asm volatile("fence.acquire.sys;" ::: "memory");
  return v;
}

#if HYBRID_EP_CFT_DEVICE_SUPPORTED

// One-time init of a warp's v1 tracking mbarrier. Call ONCE (single thread) per
// warp before its first put, then reuse it forever via phase parity (§4d).
__device__ __forceinline__ void mbar_init(uint64_t* mbar) {
  const unsigned mb = smem_u32(mbar);
  asm volatile("mbarrier.init.layout::v1.shared::cta.b64 [%0], 1;" ::"r"(mb) : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// Publish this warp's cooperative shared-memory writes to the async (fabric)
// proxy so a subsequent put reads the finished tile. Call once before a batch
// of enqueues, not once per enqueue.
__device__ __forceinline__ void publish_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// Enqueue one counted UNICAST put of `size` bytes from shared memory [src_smem]
// into the remote owner's buffer at [le_id, data_off], atomically adding `size`
// to the 8-byte counter at [le_id, cntr_off]. Does NOT submit -- call flush()
// once after enqueuing a batch.
//
// Constraints (hard, enforced by the hardware): size % 16 == 0; src_smem and
// data_off 16B-aligned; cntr_off 256B-aligned, 8 bytes, not overlapping data.
// A bf16 token of HIDDEN_DIM 7168 is 14336 B, which satisfies size % 16 == 0.
//
// Each enqueue adds its transaction count to the shared tracking mbarrier
// without arriving, so a batch of N enqueues is satisfied by the single
// arrive + wait in flush().
__device__ __forceinline__ void put_enqueue(unsigned le_id,
                                            unsigned long long data_off,
                                            unsigned long long cntr_off,
                                            const void* src_smem,
                                            unsigned size,
                                            uint64_t* mbar) {
  const unsigned mb = smem_u32(mbar);
  const unsigned sp = smem_u32(src_smem);
  const unsigned tx = size / 16u;  // complete_tx::16B units

  // expect_tx WITHOUT arriving. The barrier is initialized with an arrival
  // count of 1, so an arrive per put would complete a separate phase per put
  // and a single wait afterwards would only ever cover the first one. Batching
  // therefore has to accumulate the expected transaction count here and arrive
  // exactly once, in flush().
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(mb), "r"(tx)
               : "memory");
  // UNICAST counted put == the multicast recipe MINUS .multimem.
  asm volatile(
      "fabric.try_put.async.counted::bytes.shared::cta"
      ".mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128 "
      "[%0, %1, %2], [%3], %4, [%5];" ::"r"(le_id),
      "l"(data_off),
      "l"(cntr_off),
      "r"(sp),
      "r"(size),
      "r"(mb)
      : "memory");
}

// Push this warp's queued puts to the fabric and arrive at their tracking
// barrier, WITHOUT waiting. This is the hot-path publish step.
//
// Two reasons the wait is split out. First, the arrival signal on this path is
// the destination hardware byte-counter, not this barrier -- the consumer never
// looks at it, so nothing downstream needs the producer to have observed
// completion. The barrier exists only so the source shared-memory tiles can be
// recycled, which is a pipeline-depth question, not a per-batch one. Second,
// the recommended error-handling split for this transport puts detection on the
// consumer (data validity / timeout) rather than having the initiator block to
// inspect its own barrier. The initiator is only obliged to submit and arrive.
//
// The submit itself is not free -- it is a queue flush, and issuing one per
// token stalls the very path the puts travel down, which is why callers
// accumulate several token entries into a batch before calling this.
__device__ __forceinline__ void submit_and_arrive(uint64_t* mbar) {
  const unsigned mb = smem_u32(mbar);
  asm volatile("fabric.submit;" ::: "memory");
  // The single arrival covering every put expect_tx'd into this barrier. The
  // arrival is also what orders the submit before any observation of the
  // barrier, so it is required even though we do not wait here.
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(mb) : "memory");
}

// Wait for one previously submitted batch to complete, so the shared-memory
// tiles it read from may be reused. Waits on the TRACKED parity (never a
// hardcoded 0) and flips it (§4d).
// Returns 1 if the batch completed within the spin budget, else 0.
__device__ __forceinline__ unsigned wait_batch(uint64_t* mbar, unsigned* phase) {
  const unsigned mb = smem_u32(mbar);
  const unsigned par = *phase & 1u;

  int done = 0, spins = 0;
  while (!done && spins++ < HYBRID_EP_CFT_PUT_WAIT_SPINS) {
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.phase_type::conditional.shared::cta.b64 p, [%1], %2; "
        "selp.u32 %0, 1, 0, p; }"
        : "=r"(done)
        : "r"(mb), "r"(par)
        : "memory");
  }
  *phase ^= 1u;
  return static_cast<unsigned>(done);
}

#if HYBRID_EP_CFT_USE_WAIT_READS
// EXPERIMENTAL. fabric.wait.sync_restrict::reads is a partial-completion
// mechanism aimed at exactly the job wait_batch() is being used for here: it waits only on the shared-memory reads
// of prior submitted fabric operations, letting the source tile be recycled
// without waiting on the whole operation. It is the direct analogue of
// cp_async_bulk_wait_group_read, and if it works it should replace the mbarrier
// wait on the reclaim path entirely -- which would also make the pipeline-depth
// ring unnecessary.
//
// Gated OFF because this mnemonic has NOT been checked against the PTX ISA for
// the toolkit in use. Confirm it assembles before trusting any measurement
// taken with it.
__device__ __forceinline__ void wait_reads() {
  asm volatile("fabric.wait.sync_restrict::reads;" ::: "memory");
}
#endif

// Back-compat wrapper: submit, arrive, and wait, as a single blocking call.
__device__ __forceinline__ unsigned flush(uint64_t* mbar, unsigned* phase) {
  submit_and_arrive(mbar);
  return wait_batch(mbar, phase);
}

// Convenience: enqueue a single put and flush it immediately. Equivalent to the
// nccl_ep cft_try_put_counted. Prefer put_enqueue + flush for throughput.
__device__ __forceinline__ unsigned put_counted(unsigned le_id,
                                                unsigned long long data_off,
                                                unsigned long long cntr_off,
                                                const void* src_smem,
                                                unsigned size,
                                                uint64_t* mbar,
                                                unsigned* phase) {
  publish_smem();
  put_enqueue(le_id, data_off, cntr_off, src_smem, size, mbar);
  return flush(mbar, phase);
}

// Decode the NVLink fault count reported at a v1 tracking mbarrier (0 == OK).
// Off the hot path; use for validation runs only.
__device__ __forceinline__ unsigned fault_count(uint64_t* mbar) {
  unsigned int ecount = 0;
  cudaFabricOpErrorStatusCount(reinterpret_cast<void*>(mbar), cudaFabricOpStatusSourceMbarrierV1, &ecount);
  return ecount;
}

#else  // !HYBRID_EP_CFT_DEVICE_SUPPORTED -- inert stubs so every gencode compiles.

__device__ __forceinline__ void mbar_init(uint64_t*) {}
__device__ __forceinline__ void publish_smem() {}
__device__ __forceinline__ void put_enqueue(unsigned, unsigned long long, unsigned long long, const void*, unsigned,
                                            uint64_t*) {}
__device__ __forceinline__ void submit_and_arrive(uint64_t*) {}
__device__ __forceinline__ unsigned wait_batch(uint64_t*, unsigned*) { return 0; }
#if HYBRID_EP_CFT_USE_WAIT_READS
__device__ __forceinline__ void wait_reads() {}
#endif
__device__ __forceinline__ unsigned flush(uint64_t*, unsigned*) { return 0; }
__device__ __forceinline__ unsigned put_counted(unsigned, unsigned long long, unsigned long long, const void*, unsigned,
                                                uint64_t*, unsigned*) {
  return 0;
}
__device__ __forceinline__ unsigned fault_count(uint64_t*) { return 0; }

#endif  // HYBRID_EP_CFT_DEVICE_SUPPORTED

}  // namespace cft
}  // namespace hybrid_ep
