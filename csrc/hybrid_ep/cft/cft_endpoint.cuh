// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

// ============================================================================
// Host-side CFT (Counted Fabric Transport) endpoint management for Hybrid-EP.
//
// A rank's dispatch receive buffer is normally three independent fabric
// allocations (token / prob / scaling factor) that peers write into with TMA
// stores, plus a separate chunk-flag array they bump with a released atomic.
// A counted fabric put addresses its destination as [leId, byteOffset] into ONE
// bound region, so enabling CFT requires those regions -- and the hardware
// byte-counters that replace the chunk flags -- to live in a single contiguous
// fabric allocation:
//
//   offset 0                                                             size
//   |--- token ---|--- prob ---|--- sf ---|-- pad --|------ counters ------|
//                                                    ^ 256B-aligned, non-zero
//
// The counter region MUST sit above the payload: a counted-op endpoint rejects
// a byte-counter at offset 0 and the put faults with an IMA.
//
// Each rank owns one UNICAST endpoint with COUNTED_OPS bound over its own
// buffer, exports a 64-byte fabric handle, and imports every peer's handle. The
// imported id is what the producer kernel passes as `leId`.
// ============================================================================

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <pybind11/pybind11.h>

// The logical-endpoint driver API landed in CUDA 13.3. Below that the whole
// feature compiles away and Hybrid-EP keeps its TMA + release-flag path.
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13030)
#define HYBRID_EP_CFT_HOST_SUPPORTED 1
#else
#define HYBRID_EP_CFT_HOST_SUPPORTED 0
#endif

namespace hybrid_ep {

// Byte-counter slot stride. Must match hybrid_ep::cft::kCounterStride in
// backend/hybrid_ep_cft.cuh -- both sides index counters identically.
static constexpr uint64_t kCftCounterStride = 256;

// Exchanged over the existing torch.distributed all_gather of packed bytes.
// `valid == 0` means that rank has no usable endpoint; peers must not import it.
struct CftLeHandle {
  unsigned char fabric[64];  // CUlogicalEndpointFabricHandle, CU_IPC_HANDLE_SIZE
  uint64_t token_off;
  uint64_t prob_off;
  uint64_t sf_off;
  uint64_t counter_off;
  uint64_t size;
  uint32_t valid;
  uint32_t reserved;
};

// Everything one rank needs to both receive (own endpoint + local counters) and
// send (imported peer endpoint ids + the peers' region offsets).
struct CftEndpoint {
  bool enabled = false;

  // --- receive side: this rank's own bound buffer ---
  CUdeviceptr recv_base = 0;
  CUmemGenericAllocationHandle mem_handle = 0;
  size_t size = 0;
  uint64_t token_off = 0;
  uint64_t prob_off = 0;
  uint64_t sf_off = 0;
  uint64_t counter_off = 0;
  uint64_t num_counters = 0;
  bool le_created = false;
  bool le_bound = false;
  unsigned int local_le = 0;

  // --- send side: one imported endpoint per intra-node peer ---
  // peer_le_ids[r] == 0 means "no CFT to rank r"; the caller must fall back to
  // the TMA + release-flag path for that peer.
  std::vector<unsigned int> peer_le_ids;
  std::vector<uint64_t> peer_token_off;
  std::vector<uint64_t> peer_prob_off;
  std::vector<uint64_t> peer_sf_off;
  std::vector<uint64_t> peer_counter_off;

  // Device-resident copies handed to the kernel.
  unsigned int* peer_le_ids_dev = nullptr;
  uint64_t* peer_token_off_dev = nullptr;
  uint64_t* peer_prob_off_dev = nullptr;
  uint64_t* peer_sf_off_dev = nullptr;
  uint64_t* peer_counter_off_dev = nullptr;

  // Local counter region, polled by the fused permute blocks in place of
  // intra_node_expert_output_chunk_flags.
  uint64_t* local_counters = nullptr;
  // Per-chunk cumulative expected byte totals. The hardware counter is
  // monotonic and never reset, so the consumer's target must accumulate across
  // calls rather than being recomputed per call.
  uint64_t* expected_bytes_accum = nullptr;
};

// Returns true if this device can host a counted UNICAST fabric endpoint:
// attributes 153 (unicast), 155 (counted ops) and 128 (fabric handles) all set.
bool cft_device_supported(int device_id);

// Allocate the single [token | prob | sf | counters] fabric buffer, bind a
// UNICAST + COUNTED_OPS endpoint over it, and fill in the receive-side fields.
// `*_bytes` are the payload region sizes; num_counters is the number of chunk
// slots (one 8-byte counter per slot, kCftCounterStride apart).
// Returns false and leaves ep.enabled == false if anything is unsupported --
// this is a soft failure, never fatal.
bool cft_create_endpoint(CftEndpoint& ep,
                         int device_id,
                         size_t token_bytes,
                         size_t prob_bytes,
                         size_t sf_bytes,
                         uint64_t num_counters);

// Collectively exchange endpoint handles over `process_group` and import every
// intra-node peer. EVERY rank must call this whenever any rank does -- it runs
// an all_gather. Ranks with ep.enabled == false participate and export a
// zero/invalid handle so peers simply skip importing them.
void cft_exchange_handles(CftEndpoint& ep,
                          pybind11::object process_group,
                          int rank,
                          int world_size,
                          int ranks_per_node);

// Idempotent teardown, safe on partially-constructed state: device tables,
// imported endpoints, owner endpoint (unbind -> destroy -> release), then the
// memory (unmap -> address free -> release) LAST.
void cft_destroy_endpoint(CftEndpoint& ep);

}  // namespace hybrid_ep
