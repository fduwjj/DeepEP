// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved
#pragma once

#include <cstdint>
#include <vector>
#include <pybind11/pybind11.h>
#include <torch/torch.h>
#include "utils.cuh"
#include "config.cuh"
#include "coordinator.cuh"
#include "allocator/allocator.cuh"
#include "backend/hybrid_ep_backend.cuh"
#include "cft/cft_endpoint.cuh"

struct IntraNodeDispatchBuffers {
    APP_TOKEN_DATA_TYPE data_type;
    // Output buffers to experts
    void *        expert_output_token = nullptr;
    void **       expert_output_token_all_ranks = nullptr;
    float *       expert_output_prob = nullptr;
    float **      expert_output_prob_all_ranks = nullptr;
    float *       expert_output_scaling_factor = nullptr;
    float **      expert_output_scaling_factor_all_ranks = nullptr;
    // Misc flags
    uint32_t *    intra_node_write_completion_flags = nullptr;
    uint32_t *    expected_intra_node_flag_value = nullptr;
    uint32_t *    intra_node_flag_parity = nullptr;
    uint32_t *    expected_permute_flag_value = nullptr;
    uint32_t *    intra_node_expert_output_chunk_flags = nullptr;              // Local rank's chunk flags buffer
    uint32_t **   intra_node_expert_output_chunk_flags_all_ranks = nullptr;  // Host array of per-rank device pointers
    // CFT path. All null unless a counted-fabric endpoint was established with
    // every intra-node peer; the kernel branches on cft_peer_le_ids.
    const uint32_t * cft_peer_le_ids = nullptr;
    const uint64_t * cft_peer_token_off = nullptr;
    const uint64_t * cft_peer_prob_off = nullptr;
    const uint64_t * cft_peer_sf_off = nullptr;
    const uint64_t * cft_peer_counter_off = nullptr;
    uint64_t * cft_local_counters = nullptr;
    uint64_t *       cft_expected_bytes = nullptr;
};

struct IntraNodeCombineBuffers {
    // Input buffers from experts
    uint16_t *    expert_input_token = nullptr;
    uint16_t **   expert_input_token_all_ranks = nullptr;
    float *       expert_input_prob = nullptr;
    float **      expert_input_prob_all_ranks = nullptr;
    // Misc flags
    uint32_t *    intra_node_write_completion_flags = nullptr;
    uint32_t *    expected_intra_node_flag_value = nullptr;
    uint32_t *    intra_node_flag_parity = nullptr;
    uint32_t *    intra_node_expert_input_chunk_flags = nullptr;              // Local rank's chunk flags buffer
    uint32_t **   intra_node_expert_input_chunk_flags_all_ranks = nullptr;  // Host array of per-rank device pointers
    // Fused unpermute-combine flags
    uint32_t *    expected_unpermute_flag_value = nullptr;
};
  

class NVLCoordinator : public HybridEPCoordinator {
public:
    NVLCoordinator() = default;
    ~NVLCoordinator() override;

    void init(pybind11::object process_group, int node_rank, int local_rank, int group_size, bool use_shared_buffer, BufferConfig config, ExtendedMemoryAllocator *remote_allocator);
    bool grow_buffer_config(const HybridEpConfigInstance& config, BufferConfig& buf_config) override;
    void update_config(BufferConfig config) override;
    void allocate_buffers() override;
    void destroy() override;

    IntraNodeDispatchBuffers dispatch_buffers;
    IntraNodeCombineBuffers combine_buffers;
    // Buffer for metadata preprocessing
    hybrid_ep::tmp_state_t *preprocessing_tmp = nullptr;
    hybrid_ep::tmp_state_t *preprocessing_local_experts_tmp = nullptr;
    // Maximum number of tokens for experts (worst case: all tokens to one expert)
    int64_t max_num_of_tokens = -1;
    // On intra-node communication, dispatch/combine can share same buffers.
    bool use_shared_buffer = false;

private:
    ExtendedMemoryAllocator *remote_allocator;
    pybind11::object process_group;
    BufferConfig buffer_config;
    // Meta data of communication group.
    int local_rank = -1;
    int node_rank = -1;
    int group_size = -1;

    // Remote memory handles
    torch::Tensor dispatch_memory_handles;
    torch::Tensor combine_memory_handles;

    // CFT (counted fabric transport) replacement for the dispatch S2G TMA
    // stores + chunk-flag handshake. Enabled by HYBRID_EP_CFT=1, and only when
    // every intra-node peer's endpoint imports successfully -- a partial
    // rollout would leave some peers writing the old buffer while the permute
    // blocks read the CFT one.
    hybrid_ep::CftEndpoint cft;
    bool cft_active = false;

private:
    // Create the endpoint-bound buffer that will hold this rank's dispatch
    // output regions. Returns false (and leaves the endpoint torn down) if CFT
    // is not requested or not usable, in which case the caller allocates the
    // regions the ordinary way.
    bool setup_cft_buffer();
    // Exchange endpoint handles and import every peer. Must run after the
    // memory-handle exchange, since it is a second collective.
    void finalize_cft();

    void allocate_preprocessing_buffers();
    void allocate_dispatch_buffers();
    void allocate_combine_buffers();
    void exchange_remote_nvl_info();
    void open_handles_from_other_ranks(std::vector<torch::Tensor> dispatch_handles,
                                     std::vector<torch::Tensor> combine_handles);
};