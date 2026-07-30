// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

#include "cft_endpoint.cuh"

#include <torch/torch.h>
#include <unistd.h>
#include <cstring>

#include "utils.cuh"

namespace py = pybind11;

namespace hybrid_ep {

#if HYBRID_EP_CFT_HOST_SUPPORTED

namespace {

// cuLogicalEndpointQuery does not merely report readiness -- it activates and
// progresses the fabric connection. An endpoint that is never queried stays
// inert, and the first fabric.try_put against it faults with an IMA. This must
// be called on the OWNER endpoint around bind, and (critically) on every
// IMPORTED endpoint before the producing kernel launches.
bool poll_ready(CUlogicalEndpointId le) {
  int status = 0;
  for (int i = 0; i < 200; i++) {
    if (cuLogicalEndpointQuery(le, 1, &status) == CUDA_SUCCESS && status != 0) return true;
    usleep(10 * 1000);
  }
  return false;
}

inline uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

}  // namespace

bool cft_device_supported(int device_id) {
  int unicast = 0, counted = 0, fabric = 0;
  if (cuDeviceGetAttribute(&unicast, CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED, device_id) != CUDA_SUCCESS)
    return false;
  if (cuDeviceGetAttribute(&counted, CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED, device_id) !=
      CUDA_SUCCESS)
    return false;
  if (cuDeviceGetAttribute(&fabric, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, device_id) != CUDA_SUCCESS)
    return false;
  return unicast && counted && fabric;
}

bool cft_create_endpoint(CftEndpoint& ep,
                         int device_id,
                         size_t token_bytes,
                         size_t prob_bytes,
                         size_t sf_bytes,
                         uint64_t num_counters) {
  ep.enabled = false;
  if (!cft_device_supported(device_id)) return false;

  CUdevice dev;
  if (cuDeviceGet(&dev, device_id) != CUDA_SUCCESS) return false;

  CUlogicalEndpointProp prop{};
  prop.type = CU_LOGICAL_ENDPOINT_TYPE_UNICAST;
  prop.unicast.device = dev;
  prop.ipcHandleTypes = CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC;
  prop.flags = CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS;

  // GetLimits doubles as the capability gate: it fails outright on hardware or
  // a driver/fabric-manager combination that cannot host counted endpoints.
  cuuint64_t bind_align = 0, max_size = 0;
  if (cuLogicalEndpointGetLimits(&bind_align, &max_size, &prop) != CUDA_SUCCESS) return false;
  if (bind_align == 0) return false;

  // Layout: payload low, counters high and 256B-aligned. A counter at offset 0
  // is rejected by the endpoint.
  ep.token_off = 0;
  ep.prob_off = round_up(token_bytes, 16);
  ep.sf_off = round_up(ep.prob_off + prob_bytes, 16);
  const uint64_t payload_end = ep.sf_off + sf_bytes;
  ep.counter_off = round_up(payload_end, kCftCounterStride);
  ep.num_counters = num_counters;

  const uint64_t need = ep.counter_off + num_counters * kCftCounterStride;
  size_t sz = round_up(need, bind_align);
  if (sz == 0) sz = bind_align;
  if (max_size != 0 && sz > max_size) return false;
  ep.size = sz;
  // prop.size must cover the ENTIRE bound buffer. Sizing it to bind_align
  // instead leaves everything past the first 2 MiB unaddressable, and puts to
  // higher offsets fault.
  prop.size = sz;

  // The backing memory has to be externally shareable for a fabric endpoint.
  CUmemAllocationProp mp{};
  mp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  mp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  mp.location.id = device_id;
  mp.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;

  if (cuMemCreate(&ep.mem_handle, sz, &mp, 0) != CUDA_SUCCESS) {
    ep.mem_handle = 0;
    return false;
  }
  if (cuMemAddressReserve(&ep.recv_base, sz, bind_align, 0, 0) != CUDA_SUCCESS) {
    cft_destroy_endpoint(ep);
    return false;
  }
  if (cuMemMap(ep.recv_base, sz, 0, ep.mem_handle, 0) != CUDA_SUCCESS) {
    cft_destroy_endpoint(ep);
    return false;
  }
  CUmemAccessDesc ad{};
  ad.location = mp.location;
  ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (cuMemSetAccess(ep.recv_base, sz, &ad, 1) != CUDA_SUCCESS) {
    cft_destroy_endpoint(ep);
    return false;
  }

  CUlogicalEndpointId le = 0;
  if (cuLogicalEndpointIdReserve(&le, 1) != CUDA_SUCCESS) {
    cft_destroy_endpoint(ep);
    return false;
  }
  ep.local_le = static_cast<unsigned int>(le);
  if (cuLogicalEndpointCreate(le, &prop) != CUDA_SUCCESS) {
    cuLogicalEndpointIdRelease(le, 1);
    ep.local_le = 0;
    cft_destroy_endpoint(ep);
    return false;
  }
  ep.le_created = true;

  // Bind is rejected unless the endpoint has been queried at least once.
  poll_ready(le);
  if (cuLogicalEndpointBindAddr(le, dev, 0, reinterpret_cast<void*>(ep.recv_base), sz, 0) != CUDA_SUCCESS) {
    cft_destroy_endpoint(ep);
    return false;
  }
  ep.le_bound = true;
  CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(ep.recv_base), 0, sz));
  poll_ready(le);

  ep.local_counters = reinterpret_cast<uint64_t*>(ep.recv_base + ep.counter_off);
  CUDA_CHECK(cudaMalloc((void**)&ep.expected_bytes_accum, num_counters * sizeof(uint64_t)));
  CUDA_CHECK(cudaMemset(ep.expected_bytes_accum, 0, num_counters * sizeof(uint64_t)));

  ep.enabled = true;
  return true;
}

void cft_exchange_handles(CftEndpoint& ep,
                          py::object process_group,
                          int rank,
                          int world_size,
                          int ranks_per_node) {
  CftLeHandle mine{};
  std::memset(&mine, 0, sizeof(mine));
  if (ep.enabled) {
    if (cuLogicalEndpointExport(mine.fabric, static_cast<CUlogicalEndpointId>(ep.local_le),
                                CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC) == CUDA_SUCCESS) {
      mine.token_off = ep.token_off;
      mine.prob_off = ep.prob_off;
      mine.sf_off = ep.sf_off;
      mine.counter_off = ep.counter_off;
      mine.size = ep.size;
      mine.valid = 1;
    }
  }

  // Same packed-bytes all_gather the NVL coordinator already uses for memory
  // handles. Every rank reaches this call, including ranks with no endpoint --
  // they simply contribute valid == 0.
  auto torch_distributed = py::module_::import("torch.distributed");
  auto cpu_tensor = torch::empty({static_cast<int64_t>(sizeof(CftLeHandle))},
                                 torch::dtype(torch::kUInt8).device(torch::kCPU));
  std::memcpy(cpu_tensor.data_ptr<uint8_t>(), &mine, sizeof(CftLeHandle));
  auto cuda_tensor = cpu_tensor.cuda();

  py::list out_list;
  for (int i = 0; i < world_size; i++) out_list.append(torch::empty_like(cuda_tensor));
  torch_distributed.attr("all_gather")(out_list, cuda_tensor, process_group);

  std::vector<CftLeHandle> peers(world_size);
  for (int i = 0; i < world_size; i++) {
    auto t = out_list[i].cast<torch::Tensor>().cpu();
    std::memcpy(&peers[i], t.data_ptr<uint8_t>(), sizeof(CftLeHandle));
  }

  ep.peer_le_ids.assign(ranks_per_node, 0u);
  ep.peer_token_off.assign(ranks_per_node, 0ull);
  ep.peer_prob_off.assign(ranks_per_node, 0ull);
  ep.peer_sf_off.assign(ranks_per_node, 0ull);
  ep.peer_counter_off.assign(ranks_per_node, 0ull);
  if (!ep.enabled) return;

  const int node_rank = rank / ranks_per_node;
  const int my_local_rank = rank % ranks_per_node;
  // Self is deliberately NOT imported. Importing one's own endpoint succeeds and
  // the resulting fabric loopback put delivers data, but it faults with an IMA
  // under the fused kernel's concurrency. Self-destined tokens keep the local
  // TMA store; the S2G warp group bumps this rank's own byte-counter for them in
  // software instead (see cft_self_counters in S2G_warp_group_device_function),
  // so the consumer's gate stays uniform across all source ranks.
  for (int r = 0; r < ranks_per_node; r++) {
    const int w = node_rank * ranks_per_node + r;
    if (r == my_local_rank || w >= world_size || !peers[w].valid) continue;

    CUlogicalEndpointId cand = 0;
    if (cuLogicalEndpointIdReserve(&cand, 1) != CUDA_SUCCESS) continue;
    // A successful import IS the reachability test: it only succeeds if the
    // peer sits in the same fabric clique.
    if (cuLogicalEndpointImport(cand, peers[w].fabric, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC) != CUDA_SUCCESS) {
      cuLogicalEndpointIdRelease(cand, 1);
      continue;
    }
    // Progress the imported connection before any put targets it, or the first
    // put faults.
    poll_ready(cand);
    ep.peer_le_ids[r] = static_cast<unsigned int>(cand);
    ep.peer_token_off[r] = peers[w].token_off;
    ep.peer_prob_off[r] = peers[w].prob_off;
    ep.peer_sf_off[r] = peers[w].sf_off;
    ep.peer_counter_off[r] = peers[w].counter_off;
  }

  auto upload_u32 = [&](unsigned int** dst, const std::vector<unsigned int>& src) {
    CUDA_CHECK(cudaMalloc((void**)dst, src.size() * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemcpy(*dst, src.data(), src.size() * sizeof(unsigned int), cudaMemcpyHostToDevice));
  };
  auto upload_u64 = [&](uint64_t** dst, const std::vector<uint64_t>& src) {
    CUDA_CHECK(cudaMalloc((void**)dst, src.size() * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(*dst, src.data(), src.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
  };
  upload_u32(&ep.peer_le_ids_dev, ep.peer_le_ids);
  upload_u64(&ep.peer_token_off_dev, ep.peer_token_off);
  upload_u64(&ep.peer_prob_off_dev, ep.peer_prob_off);
  upload_u64(&ep.peer_sf_off_dev, ep.peer_sf_off);
  upload_u64(&ep.peer_counter_off_dev, ep.peer_counter_off);
}

void cft_destroy_endpoint(CftEndpoint& ep) {
  auto free_dev = [](auto*& p) {
    if (p != nullptr) {
      cudaFree(p);
      p = nullptr;
    }
  };
  free_dev(ep.peer_le_ids_dev);
  free_dev(ep.peer_token_off_dev);
  free_dev(ep.peer_prob_off_dev);
  free_dev(ep.peer_sf_off_dev);
  free_dev(ep.peer_counter_off_dev);
  free_dev(ep.expected_bytes_accum);

  for (auto& id : ep.peer_le_ids) {
    if (id != 0) {
      cuLogicalEndpointDestroy(static_cast<CUlogicalEndpointId>(id));
      cuLogicalEndpointIdRelease(static_cast<CUlogicalEndpointId>(id), 1);
      id = 0;
    }
  }

  // Unbind before destroy, and never release the memory while still bound.
  if (ep.local_le != 0) {
    const auto le = static_cast<CUlogicalEndpointId>(ep.local_le);
    if (ep.le_bound) {
      CUdevice dev;
      if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) cuLogicalEndpointUnbind(le, dev, 0, ep.size);
      ep.le_bound = false;
    }
    if (ep.le_created) {
      cuLogicalEndpointDestroy(le);
      ep.le_created = false;
    }
    cuLogicalEndpointIdRelease(le, 1);
    ep.local_le = 0;
  }

  if (ep.recv_base != 0) {
    cuMemUnmap(ep.recv_base, ep.size);
    cuMemAddressFree(ep.recv_base, ep.size);
    ep.recv_base = 0;
  }
  if (ep.mem_handle != 0) {
    cuMemRelease(ep.mem_handle);
    ep.mem_handle = 0;
  }
  ep.local_counters = nullptr;
  ep.size = 0;
  ep.enabled = false;
}

#else  // !HYBRID_EP_CFT_HOST_SUPPORTED -- CUDA < 13.3, feature compiled out.

bool cft_device_supported(int) { return false; }

bool cft_create_endpoint(CftEndpoint& ep, int, size_t, size_t, size_t, uint64_t) {
  ep.enabled = false;
  return false;
}

void cft_exchange_handles(CftEndpoint&, py::object, int, int, int) {}

void cft_destroy_endpoint(CftEndpoint&) {}

#endif  // HYBRID_EP_CFT_HOST_SUPPORTED

}  // namespace hybrid_ep
