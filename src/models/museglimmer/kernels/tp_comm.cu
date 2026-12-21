// src/models/museglimmer/kernels/tp_comm.cu - 2-GPU Tensor-Parallel communication kernels for Muse Glimmer.
#include "basalt/models/museglimmer/tp_comm.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kTimeoutNs = 30ull * 1000000000ull;   // 30 s watchdog

__device__ __forceinline__ uint64_t global_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_gpu_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_wt_v4_f32(float4* ptr, float4 val) {
    asm volatile("st.global.wt.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
}

__device__ __forceinline__ float4 ld_cg_v4_f32(const float4* ptr) {
    float4 val;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void give_up(const uint32_t* abort_flag, uint32_t* timeout_flag) {
    *reinterpret_cast<volatile uint32_t*>(timeout_flag) = 1u;
    atomicExch(const_cast<uint32_t*>(abort_flag), 1u);
    __threadfence_system();
}

__device__ __forceinline__ void spin_wait_sig(const uint64_t* sig, uint64_t target,
                                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const uint64_t t0 = global_ns();
    uint32_t spins = 0;
    while (ld_acquire_sys_u64(sig) < target) {
        if ((++spins & 4095u) == 0u) {
            if (*reinterpret_cast<const volatile uint32_t*>(abort_flag) != 0u || (global_ns() - t0) > kTimeoutNs) {
                give_up(abort_flag, timeout_flag);
                break;
            }
        }
    }
}

__device__ __forceinline__ void spin_wait_gpu_sig(const uint64_t* sig, uint64_t target,
                                                  const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const uint64_t t0 = global_ns();
    uint32_t spins = 0;
    while (ld_acquire_gpu_u64(sig) < target) {
        if ((++spins & 4095u) == 0u) {
            if (*reinterpret_cast<const volatile uint32_t*>(abort_flag) != 0u || (global_ns() - t0) > kTimeoutNs) {
                give_up(abort_flag, timeout_flag);
                break;
            }
        }
    }
}

// Single-block PUSH FP32 All-Reduce (for small decode payloads <= 16384 floats: T=1,2).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_1blk_kernel(const float* __restrict__ in_local, float* __restrict__ out,
                         const float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                         int n_elems, int slot_stride,
                         uint64_t* my_epoch, const uint64_t* my_sig, uint64_t* peer_sig,
                         const uint32_t* abort_flag, uint32_t* timeout_flag) {
    basalt::kernels::pdl_wait();
    __shared__ uint64_t s_ep;
    if (threadIdx.x == 0) {
        const uint64_t ep = *my_epoch + 1ull;
        *my_epoch = ep;
        s_ep = ep;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));
    const int n4 = n_elems >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in_local);
    float4* out4 = reinterpret_cast<float4*>(out);
    const float4* my_slot = reinterpret_cast<const float4*>(my_recv_base + (size_t) slot * (size_t) slot_stride);
    float4* peer_slot = reinterpret_cast<float4*>(peer_recv_base + (size_t) slot * (size_t) slot_stride);

    float4 reg[8];
    int rcnt = 0;
    for (int i = threadIdx.x; i < n4; i += kThreads) {
        const float4 v = in4[i];
        if (rcnt < 8) reg[rcnt++] = v;
        st_wt_v4_f32(&peer_slot[i], v);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    }
    __syncthreads();
    int ridx = 0;
    for (int i = threadIdx.x; i < n4; i += kThreads) {
        const float4 a = (ridx < 8) ? reg[ridx++] : in4[i];
        const float4 b = ld_cg_v4_f32(&my_slot[i]);
        out4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    basalt::kernels::pdl_launch_dependents();
}

// Multi-block PUSH FP32 All-Reduce (for T=3..16 / batch windows > 16384 floats).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_multi_kernel(const float* __restrict__ in_local, float* __restrict__ out,
                          const float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                          int n_elems, int slot_stride,
                          uint64_t* my_epoch, const uint64_t* my_sig, uint64_t* peer_sig,
                          uint32_t* arrive_cnt, uint64_t* local_ready,
                          const uint32_t* abort_flag, uint32_t* timeout_flag) {
    basalt::kernels::pdl_wait();
    const uint64_t ep = *my_epoch + 1ull;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));
    const int n4 = n_elems >> 2;
    const int gid = blockIdx.x * kThreads + threadIdx.x;
    const int stride = gridDim.x * kThreads;

    const float4* in4 = reinterpret_cast<const float4*>(in_local);
    float4* out4 = reinterpret_cast<float4*>(out);
    const float4* my_slot = reinterpret_cast<const float4*>(my_recv_base + (size_t) slot * (size_t) slot_stride);
    float4* peer_slot = reinterpret_cast<float4*>(peer_recv_base + (size_t) slot * (size_t) slot_stride);

    for (int i = gid; i < n4; i += stride) {
        st_wt_v4_f32(&peer_slot[i], in4[i]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t prev = atomicAdd(arrive_cnt, 1u);
        if (prev + 1u == static_cast<uint32_t>(gridDim.x)) {
            *arrive_cnt = 0u;
            *my_epoch = ep;
            st_release_sys_u64(peer_sig, ep);
            spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
            st_release_gpu_u64(local_ready, ep);
        } else {
            spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
        }
    }
    __syncthreads();

    for (int i = gid; i < n4; i += stride) {
        const float4 a = in4[i];
        const float4 b = ld_cg_v4_f32(&my_slot[i]);
        out4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    basalt::kernels::pdl_launch_dependents();
}

// Rank 0 -> Rank 1 broadcast: Rank 0 pushes `src` into peer's inbox slot and signals peer;
// Rank 1 waits for Rank 0's signal, copies from its inbox slot into `dst`, and signals Rank 0 (for slot reuse safety).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_bcast_send_kernel(const float* __restrict__ src, float* __restrict__ peer_recv_base,
                     int n_elems, int slot_stride,
                     uint64_t* my_epoch, const uint64_t* my_sig, uint64_t* peer_sig,
                     uint32_t* arrive_cnt, uint64_t* local_ready,
                     const uint32_t* abort_flag, uint32_t* timeout_flag) {
    basalt::kernels::pdl_wait();
    const uint64_t ep = *my_epoch + 1ull;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));
    const int n4 = n_elems >> 2;
    const int gid = blockIdx.x * kThreads + threadIdx.x;
    const int stride = gridDim.x * kThreads;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* peer_slot = reinterpret_cast<float4*>(peer_recv_base + (size_t) slot * (size_t) slot_stride);

    for (int i = gid; i < n4; i += stride) {
        st_wt_v4_f32(&peer_slot[i], src4[i]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t prev = atomicAdd(arrive_cnt, 1u);
        if (prev + 1u == static_cast<uint32_t>(gridDim.x)) {
            *arrive_cnt = 0u;
            *my_epoch = ep;
            st_release_sys_u64(peer_sig, ep);
            // Wait for Rank 1 ack of ep (keeps both ranks in lockstep so ring slots never wrap)
            spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
            st_release_gpu_u64(local_ready, ep);
        } else {
            spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
        }
    }
    __syncthreads();
    basalt::kernels::pdl_launch_dependents();
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_bcast_recv_kernel(float* __restrict__ dst, const float* __restrict__ my_recv_base,
                     int n_elems, int slot_stride,
                     uint64_t* my_epoch, const uint64_t* my_sig, uint64_t* peer_sig,
                     uint32_t* arrive_cnt, uint64_t* local_ready,
                     const uint32_t* abort_flag, uint32_t* timeout_flag) {
    basalt::kernels::pdl_wait();
    const uint64_t ep = *my_epoch + 1ull;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) {
            spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
            st_release_gpu_u64(local_ready, ep);
        } else {
            spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
        }
    }
    __syncthreads();
    const int n4 = n_elems >> 2;
    const int gid = blockIdx.x * kThreads + threadIdx.x;
    const int stride = gridDim.x * kThreads;
    const float4* my_slot = reinterpret_cast<const float4*>(my_recv_base + (size_t) slot * (size_t) slot_stride);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (int i = gid; i < n4; i += stride) {
        dst4[i] = ld_cg_v4_f32(&my_slot[i]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(arrive_cnt, 1u);
        if (prev + 1u == static_cast<uint32_t>(gridDim.x)) {
            *arrive_cnt = 0u;
            *my_epoch = ep;
            st_release_sys_u64(peer_sig, ep);
        }
    }
    basalt::kernels::pdl_launch_dependents();
}

// Rank 1 pushes [T x r1] logits directly to Rank 0's destination (P2P) or packed to h_logits (Host).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_push_logits_kernel(const float* __restrict__ local_y, float* __restrict__ peer_dst,
                      int T, int r1_v4, int ld_dst_v4,
                      uint64_t* head_epoch, uint64_t* peer_head_sig, uint32_t* head_arrive) {
    basalt::kernels::pdl_wait();
    const int total = T * r1_v4;
    const int gid = blockIdx.x * kThreads + threadIdx.x;
    const int stride = gridDim.x * kThreads;
    const float4* src = reinterpret_cast<const float4*>(local_y);
    float4* dst = reinterpret_cast<float4*>(peer_dst);
    for (int idx = gid; idx < total; idx += stride) {
        const int t = idx / r1_v4;
        const int c = idx - t * r1_v4;
        st_wt_v4_f32(&dst[t * ld_dst_v4 + c], src[idx]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t prev = atomicAdd(head_arrive, 1u);
        if (prev + 1u == static_cast<uint32_t>(gridDim.x)) {
            *head_arrive = 0u;
            const uint64_t ep = *head_epoch + 1ull;
            *head_epoch = ep;
            st_release_sys_u64(peer_head_sig, ep);
        }
    }
    basalt::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(32)
tp_wait_logits_kernel(uint64_t* head_epoch, const uint64_t* head_sig,
                      const uint32_t* abort_flag, uint32_t* timeout_flag) {
    if (threadIdx.x == 0) {
        const uint64_t ep = *head_epoch + 1ull;
        *head_epoch = ep;
        spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
    }
    basalt::kernels::pdl_launch_dependents();
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_scatter_logits_kernel(const float* __restrict__ src_packed, float* __restrict__ dst_strided,
                         int T, int r1_v4, int ld_dst_v4) {
    const int total = T * r1_v4;
    const int gid = blockIdx.x * kThreads + threadIdx.x;
    const int stride = gridDim.x * kThreads;
    const float4* src = reinterpret_cast<const float4*>(src_packed);
    float4* dst = reinterpret_cast<float4*>(dst_strided);
    for (int idx = gid; idx < total; idx += stride) {
        const int t = idx / r1_v4;
        const int c = idx - t * r1_v4;
        dst[t * ld_dst_v4 + c] = ld_cg_v4_f32(&src[idx]);
    }
}

__global__ void __launch_bounds__(256)
tp_add_f32_kernel(float4* __restrict__ inout, const float4* __restrict__ peer, int64_t n4) {
    const int64_t gid = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * 256;
    for (int64_t i = gid; i < n4; i += stride) {
        const float4 a = inout[i];
        const float4 b = peer[i];
        inout[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

constexpr size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

}  // namespace

const char* tp_link_name(TpLink link) { return link == TpLink::P2P ? "P2P" : "host memory"; }

bool tp_link_choose(int dev0, int dev1, const std::string& force, TpLink& link, std::string& err) {
    int p01 = 0, p10 = 0;
    const bool p2p = dev0 != dev1 && cudaDeviceCanAccessPeer(&p01, dev0, dev1) == cudaSuccess &&
                     cudaDeviceCanAccessPeer(&p10, dev1, dev0) == cudaSuccess && p01 != 0 && p10 != 0;
    if (force == "host") {
        link = TpLink::Host;
        return true;
    }
    if (force == "p2p") {
        if (!p2p) {
            err = "CUDA" + std::to_string(dev0) + " and CUDA" + std::to_string(dev1) + " cannot access each other via P2P";
            return false;
        }
        link = TpLink::P2P;
        return true;
    }
    link = p2p ? TpLink::P2P : TpLink::Host;
    return true;
}

bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, int max_f32_elems, int64_t host_logits_elems, TpLink link,
                   std::string& err) {
    pair[0] = TpSync{};
    pair[1] = TpSync{};
    const int devs[2] = {dev0, dev1};
    const int peer[2] = {dev1, dev0};

    if (link == TpLink::P2P) {
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(devs[r]);
            const cudaError_t e = cudaDeviceEnablePeerAccess(peer[r], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
                err = "cannot enable P2P access CUDA" + std::to_string(devs[r]) + " -> CUDA" + std::to_string(peer[r]);
                return false;
            }
            cudaGetLastError();
        }
    }

    auto fail = [&](const std::string& msg) {
        tp_sync_free(pair);
        err = msg;
        return false;
    };

    // Mapped host abort & timeout flags shared by both ranks
    uint32_t* h_flags = nullptr;
    if (cudaHostAlloc(&h_flags, 2 * sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
        return fail("out of pinned memory for TP sync flags");
    h_flags[0] = 0u;
    h_flags[1] = 0u;
    uint32_t* d_flags = nullptr;
    if (cudaHostGetDevicePointer(&d_flags, h_flags, 0) != cudaSuccess) {
        cudaFreeHost(h_flags);
        return fail("TP sync flags are not mapped");
    }

    const size_t recv_bytes = (size_t) TpSync::kSlots * (size_t) max_f32_elems * sizeof(float);

    if (link == TpLink::Host) {
        const size_t logits_bytes = host_logits_elems > 0 ? (size_t) host_logits_elems * sizeof(float) : 0u;
        const size_t total = 2 * (align256(recv_bytes) + 256u + 256u) + align256(logits_bytes);
        uint8_t* h_reg = nullptr;
        if (cudaHostAlloc(&h_reg, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaFreeHost(h_flags);
            return fail("out of pinned memory for TP host link region");
        }
        std::memset(h_reg, 0, total);
        uint8_t* d_reg = nullptr;
        if (cudaHostGetDevicePointer(&d_reg, h_reg, 0) != cudaSuccess) {
            cudaFreeHost(h_reg);
            cudaFreeHost(h_flags);
            return fail("TP host link region is not mapped");
        }
        size_t off = 0;
        for (int r = 0; r < 2; ++r) {
            pair[r].h_region = (r == 0) ? h_reg : nullptr;
            pair[r].my_recv_f32 = reinterpret_cast<float*>(d_reg + off);
            off += align256(recv_bytes);
            pair[r].my_sig = reinterpret_cast<uint64_t*>(d_reg + off);
            off += 256u;
            pair[r].head_sig = reinterpret_cast<uint64_t*>(d_reg + off);
            off += 256u;
        }
        if (logits_bytes > 0) {
            pair[0].h_logits = pair[1].h_logits = reinterpret_cast<float*>(d_reg + off);
            pair[0].h_logits_elems = pair[1].h_logits_elems = host_logits_elems;
        }
    }

    for (int r = 0; r < 2; ++r) {
        TpSync& s = pair[r];
        s.dev = devs[r];
        s.peer_dev = peer[r];
        s.rank = r;
        s.max_f32_elems = max_f32_elems;
        s.link = link;
        s.h_abort = h_flags;
        s.h_timeout = h_flags + 1;
        s.d_abort = d_flags;
        s.d_timeout = d_flags + 1;

        const core::OnDevice on(devs[r]);
        auto alloc_zero = [&](void** ptr, size_t bytes) -> bool {
            if (cudaMalloc(ptr, bytes) != cudaSuccess) return false;
            return cudaMemset(*ptr, 0, bytes) == cudaSuccess;
        };
        if (!alloc_zero((void**) &s.my_epoch, sizeof(uint64_t)) ||
            !alloc_zero((void**) &s.arrive_cnt, sizeof(uint32_t)) ||
            !alloc_zero((void**) &s.local_ready, sizeof(uint64_t)) ||
            !alloc_zero((void**) &s.head_epoch, sizeof(uint64_t)) ||
            !alloc_zero((void**) &s.head_arrive, sizeof(uint32_t))) {
            return fail("out of VRAM allocating TP sync counters on CUDA" + std::to_string(devs[r]));
        }
        if (link == TpLink::P2P) {
            if (!alloc_zero((void**) &s.my_sig, sizeof(uint64_t)) ||
                !alloc_zero((void**) &s.head_sig, sizeof(uint64_t)) ||
                !alloc_zero((void**) &s.my_recv_f32, recv_bytes)) {
                return fail("out of VRAM allocating TP P2P inbox on CUDA" + std::to_string(devs[r]));
            }
        }
    }

    for (int r = 0; r < 2; ++r) {
        pair[r].peer_sig = pair[r ^ 1].my_sig;
        pair[r].peer_recv_f32 = pair[r ^ 1].my_recv_f32;
        pair[r].peer_head_sig = pair[r ^ 1].head_sig;
    }
    return true;
}

void tp_sync_free(TpSync pair[2]) {
    uint32_t* h_flags = pair[0].h_abort ? pair[0].h_abort : pair[1].h_abort;
    uint8_t* h_reg = pair[0].h_region ? pair[0].h_region : pair[1].h_region;
    for (int r = 0; r < 2; ++r) {
        TpSync& s = pair[r];
        if (s.dev >= 0) {
            const core::OnDevice on(s.dev);
            if (s.my_epoch) cudaFree(s.my_epoch);
            if (s.arrive_cnt) cudaFree(s.arrive_cnt);
            if (s.local_ready) cudaFree(s.local_ready);
            if (s.head_epoch) cudaFree(s.head_epoch);
            if (s.head_arrive) cudaFree(s.head_arrive);
            if (s.link == TpLink::P2P) {
                if (s.my_sig) cudaFree(s.my_sig);
                if (s.head_sig) cudaFree(s.head_sig);
                if (s.my_recv_f32) cudaFree(s.my_recv_f32);
            }
        }
        s = TpSync{};
    }
    if (h_reg) cudaFreeHost(h_reg);
    if (h_flags) cudaFreeHost(h_flags);
}

void tp_sync_abort(const TpSync& sync) {
    if (sync.h_abort) *reinterpret_cast<volatile uint32_t*>(sync.h_abort) = 1u;
}

bool tp_sync_timed_out(const TpSync& sync) {
    return (sync.h_timeout && *reinterpret_cast<const volatile uint32_t*>(sync.h_timeout) != 0u) ||
           (sync.h_abort && *reinterpret_cast<const volatile uint32_t*>(sync.h_abort) != 0u);
}

bool tp_sync_recover(TpSync pair[2], int wait_ms, std::string& err) {
    if (!tp_sync_timed_out(pair[0]) && !tp_sync_timed_out(pair[1])) return true;
    tp_sync_abort(pair[0]);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(wait_ms, 100));
    bool ok[2] = {false, false};
    std::thread th([&] {
        const core::OnDevice on(pair[1].dev);
        ok[1] = cudaDeviceSynchronize() == cudaSuccess;
    });
    {
        const core::OnDevice on(pair[0].dev);
        ok[0] = cudaDeviceSynchronize() == cudaSuccess;
    }
    th.join();
    (void) deadline;
    if (!ok[0] || !ok[1]) {
        err = "TP sync recovery failed: a card did not finish after abort";
        return false;
    }
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(pair[r].dev);
        cudaMemset(pair[r].my_epoch, 0, sizeof(uint64_t));
        cudaMemset(pair[r].arrive_cnt, 0, sizeof(uint32_t));
        cudaMemset(pair[r].local_ready, 0, sizeof(uint64_t));
        cudaMemset(pair[r].head_epoch, 0, sizeof(uint64_t));
        cudaMemset(pair[r].head_arrive, 0, sizeof(uint32_t));
        if (pair[r].link == TpLink::P2P) {
            cudaMemset(pair[r].my_sig, 0, sizeof(uint64_t));
            cudaMemset(pair[r].head_sig, 0, sizeof(uint64_t));
        } else {
            *pair[r].my_sig = 0ull;
            *pair[r].head_sig = 0ull;
        }
        cudaDeviceSynchronize();
    }
    if (pair[0].h_abort) *reinterpret_cast<volatile uint32_t*>(pair[0].h_abort) = 0u;
    if (pair[0].h_timeout) *reinterpret_cast<volatile uint32_t*>(pair[0].h_timeout) = 0u;
    return true;
}

void tp_allreduce_f32(const float* in_local, float* out, int n_elems, const TpSync& sync, void* stream) {
    if (n_elems <= 0) return;
    if ((n_elems & 3) != 0 || sync.max_f32_elems <= 0 || sync.my_recv_f32 == nullptr) {
        basalt::log::error("basalt museglimmer", "tp_allreduce_f32: invalid n_elems=%d (max %d)", n_elems, sync.max_f32_elems);
        std::exit(1);
    }
    if (n_elems > sync.max_f32_elems) {
        const int cap = sync.max_f32_elems & ~3;
        for (int off = 0; off < n_elems; off += cap)
            tp_allreduce_f32(in_local + off, out + off, std::min(cap, n_elems - off), sync, stream);
        return;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (n_elems <= 16384) {
        basalt::kernels::launch_pdl(tp_allreduce_1blk_kernel<512>, dim3(1), dim3(512), 0, cs,
                                    in_local, out, sync.my_recv_f32, sync.peer_recv_f32,
                                    n_elems, sync.max_f32_elems,
                                    sync.my_epoch, sync.my_sig, sync.peer_sig, sync.d_abort, sync.d_timeout);
    } else {
        const int blocks = n_elems >= 262144 ? 16 : 8;
        basalt::kernels::launch_pdl(tp_allreduce_multi_kernel<256>, dim3(blocks), dim3(256), 0, cs,
                                    in_local, out, sync.my_recv_f32, sync.peer_recv_f32,
                                    n_elems, sync.max_f32_elems,
                                    sync.my_epoch, sync.my_sig, sync.peer_sig,
                                    sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
    }
}

void tp_bcast_f32(const float* src_r0, float* dst_r1, int n_elems, const TpSync& sync, void* stream) {
    if (n_elems <= 0) return;
    if ((n_elems & 3) != 0 || sync.max_f32_elems <= 0) {
        basalt::log::error("basalt museglimmer", "tp_bcast_f32: invalid n_elems=%d (max %d)", n_elems, sync.max_f32_elems);
        std::exit(1);
    }
    if (n_elems > sync.max_f32_elems) {
        const int cap = sync.max_f32_elems & ~3;
        for (int off = 0; off < n_elems; off += cap)
            tp_bcast_f32(src_r0 ? src_r0 + off : nullptr, dst_r1 ? dst_r1 + off : nullptr,
                         std::min(cap, n_elems - off), sync, stream);
        return;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int blocks = n_elems <= 16384 ? 1 : (n_elems >= 262144 ? 16 : 8);
    if (sync.rank == 0) {
        basalt::kernels::launch_pdl(tp_bcast_send_kernel<256>, dim3(blocks), dim3(256), 0, cs,
                                    src_r0, sync.peer_recv_f32, n_elems, sync.max_f32_elems,
                                    sync.my_epoch, sync.my_sig, sync.peer_sig,
                                    sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
    } else {
        basalt::kernels::launch_pdl(tp_bcast_recv_kernel<256>, dim3(blocks), dim3(256), 0, cs,
                                    dst_r1, sync.my_recv_f32, n_elems, sync.max_f32_elems,
                                    sync.my_epoch, sync.my_sig, sync.peer_sig,
                                    sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
    }
}

void tp_push_logits_f32(const float* local_y, float* peer_logits_dst, int T, int r1, int ld_dst,
                        const TpSync& sync, void* stream) {
    if (T <= 0 || r1 <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool host = sync.link == TpLink::Host;
    float* dst = host ? sync.h_logits : peer_logits_dst;
    const int dst_ld = host ? r1 : ld_dst;
    const int blocks = 16;
    basalt::kernels::launch_pdl(tp_push_logits_kernel<256>, dim3(blocks), dim3(256), 0, cs,
                                local_y, dst, T, r1 >> 2, dst_ld >> 2,
                                sync.head_epoch, sync.peer_head_sig, sync.head_arrive);
}

void tp_wait_logits(float* dst_r1, int T, int r1, int ld_dst, const TpSync& sync, void* stream) {
    if (T <= 0 || r1 <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    basalt::kernels::launch_pdl(tp_wait_logits_kernel, dim3(1), dim3(32), 0, cs,
                                sync.head_epoch, sync.head_sig, sync.d_abort, sync.d_timeout);
    if (sync.link == TpLink::Host && sync.h_logits != nullptr) {
        const int blocks = 16;
        tp_scatter_logits_kernel<256><<<blocks, 256, 0, cs>>>(sync.h_logits, dst_r1, T, r1 >> 2, ld_dst >> 2);
    }
}

void tp_add_f32(float* inout, const float* peer, int64_t n_elems, void* stream) {
    if (n_elems <= 0) return;
    const int64_t n4 = n_elems >> 2;
    const int blocks = (int) std::min<int64_t>(256, (n4 + 255) / 256);
    tp_add_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<float4*>(inout), reinterpret_cast<const float4*>(peer), n4);
}

}  // namespace basalt::models::museglimmer
