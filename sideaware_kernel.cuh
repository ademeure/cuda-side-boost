#include <cuda_runtime.h>

//#define DYNAMIC_L2_SIDE_ARRAY

#ifndef KERNEL_NAME
#define KERNEL_NAME sideaware_elementwise
#endif

#if __CUDA_ARCH__ >= 1000
constexpr size_t vector_bytes = 32;
#define UNROLLED 4
#else
constexpr size_t vector_bytes = 16;
#define UNROLLED 8
#endif

#ifndef LAUNCH_BOUNDS
#define LAUNCH_BOUNDS __launch_bounds__(1024, 1)
#endif
#ifndef DISCARD_INPUTS
constexpr bool input_discard[4] = {0,0,0,0};
#endif

#ifndef FORCE_WRONG_SIDE
#define FORCE_WRONG_SIDE false
#endif
#ifndef FORCE_RANDOM_SIDE
#define FORCE_RANDOM_SIDE false
#endif

#ifndef CUSTOM_VECTOR_OP
__device__ void vector_op(size_type vec_idx, int vec_size,
                          o0 *out0, o1 *out1, o2 *out2, o3 *out3,
                          const i0 *in0, const i1 *in1, const i2 *in2, const i3 *in3,
                          int* sideband_memory, int sideband_value) {
    for (int i = 0; i < vec_size; i++) {
        elementwise_op(vec_idx * vec_size + i, sideband_value,
                       out0[i], out1[i], out2[i], out3[i],
                       in0[i], in1[i], in2[i], in3[i]);
    }
}
#endif

#ifndef CUSTOM_IDX_FUNC
__device__ bool indexing(size_type vec_idx, int vec_size,
                         size_type &idx_i0, size_type &idx_i1, size_type &idx_i2, size_type &idx_i3,
                         int* sideband_memory, int sideband_value) {
    idx_i0 = vec_idx;
    idx_i1 = vec_idx;
    idx_i2 = vec_idx;
    idx_i3 = vec_idx;
    return false;
}
#endif

template<typename T, size_t N>
struct packed {
    T data[N];
    __device__ __forceinline__ T& operator[](int index) { return data[index]; }
    __device__ __forceinline__ const T& operator[](int index) const { return data[index]; }
    __device__ __forceinline__ T* operator+() { return data; }
    __device__ __forceinline__ const T* operator+() const { return data; }
};

constexpr bool sideaware_for_o0 = sizeof(o0) > sizeof(i0);
constexpr int vec_size = vector_bytes / (sideaware_for_o0 ? sizeof(o0) : sizeof(i0));

typedef packed<o0, vec_size> vo0;
typedef packed<o1, vec_size> vo1;
typedef packed<o2, vec_size> vo2;
typedef packed<o3, vec_size> vo3;
typedef packed<i0, vec_size> vi0;
typedef packed<i1, vec_size> vi1;
typedef packed<i2, vec_size> vi2;
typedef packed<i3, vec_size> vi3;

template<bool evict = false, typename T>
__device__ __forceinline__ T load(const T * __restrict__ src) {
    #if __CUDA_ARCH__ >= 1000
    if constexpr (sizeof(T) == 32) {
        int tmp[8];
        #define LD_GLOBAL_V8(CACHE) asm volatile( \
            "ld.global." CACHE ".v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];" \
            : "=r"(tmp[0]), "=r"(tmp[1]), "=r"(tmp[2]), "=r"(tmp[3]), \
              "=r"(tmp[4]), "=r"(tmp[5]), "=r"(tmp[6]), "=r"(tmp[7]) \
            : "l"(src))
        if constexpr (evict) { LD_GLOBAL_V8("cs"); } else { LD_GLOBAL_V8("cg"); }
        #undef LD_GLOBAL_V8
        return *(T*)tmp;
    }
    #endif
    if constexpr (sizeof(T) == 16) {
        int4 data = evict ? __ldcs((const int4*)src) : __ldcg((const int4*)src);
        return *(T*)&data;
    } else if constexpr (sizeof(T) == 8) {
        int2 data = evict ? __ldcs((const int2*)src) : __ldcg((const int2*)src);
        return *(T*)&data;
    } else if constexpr (sizeof(T) == 4) {
        int data = evict ? __ldcs((const int*)src) : __ldcg((const int*)src);
        return *(T*)&data;
    }
    return *src;
}

template<bool writeback = true, typename T>
__device__ __forceinline__ void store(T* __restrict__ ptr, const T &value) {
    T* aligned_ptr = (T*)__builtin_assume_aligned(ptr, sizeof(T));
    aligned_ptr[0] = value;
}

template<typename T, typename U>
struct is_same { static constexpr bool value = false; };
template<typename T>
struct is_same<T, T> { static constexpr bool value = true; };

__device__ __forceinline__ void discard_inputs(
    const vi0 * input0, const vi1 * input1, const vi2 * input2, const vi3 * input3) {
    if (input_discard[0] && !is_same<i0, unused>::value && (size_t)input0 % 128 == 0)
        asm volatile("discard.global.L2 [%0], 128;\n" : : "l"(input0));
    if (input_discard[1] && !is_same<i1, unused>::value && (size_t)input1 % 128 == 0)
        asm volatile("discard.global.L2 [%0], 128;\n" : : "l"(input1));
    if (input_discard[2] && !is_same<i2, unused>::value && (size_t)input2 % 128 == 0)
        asm volatile("discard.global.L2 [%0], 128;\n" : : "l"(input2));
    if (input_discard[3] && !is_same<i3, unused>::value && (size_t)input3 % 128 == 0)
        asm volatile("discard.global.L2 [%0], 128;\n" : : "l"(input3));
}

typedef struct {
    unsigned char side_index[MAX_SM];
} param_sm_side_t;

constexpr int WARP_SIZE = 32;
constexpr int CHUNK_VECTORS = 4096 / vector_bytes;
constexpr int DOUBLE_CHUNK_VECTORS = 2 * CHUNK_VECTORS;
constexpr int EPILOGUE_WARPS_PER_SIDE = DOUBLE_CHUNK_VECTORS / WARP_SIZE;

extern "C" __global__ LAUNCH_BOUNDS void KERNEL_NAME(
        size_type num_vectors,
        vo0* __restrict__ output0, vo1* __restrict__ output1,
        vo2* __restrict__ output2, vo3* __restrict__ output3,
        const vi0 * __restrict__ input0, const vi1 * __restrict__ input1,
        const vi2 * __restrict__ input2, const vi3 * __restrict__ input3,
        int* mem, int val,
        int num_sm_per_side,
        int* zeroed_scratch_buffer,
        const __grid_constant__ param_sm_side_t params
        #ifdef DYNAMIC_L2_SIDE_ARRAY
        , void* universal_base
        , char* page_sides
        , char* prefetch_page_table_ptr
        #endif
        ) {

    static_assert(WARP_SIZE * UNROLLED == CHUNK_VECTORS,
        "UNROLLED must be set so that 1 warp handles exactly 1 chunk (4KiB)");

    int smid;
    asm volatile("mov.u32 %0, %smid;\n" : "=r"(smid) :);
    int sm_side = params.side_index[smid] & 1;

    int lane;
    asm("mov.u32 %0, %laneid;\n" : "=r"(lane) :);
    int warp_id = threadIdx.y;

    #ifdef DYNAMIC_L2_SIDE_ARRAY
    asm("prefetch.global.L1 [%0];\n\t" :: "l"(prefetch_page_table_ptr));
    #endif

    #ifdef DYNAMIC_LOAD_BALANCE
    int* my_counter = &zeroed_scratch_buffer[sm_side * (4096 / sizeof(int))];
    __shared__ int shared_dc_base[2];
    int shared_dc_idx = 0;
    int dc = 0;
    asm volatile(".reg .pred P;\n\t"
                 "setp.eq.s32 P, %4, 0;\n\t"
                 "@P setp.eq.s32 P, %5, 0;\n\t"
                 "@!P bra skip;\n\t"
                 "atom.global.add.u32 %0, [%1], %2;\n\t"
                 "st.shared.b32 [%3], %0;\n\t"
                 "skip:\n\t"
                 : "+r"(dc)
                 : "l"(my_counter), "r"(blockDim.y), "l"(&shared_dc_base[0]),
                   "r"(warp_id), "r"(lane));
    __syncthreads();
    #else
    int sm_side_index = params.side_index[smid] >> 1;
    if (sm_side_index >= num_sm_per_side) return;
    int warps_per_side = num_sm_per_side * blockDim.y;
    int dc = (sm_side_index * blockDim.y) + warp_id;
    #endif

    size_t base64 = (sideaware_for_o0 ? (size_t)output0 : (size_t)input0);
    unsigned int base = base64 & 0xFFFFFFFFULL;
    base /= vector_bytes;

    size_type prologue_vectors = 0;
    unsigned int base_mod = base % DOUBLE_CHUNK_VECTORS;
    if (base_mod > 0) {
        prologue_vectors = (size_type)(DOUBLE_CHUNK_VECTORS - base_mod);
        if (prologue_vectors > num_vectors) prologue_vectors = num_vectors;
    }
    size_type aligned_vectors = num_vectors - prologue_vectors;
    int num_double_chunks = aligned_vectors / (size_type)DOUBLE_CHUNK_VECTORS;

    #ifdef DYNAMIC_L2_SIDE_ARRAY
    size_t page_offset = base64 - (size_t)universal_base + prologue_vectors * vector_bytes;
    #endif

    size_type offsets[UNROLLED];
    bool skip[UNROLLED];
    vi0 in0[UNROLLED];
    vi1 in1[UNROLLED];
    vi2 in2[UNROLLED];
    vi3 in3[UNROLLED];
    vo0 out0;
    vo1 out1;
    vo2 out2;
    vo3 out3;

    #pragma unroll 1
    for (;;) {
        #ifdef DYNAMIC_LOAD_BALANCE
        dc = shared_dc_base[shared_dc_idx] + warp_id;
        #endif

        if (dc >= num_double_chunks) break;
        int actual_dc = reverse_order ? (num_double_chunks - 1 - dc) : dc;
        size_type dc_base = prologue_vectors + (size_type)actual_dc * DOUBLE_CHUNK_VECTORS;

        unsigned int lsb_bits = base + (dc_base & 0xFFFFFFFF);
        int side = __popc(lsb_bits & HASH) & 1;

        #ifdef DYNAMIC_L2_SIDE_ARRAY
        int page_idx = (page_offset + actual_dc * 8192) / (2 * 1024 * 1024);
        side ^= page_sides[page_idx];
        #endif
        if constexpr (FORCE_WRONG_SIDE) side ^= 1;
        if constexpr (FORCE_RANDOM_SIDE) side = 0;

        int use_second_chunk = sm_side ^ side;
        size_type chunk_base = dc_base + (use_second_chunk * CHUNK_VECTORS) + lane;

        #pragma unroll 8
        for (int j = 0; j < UNROLLED; j++) {
            size_type offset = chunk_base + (j * WARP_SIZE);

            offsets[j] = offset;
            size_type offsets_i[4] = {0};
            skip[j] = indexing(offset, vec_size, offsets_i[0], offsets_i[1], offsets_i[2], offsets_i[3], mem, val);

            if (skip[j] == false) {
                in0[j] = load<input_evict[0]>(input0 + offsets_i[0]);
                in1[j] = load<input_evict[1]>(input1 + offsets_i[1]);
                in2[j] = load<input_evict[2]>(input2 + offsets_i[2]);
                in3[j] = load<input_evict[3]>(input3 + offsets_i[3]);
            }
        }

        #ifdef DYNAMIC_LOAD_BALANCE
        shared_dc_idx ^= 1;
        asm volatile("@!P bra skip_inner;\n\t"
                     "atom.global.add.u32 %0, [%1], %2;\n\t"
                     "st.shared.b32 [%3], %0;\n\t"
                     "skip_inner:\n\t"
                     : "+r"(dc)
                     : "l"(my_counter), "r"(blockDim.y), "l"(&shared_dc_base[shared_dc_idx]));
        __syncthreads();
        #else
        dc += warps_per_side;
        #endif

        #pragma unroll 8
        for (int j = 0; j < UNROLLED; j++) {
            if (skip[j] == false) {
                size_type offset = offsets[j];
                vector_op(offset, vec_size, +out0, +out1, +out2, +out3, +in0[j], +in1[j], +in2[j], +in3[j], mem, val);
                store(output0 + offset, out0);
                store(output1 + offset, out1);
                store(output2 + offset, out2);
                store(output3 + offset, out3);
            }
        }

        #ifdef DISCARD_INPUTS
        #pragma unroll 8
        for (int j = 0; j < UNROLLED; j++) {
            if (skip[j] == false) {
                size_type offsets_i[4] = {0};
                indexing(offsets[j], vec_size, offsets_i[0], offsets_i[1], offsets_i[2], offsets_i[3], mem, val);
                discard_inputs(input0+offsets_i[0], input1+offsets_i[1], input2+offsets_i[2], input3+offsets_i[3]);
            }
        }
        #endif
    }

    size_type tail_start = prologue_vectors + (size_type)num_double_chunks * DOUBLE_CHUNK_VECTORS;
    #ifdef DYNAMIC_LOAD_BALANCE
    int local_idx = dc - num_double_chunks;
    bool do_epilogue = (dc < num_double_chunks + 2 * EPILOGUE_WARPS_PER_SIDE);
    #else
    int epilogue_sm_start = num_sm_per_side - 2 * EPILOGUE_WARPS_PER_SIDE;
    int local_idx = sm_side_index - epilogue_sm_start;
    bool do_epilogue = (warp_id == 0 && sm_side_index >= epilogue_sm_start);
    #endif
    if (do_epilogue) {
        const bool is_prologue = (local_idx < EPILOGUE_WARPS_PER_SIDE);
        const int chunk_idx = local_idx % EPILOGUE_WARPS_PER_SIDE;
        const size_type start = is_prologue ? (size_type)chunk_idx * WARP_SIZE
                                            : tail_start + (size_type)chunk_idx * WARP_SIZE;
        const size_type raw_end = start + WARP_SIZE;
        const size_type end = is_prologue ? (raw_end < prologue_vectors ? raw_end : prologue_vectors)
                                            : (raw_end < num_vectors ? raw_end : num_vectors);

        size_type offset = start + lane;
        if (offset < end) {
            unsigned int lsb_bits = base + (offset & 0xFFFFFFFF);
            int side = __popc(lsb_bits & HASH) & 1;

            #ifdef DYNAMIC_L2_SIDE_ARRAY
            int page_idx = (page_offset + offset * vector_bytes) / (2 * 1024 * 1024);
            side ^= page_sides[page_idx];
            #endif
            if constexpr (FORCE_WRONG_SIDE) side ^= 1;
            if constexpr (FORCE_RANDOM_SIDE) side = 0;

            if (side == sm_side) {
                size_type offsets_i[4] = {0};
                bool should_skip = indexing(offset, vec_size, offsets_i[0], offsets_i[1], offsets_i[2], offsets_i[3], mem, val);
                if (!should_skip) {
                    in0[0] = load<input_evict[0]>(input0 + offsets_i[0]);
                    in1[0] = load<input_evict[1]>(input1 + offsets_i[1]);
                    in2[0] = load<input_evict[2]>(input2 + offsets_i[2]);
                    in3[0] = load<input_evict[3]>(input3 + offsets_i[3]);
                    vector_op(offset, vec_size, +out0, +out1, +out2, +out3, +in0[0], +in1[0], +in2[0], +in3[0], mem, val);
                    store(output0 + offset, out0);
                    store(output1 + offset, out1);
                    store(output2 + offset, out2);
                    store(output3 + offset, out3);
                    #ifdef DISCARD_INPUTS
                    discard_inputs(input0+offsets_i[0], input1+offsets_i[1], input2+offsets_i[2], input3+offsets_i[3]);
                    #endif
                }
            }
        }
    }
}
