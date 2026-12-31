#include "w1a1.cuh"
#include "ggml-impl.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace {
struct bitdraft_pack_w1_stats {
    int  wide_mode = 0; // 0=off, 1=tile16, 2=tile32
    bool trace     = false;
    std::atomic<uint64_t> swiglu_wide32 {0};
    std::atomic<uint64_t> swiglu_wide16 {0};
    std::atomic<uint64_t> swiglu_narrow {0};
    std::atomic<uint64_t> down_wide32   {0};
    std::atomic<uint64_t> down_wide16   {0};
    std::atomic<uint64_t> down_narrow   {0};
    std::atomic<uint64_t> pack_fast     {0};
    std::atomic<uint64_t> pack_tiled    {0};
    std::atomic<int64_t>  max_n         {0};

    bitdraft_pack_w1_stats() {
        const char * w = std::getenv("BITDRAFT_PACK_W1WIDE");
        const char * t = std::getenv("BITDRAFT_PACK_TRACE");
        wide_mode = w != nullptr ? std::atoi(w) : 0;
        trace     = t != nullptr && std::atoi(t) > 0;
    }

    void record_n(int64_t n) {
        int64_t prev = max_n.load(std::memory_order_relaxed);
        while (n > prev && !max_n.compare_exchange_weak(prev, n, std::memory_order_relaxed)) {}
    }

    ~bitdraft_pack_w1_stats() {
        const uint64_t tot = swiglu_wide32.load() + swiglu_wide16.load() + swiglu_narrow.load() +
                             down_wide32.load() + down_wide16.load() + down_narrow.load();
        if ((wide_mode > 0 || trace) && tot > 0) {
            fprintf(stderr,
                "BITDRAFT_PACK_W1 summary mode=%d swiglu_wide32=%llu swiglu_wide16=%llu swiglu_narrow=%llu "
                "down_wide32=%llu down_wide16=%llu down_narrow=%llu pack_fast=%llu pack_tiled=%llu max_n=%lld\n",
                wide_mode,
                (unsigned long long) swiglu_wide32.load(),
                (unsigned long long) swiglu_wide16.load(),
                (unsigned long long) swiglu_narrow.load(),
                (unsigned long long) down_wide32.load(),
                (unsigned long long) down_wide16.load(),
                (unsigned long long) down_narrow.load(),
                (unsigned long long) pack_fast.load(),
                (unsigned long long) pack_tiled.load(),
                (long long) max_n.load());
        }
    }
};

static bitdraft_pack_w1_stats & get_pack_w1_stats() {
    static bitdraft_pack_w1_stats st;
    return st;
}
} // namespace

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Fixed finite-reciprocal-v2 A8 quantizer from the retained packed runtime.
// One token per block; byte codes are token-major. Compile with --ftz=false.
static __device__ float gained_value(const float * row,const float * gains,int64_t j) {
    if(!gains) return row[j];
    const float gain=gains[j];
    if(!isfinite(gain) || gain<=0) __trap();
    return __fmul_rn(row[j],gain);
}
static __global__ void w1ax_quantize(
        const float * activations, int64_t k, int8_t * codes, float * scales, float * sums, int bits, int mode, float clip, const float * gains) {
    __shared__ uint32_t maxima[256];
    __shared__ float token_absmax;
    __shared__ int totals[256];
    const int qmax = bits <= 2 ? 1 : (1 << (bits-1))-1;
    const int64_t token = blockIdx.x;
    const float * row = activations + token*k;
    uint32_t local_max = 0;
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) {
        const float value=gained_value(row,gains,i);
        const uint32_t magnitude = __float_as_uint(value) & 0x7fffffffu;
        if (magnitude >= 0x7f800000u) __trap(); // never silently quantize NaN/Inf
        local_max = max(local_max, magnitude);
    }
    maxima[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) maxima[threadIdx.x] = max(maxima[threadIdx.x], maxima[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        token_absmax = mode == 0 ? __uint_as_float(maxima[0]) : clip;
        if (!isfinite(token_absmax) || token_absmax < 0 || (mode != 0 && token_absmax == 0)) __trap();
        scales[token] = __fdiv_rn(token_absmax, (float) qmax);
    }
    __syncthreads();
    const bool zero = (__float_as_uint(token_absmax) & 0x7fffffffu) == 0;
    const float inv = zero ? 0.0f : __fdiv_rn((float) qmax, token_absmax);
    const bool finite_inv = (__float_as_uint(inv) & 0x7f800000u) != 0x7f800000u;
    int total=0;
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) {
        // If the reciprocal overflows on a tiny finite row, retain divide-then-
        // multiply F64 arithmetic, casting to F32 before integer RNE.
        const float value=gained_value(row,gains,i);
        const float normalized = zero ? 0.0f : finite_inv ? __fmul_rn(value, inv) :
            __double2float_rn((double) value/(double) token_absmax*(double) qmax);
        const int code = bits == 1 ? (value >= 0 ? 1 : -1) : max(-qmax, min(qmax, __float2int_rn(fminf((float)qmax,fmaxf(-(float)qmax,normalized)))));
        codes[token*k + i] = (int8_t) code;
        total += code;
    }
    totals[threadIdx.x]=total; __syncthreads();
    for(int stride=128;stride>0;stride/=2) { if(threadIdx.x<stride) totals[threadIdx.x]+=totals[threadIdx.x+stride]; __syncthreads(); }
    if(threadIdx.x==0) sums[token]=__fmul_rn((float)totals[0],scales[token]);
}

// Execution-only alternatives; preserve explicit F32 multiply/add ordering.
template<int T> static __global__ void exec_known_bound(
 const float* x,int64_t k,int8_t* q,float* scales,float* sums,int bits,float clip,const float* gains) {
 const int token=blockIdx.x;
 if(!isfinite(clip)||clip<=0) __trap();
 const int qm=bits<=2?1:(1<<(bits-1))-1;
 const float beta=__fdiv_rn(clip,float(qm)),inv=__fdiv_rn(float(qm),clip);
 int total=0;
 for(int64_t j=threadIdx.x;j<k;j+=T){
  float v=gained_value(x+token*k,gains,j);
  if((__float_as_uint(v)&0x7fffffffu)>=0x7f800000u)__trap();
  int c;
  if(bits==1)c=v>=0?1:-1;
  else {
   float z=isfinite(inv)?__fmul_rn(v,inv):__double2float_rn(double(v)/double(clip)*double(qm));
   c=max(-qm,min(qm,__float2int_rn(fminf(float(qm),fmaxf(-float(qm),z)))));
  }
  q[token*k+j]=int8_t(c);total+=c;
 }
 for(int d=16;d;d/=2)total+=__shfl_down_sync(0xffffffff,total,d);
 __shared__ int warp_totals[T/32];
 if((threadIdx.x&31)==0)warp_totals[threadIdx.x/32]=total;
 if(T>32)__syncthreads();
 if(threadIdx.x==0){int sum=0;for(int i=0;i<T/32;++i)sum+=warp_totals[i];scales[token]=beta;sums[token]=__fmul_rn(float(sum),beta);}
}
static __device__ __forceinline__ float exec_affine(int v,float a,float b,float mid,float s){
 if((__float_as_uint(a)&0x80000000u)||!isfinite(a)||(__float_as_uint(b)&0x80000000u)||!isfinite(b))__trap();
 return __fadd_rn(__fmul_rn(__fmul_rn(float(v),a),b),__fmul_rn(mid,s));
}
static __device__ __forceinline__ uint32_t exec_sign4(uint32_t signs){
 const uint32_t spread=((signs&15u)*0x00204081u)&0x01010101u;
 return ((spread^0x01010101u)*0xfeu)|0x01010101u;
}
template<int C> static __global__ void exec_cross_dot(
 const uint32_t*w,const float*a,const int8_t*q,const float*b,int64_t m,int64_t k,int64_t words,float*y,const float*mid,const float*s,int64_t n){
 int64_t row=blockIdx.x*4+threadIdx.y;int lane=threadIdx.x;int acc[C]={};
 if(row<m)for(int64_t i=lane*4;i<k;i+=128){
  int sign=exec_sign4(w[row*words+i/32]>>(i%32));
  #pragma unroll
  for(int t=0;t<C;++t)if(t<n)acc[t]=__dp4a(*(const int*)(q+t*k+i),sign,acc[t]);
 }
 #pragma unroll
 for(int t=0;t<C;++t){
  for(int d=16;d;d/=2)acc[t]+=__shfl_down_sync(0xffffffff,acc[t],d);
  if(row<m && t<n && lane==0)y[t*m+row]=exec_affine(acc[t],a[row],b[t],mid?mid[row]:0,s[t]);
 }
}
static __global__ void exec_mma_dot(
 const uint32_t*w,const float*a,const int8_t*q,const float*b,int64_t m,int64_t k,int64_t words,float*y,const float*mid,const float*s,int64_t n){
 const int lane=threadIdx.x,g=lane/4,t=lane%4;
 const int rowbase=(blockIdx.x*4+threadIdx.y)*16;
 int c[4]={};
 for(int j=0;j<k;j+=32){
  uint32_t ar[4];
  #pragma unroll
  for(int z=0;z<4;++z){int row=rowbase+g+(z%2)*8;int shift=t*4+(z/2)*16;ar[z]=row<m?exec_sign4(w[row*words+j/32]>>shift):0;}
  uint32_t br0=g<n?*(const uint32_t*)(q+g*k+j+t*4):0;
  uint32_t br1=g<n?*(const uint32_t*)(q+g*k+j+t*4+16):0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]) : "r"(ar[0]),"r"(ar[1]),"r"(ar[2]),"r"(ar[3]),"r"(br0),"r"(br1));
#else
  (void)ar;
  (void)br0;
  (void)br1;
  __trap();
#endif
 }
 #pragma unroll
 for(int z=0;z<4;++z){int row=rowbase+g+(z/2)*8,col=t*2+(z%2);if(row<m && col<n)y[col*m+row]=exec_affine(c[z],a[row],b[col],mid?mid[row]:0,s[col]);}
}

// Multi-block fixed-bound preparation; workspace and completion are charged.
template<int B> static __global__ void exec_tiled_codes(const float*x,const float*g,int64_t k,int bits,float clip,int8_t*q,int*partial,int tiles){
 int token=blockIdx.y,j=blockIdx.x*256+threadIdx.x,qm=B?((B<=2)?1:(1<<(B-1))-1):((bits<=2)?1:(1<<(bits-1))-1),c=0;
 if(!isfinite(clip)||clip<=0)__trap();
 if(j<k){float v=gained_value(x+token*k,g,j);if(!isfinite(v))__trap();
  if((B?B:bits)==1)c=v>=0?1:-1;else{float inv=__fdiv_rn(float(qm),clip);float z=isfinite(inv)?__fmul_rn(v,inv):__double2float_rn(double(v)/double(clip)*qm);c=max(-qm,min(qm,__float2int_rn(fminf(float(qm),fmaxf(-float(qm),z)))));}q[token*k+j]=int8_t(c);
 }
 for(int d=16;d;d/=2)c+=__shfl_down_sync(0xffffffff,c,d);__shared__ int ws[8];if((threadIdx.x&31)==0)ws[threadIdx.x/32]=c;__syncthreads();if(threadIdx.x==0){int total=0;for(int i=0;i<8;++i)total+=ws[i];partial[token*tiles+blockIdx.x]=total;}
}
static __global__ void exec_tiled_finish(const int*p,int tiles,int bits,float clip,float*b,float*s){int token=blockIdx.x,sum=0;for(int i=threadIdx.x;i<tiles;i+=32)sum+=p[token*tiles+i];for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);if(threadIdx.x==0){int qm=bits<=2?1:(1<<(bits-1))-1;float beta=__fdiv_rn(clip,float(qm));b[token]=beta;s[token]=__fmul_rn(float(sum),beta);}}

__device__ __forceinline__ uint32_t spread_u8(uint32_t nibble) {
  return ((nibble & 15u) * 0x00204081u) & 0x01010101u;
}

__device__ __forceinline__ uint32_t spread_s8(uint32_t nibble) {
  return ((spread_u8(nibble) ^ 0x01010101u) * 0xfeu) | 0x01010101u;
}


template<int TILES>
__device__ __forceinline__ uint32_t expand_signs(uint32_t nibble) {
    if constexpr (TILES == 2) {
        return 0xffffffffu - 0xfeu * spread_u8(nibble);
    }
    return spread_s8(nibble);
}

template <int SPLIT, bool UNSIGNED>
__global__ void __launch_bounds__(SPLIT * 32)
    recovered_imma(const uint32_t *weights, const float *weight_scales,
                  const int8_t *codes, const int32_t *code_sums,
                  const float *act_scales, int64_t m, int64_t k, int64_t words,
                  float *output, int32_t *raw_dots, const float *midpoints, const float *sums, int n) {
  __shared__ int32_t partial[SPLIT][4][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int group = lane >> 2, in_group = lane & 3;
  const int64_t row0 = (int64_t)blockIdx.x * 16 + group, row1 = row0 + 8;
  int32_t acc[4] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const bool token_ok = group < n;
  const int8_t *token_codes = codes + (int64_t)(token_ok ? group : 0) * k;
  for (int64_t base = (int64_t)warp * 4; base < words; base += SPLIT * 4) {
    const uint4 w0 = row0 < m ? *(const uint4 *)(weights + row0 * words + base)
                              : make_uint4(0, 0, 0, 0);
    const uint4 w1 = row1 < m ? *(const uint4 *)(weights + row1 * words + base)
                              : make_uint4(0, 0, 0, 0);
    const uint32_t r0[4] = {w0.x, w0.y, w0.z, w0.w};
    const uint32_t r1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int64_t kk = (base + j) * 32;
      const int lo = in_group * 4, hi = 16 + in_group * 4;
      const uint32_t a0 = UNSIGNED ? spread_u8(r0[j] >> lo) : spread_s8(r0[j] >> lo);
      const uint32_t a1 = UNSIGNED ? spread_u8(r1[j] >> lo) : spread_s8(r1[j] >> lo);
      const uint32_t a2 = UNSIGNED ? spread_u8(r0[j] >> hi) : spread_s8(r0[j] >> hi);
      const uint32_t a3 = UNSIGNED ? spread_u8(r1[j] >> hi) : spread_s8(r1[j] >> hi);
      const uint32_t b0 = token_ok ? *(const uint32_t *)(token_codes + kk + lo) : 0u;
      const uint32_t b1 = token_ok ? *(const uint32_t *)(token_codes + kk + hi) : 0u;
      if constexpr (UNSIGNED) {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      } else {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
  }
#else
  (void)weights;
  (void)codes;
  (void)words;
  __trap();
#endif
#pragma unroll
  for (int i = 0; i < 4; ++i)
    partial[warp][i][lane] = acc[i];
  __syncthreads();
  if (warp != 0)
    return;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int32_t s = 0;
#pragma unroll
    for (int w = 0; w < SPLIT; ++w)
      s += partial[w][i][lane];
    const int64_t row = i < 2 ? row0 : row1;
    const int token = in_group * 2 + (i & 1);
    if (row < m && token < n) {
      const int32_t dot = UNSIGNED ? 2 * s - code_sums[token] : s;
      if (raw_dots)
        raw_dots[token * m + row] = dot;
      output[(int64_t)token * m + row] = exec_affine(dot,weight_scales[row],act_scales[token],midpoints ? midpoints[row] : 0.0f,sums[token]);
    }
  }
}

template <int SPLIT, int TILES, bool UNSIGNED>
__global__ void __launch_bounds__(SPLIT * 32)
    wide_imma_n(const uint32_t *weights, const float *weight_scales,
                const int8_t *codes, const int32_t *code_sums,
                const float *act_scales, int64_t m, int64_t k, int64_t words,
                float *output, int32_t *raw_dots, const float *midpoints, const float *sums, int n) {
  static_assert(SPLIT >= TILES, "wide_imma_n requires SPLIT >= TILES");
  __shared__ int32_t partial[TILES][SPLIT][4][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int group = lane >> 2, in_group = lane & 3;
  const int64_t row0 = (int64_t)blockIdx.x * 16 + group, row1 = row0 + 8;
  int32_t acc[TILES][4] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  bool tok_ok[TILES];
  const int8_t *token_codes[TILES];
#pragma unroll
  for (int tile = 0; tile < TILES; ++tile) {
    const int tok = tile * 8 + group;
    tok_ok[tile] = tok < n;
    token_codes[tile] = codes + (int64_t)(tok_ok[tile] ? tok : 0) * k;
  }
  for (int64_t base = (int64_t)warp * 4; base < words; base += SPLIT * 4) {
    const uint4 w0 = row0 < m ? *(const uint4 *)(weights + row0 * words + base)
                              : make_uint4(0, 0, 0, 0);
    const uint4 w1 = row1 < m ? *(const uint4 *)(weights + row1 * words + base)
                              : make_uint4(0, 0, 0, 0);
    const uint32_t r0[4] = {w0.x, w0.y, w0.z, w0.w};
    const uint32_t r1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int64_t kk = (base + j) * 32;
      const int lo = in_group * 4, hi = 16 + in_group * 4;
      const uint32_t a0 = UNSIGNED ? spread_u8(r0[j] >> lo) : expand_signs<TILES>(r0[j] >> lo);
      const uint32_t a1 = UNSIGNED ? spread_u8(r1[j] >> lo) : expand_signs<TILES>(r1[j] >> lo);
      const uint32_t a2 = UNSIGNED ? spread_u8(r0[j] >> hi) : expand_signs<TILES>(r0[j] >> hi);
      const uint32_t a3 = UNSIGNED ? spread_u8(r1[j] >> hi) : expand_signs<TILES>(r1[j] >> hi);
#pragma unroll
      for (int tile = 0; tile < TILES; ++tile) {
        const uint32_t b0 = (TILES == 2 || tok_ok[tile]) ? *(const uint32_t *)(token_codes[tile] + kk + lo) : 0u;
        const uint32_t b1 = (TILES == 2 || tok_ok[tile]) ? *(const uint32_t *)(token_codes[tile] + kk + hi) : 0u;
        if constexpr (UNSIGNED) {
          asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
              : "+r"(acc[tile][0]), "+r"(acc[tile][1]), "+r"(acc[tile][2]), "+r"(acc[tile][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        } else {
          asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
              : "+r"(acc[tile][0]), "+r"(acc[tile][1]), "+r"(acc[tile][2]), "+r"(acc[tile][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
    }
  }
#else
  (void)weights;
  (void)codes;
  (void)words;
  __trap();
#endif
#pragma unroll
  for (int tile = 0; tile < TILES; ++tile) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      partial[tile][warp][i][lane] = acc[tile][i];
  }
  __syncthreads();
  if (warp >= TILES)
    return;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int32_t s = 0;
#pragma unroll
    for (int w = 0; w < SPLIT; ++w)
      s += partial[warp][w][i][lane];
    const int64_t row = i < 2 ? row0 : row1;
    const int token = warp * 8 + in_group * 2 + (i & 1);
    if (row < m && token < n) {
      const int32_t dot = UNSIGNED ? 2 * s - code_sums[token] : s;
      if (raw_dots)
        raw_dots[(int64_t)token * m + row] = dot;
      output[(int64_t)token * m + row] = exec_affine(dot, weight_scales[row], act_scales[token], midpoints ? midpoints[row] : 0.0f, sums[token]);
    }
  }
}



static __global__ void exec_joint_dot(const uint32_t*w0,const float*a0,const float*m0,float*y0,const uint32_t*w1,const float*a1,const float*m1,float*y1,const int8_t*q,const float*b,const float*s,int m,int k){
 int row=blockIdx.x*4+threadIdx.y,t=blockIdx.y,lane=threadIdx.x,acc0=0,acc1=0;
 if(row<m)for(int j=lane*4;j<k;j+=128){int x=*(const int*)(q+t*k+j);acc0=__dp4a(x,int(exec_sign4(w0[row*(k/32)+j/32]>>(j%32))),acc0);acc1=__dp4a(x,int(exec_sign4(w1[row*(k/32)+j/32]>>(j%32))),acc1);}
 for(int d=16;d;d/=2){acc0+=__shfl_down_sync(0xffffffff,acc0,d);acc1+=__shfl_down_sync(0xffffffff,acc1,d);}
 if(lane==0&&row<m){y0[t*m+row]=exec_affine(acc0,a0[row],b[t],m0?m0[row]:0,s[t]);y1[t*m+row]=exec_affine(acc1,a1[row],b[t],m1?m1[row]:0,s[t]);}
}

// Four output rows per block, one complete warp per row. Weight signs remain
// packed in global memory; sign expansion only occupies DP4A register lanes.
static __global__ void w1ax_integer_dot(
        const uint32_t * weights, const float * weight_scales,
        const int8_t * codes, const float * activation_scales,
        int64_t m, int64_t k, int64_t words, float * output, const float * midpoints, const float * sums) {
    const int64_t row = (int64_t) blockIdx.x*4 + threadIdx.y;
    const int64_t token = blockIdx.y;
    const int lane = threadIdx.x;
    int32_t sum = 0;
    if (row < m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
        if (k % 4 == 0) {
            for (int64_t i = (int64_t) lane*4; i < k; i += 128) {
                const uint32_t signs = weights[row*words + i/32] >> (i%32);
                const uint32_t spread = ((signs & 15u)*0x00204081u) & 0x01010101u;
                const uint32_t packed_signs = ((spread ^ 0x01010101u)*0xfeu) | 0x01010101u;
                const int packed_codes = *(const int *) (codes + token*k + i);
                sum = __dp4a(packed_codes, (int) packed_signs, sum);
            }
        } else
#endif
        {
            // Defensive code for lower compilation targets; backend admission
            // requires CC>=610 and a native SM120 build uses the DP4A branch.
            for (int64_t i = lane; i < k; i += 32) {
                const int sign = (weights[row*words + i/32] >> (i%32)) & 1u ? 1 : -1;
                sum += sign*(int) codes[token*k + i];
            }
        }
    }
    for (int stride = 16; stride > 0; stride /= 2) sum += __shfl_down_sync(0xffffffffu, sum, stride, 32);
    if (row < m && lane == 0) {
        const float alpha = weight_scales[row], beta = activation_scales[token];
        // Scales are finite nonnegative F32; reject negative zero as the export
        // contract does. Device traps survive Release/NDEBUG builds.
        if ((__float_as_uint(alpha) & 0x80000000u) || !isfinite(alpha) ||
                (__float_as_uint(beta) & 0x80000000u) || !isfinite(beta)) __trap();
        const float weighted = __fmul_rn((float) sum, alpha);
        const float dot = __fmul_rn(weighted, beta);
        output[token*m + row] = midpoints ? __fadd_rn(dot,__fmul_rn(midpoints[row],sums[token])) : dot;
    }
}

void ggml_cuda_w1ax_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_w1ax_is_supported(dst));
    const ggml_tensor * acts = dst->src[0];
    const int64_t k = acts->ne[0], n = acts->ne[1];
    const auto layout = ggml_w1ax_pack_layout(k, n, 8);
    int8_t * codes = (int8_t *) dst->data;
    float * scales = (float *) ((uint32_t *) dst->data + layout.scale_offset);
    if (layout.codes_words*4 != k*n) {
        CUDA_CHECK(cudaMemsetAsync(codes + k*n, 0, (size_t) (layout.codes_words*4 - k*n), ctx.stream()));
    }
    if (ggml_get_op_params_i32(dst,1)) {
        const int bits=ggml_get_op_params_i32(dst,0);const float clip=ggml_get_op_params_f32(dst,2);const float*g=dst->src[1]?(const float*)dst->src[1]->data:nullptr;
        auto & w1_st = get_pack_w1_stats();
        const int fast_n_limit = w1_st.wide_mode > 0 ? 32 : 16;
        if (k <= 4096 && n <= fast_n_limit) {
            if (w1_st.wide_mode > 0 || w1_st.trace) w1_st.pack_fast.fetch_add(1, std::memory_order_relaxed);
            exec_known_bound<256><<<(unsigned)n,256,0,ctx.stream()>>>((const float*)acts->data,k,codes,scales,scales+n,bits,clip,g);
        } else {
            if (w1_st.wide_mode > 0 || w1_st.trace) w1_st.pack_tiled.fetch_add(1, std::memory_order_relaxed);
            const int tiles=(k+255)/256;ggml_cuda_pool_alloc<int> partial(ctx.pool(),tiles*n);
            #define TILED(B) exec_tiled_codes<B><<<dim3(tiles,n),256,0,ctx.stream()>>>((const float*)acts->data,g,k,bits,clip,codes,partial.get(),tiles)
            switch(bits){case 1:TILED(1);break;case 2:TILED(2);break;case 4:TILED(4);break;case 8:TILED(8);break;default:GGML_ABORT("unsupported width");}
            #undef TILED
            exec_tiled_finish<<<n,32,0,ctx.stream()>>>(partial.get(),tiles,bits,clip,scales,scales+n);
        }
    } else w1ax_quantize<<<dim3((unsigned) n), 256, 0, ctx.stream()>>>(
        (const float *) acts->data, k, codes, scales, scales+n, ggml_get_op_params_i32(dst,0), ggml_get_op_params_i32(dst,1), ggml_get_op_params_f32(dst,2), dst->src[1] ? (const float *)dst->src[1]->data : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_w1a1_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_w1ax_is_supported(dst));
    GGML_ASSERT(ggml_cuda_info().devices[ctx.device].warp_size == 32 &&
                ggml_cuda_info().devices[ctx.device].cc >= 610);
    const int64_t k = dst->src[2]->ne[0], n = dst->src[2]->ne[1], m = dst->ne[0];
    const auto layout = ggml_w1ax_pack_layout(k, n, 8);
    const uint32_t * packed = (const uint32_t *) dst->src[3]->data;
    if (ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc) && n >= 2 && m > 0 && k > 0 && (k % 128) == 0 && ggml_cuda_is_aligned(dst->src[0], 16) && dst->src[4]) {
        auto & w1_st = get_pack_w1_stats();
        if (w1_st.wide_mode > 0 || w1_st.trace) w1_st.record_n(n);
        for (int64_t offset = 0; offset < n; ) {
            const int64_t rem = n - offset;
            if (w1_st.wide_mode >= 2 && rem > 16) {
                const int columns = rem < 32 ? (int) rem : 32;
                wide_imma_n<4,4,false><<<(unsigned)((m+15)/16),128,0,ctx.stream()>>>((const uint32_t*)dst->src[0]->data,(const float*)dst->src[1]->data,(const int8_t*)packed+offset*k,nullptr,(const float*)(packed+layout.scale_offset)+offset,m,k,k/32,(float*)dst->data+offset*m,nullptr,(const float*)dst->src[4]->data,(const float*)(packed+layout.scale_offset+n)+offset,columns);
                w1_st.down_wide32.fetch_add(1, std::memory_order_relaxed);
                offset += columns;
            } else if (w1_st.wide_mode >= 1 && rem > 8) {
                const int columns = rem < 16 ? (int) rem : 16;
                wide_imma_n<2,2,false><<<(unsigned)((m+15)/16),64,0,ctx.stream()>>>((const uint32_t*)dst->src[0]->data,(const float*)dst->src[1]->data,(const int8_t*)packed+offset*k,nullptr,(const float*)(packed+layout.scale_offset)+offset,m,k,k/32,(float*)dst->data+offset*m,nullptr,(const float*)dst->src[4]->data,(const float*)(packed+layout.scale_offset+n)+offset,columns);
                w1_st.down_wide16.fetch_add(1, std::memory_order_relaxed);
                offset += columns;
            } else {
                const int columns = rem < 8 ? (int) rem : 8;
                recovered_imma<4,false><<<(unsigned)((m+15)/16),128,0,ctx.stream()>>>((const uint32_t*)dst->src[0]->data,(const float*)dst->src[1]->data,(const int8_t*)packed+offset*k,nullptr,(const float*)(packed+layout.scale_offset)+offset,m,k,k/32,(float*)dst->data+offset*m,nullptr,(const float*)dst->src[4]->data,(const float*)(packed+layout.scale_offset+n)+offset,columns);
                if (w1_st.wide_mode > 0 || w1_st.trace) w1_st.down_narrow.fetch_add(1, std::memory_order_relaxed);
                offset += columns;
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    w1ax_integer_dot<<<dim3((unsigned) ((m+3)/4), (unsigned) n), dim3(32, 4), 0, ctx.stream()>>>(
        (const uint32_t *) dst->src[0]->data, (const float *) dst->src[1]->data,
        (const int8_t *) packed, (const float *) (packed + layout.scale_offset),
        m, k, (k+31)/32, (float *) dst->data, dst->src[4] ? (const float *)dst->src[4]->data : nullptr, (const float *)(packed+layout.scale_offset+n));
    CUDA_CHECK(cudaGetLastError());
}

#else
// This first port is deliberately a CUDA/DP4A implementation. Other backends
// do not advertise support and retain the existing ordinary model path.
void ggml_cuda_w1ax_pack(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("fixed row W1A8 CUDA packing requires NVIDIA CUDA");
}
void ggml_cuda_w1a1_mul_mat(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("fixed row W1A8 DP4A requires NVIDIA CUDA");
}
#endif

void ggml_cuda_exec_joint(ggml_backend_cuda_context&ctx,ggml_tensor*a,ggml_tensor*b){
 int k=a->src[2]->ne[0],n=a->src[2]->ne[1],m=a->ne[0];auto layout=ggml_w1ax_pack_layout(k,n,8);auto*p=(uint32_t*)a->src[3]->data;
 if (ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc) && n >= 2 && m > 0 && k > 0 && (k % 128) == 0 && ggml_cuda_is_aligned(a->src[0], 16) && ggml_cuda_is_aligned(b->src[0], 16) && a->src[4] && b->src[4]) {
  for (ggml_tensor * dst : {a,b}) {
   for (int64_t offset = 0; offset < n; offset += 8) {
    const int columns = (n - offset) < 8 ? (int) (n - offset) : 8;
    recovered_imma<4,false><<<(m+15)/16,128,0,ctx.stream()>>>((const uint32_t*)dst->src[0]->data,(const float*)dst->src[1]->data,(const int8_t*)p+offset*(int64_t)k,nullptr,(const float*)(p+layout.scale_offset)+offset,m,k,k/32,(float*)dst->data+offset*(int64_t)m,nullptr,(const float*)dst->src[4]->data,(const float*)(p+layout.scale_offset+n)+offset,columns);
   }
  }
  CUDA_CHECK(cudaGetLastError());
  return;
 }
 exec_joint_dot<<<dim3((m+3)/4,n),dim3(32,4),0,ctx.stream()>>>((const uint32_t*)a->src[0]->data,(const float*)a->src[1]->data,a->src[4]?(const float*)a->src[4]->data:nullptr,(float*)a->data,(const uint32_t*)b->src[0]->data,(const float*)b->src[1]->data,b->src[4]?(const float*)b->src[4]->data:nullptr,(float*)b->data,(const int8_t*)p,(const float*)(p+layout.scale_offset),(const float*)(p+layout.scale_offset+n),m,k);CUDA_CHECK(cudaGetLastError());
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int SPLIT>
static __global__ void __launch_bounds__(SPLIT * 32)
recovered_imma_swiglu_pack(
        const uint32_t * __restrict__ w_up,   const float * __restrict__ a_up,   const float * __restrict__ mid_up,
        const uint32_t * __restrict__ w_gate, const float * __restrict__ a_gate, const float * __restrict__ mid_gate,
        const int8_t * __restrict__ codes, const float * __restrict__ act_scales, const float * __restrict__ sums,
        int64_t m, int64_t k, int64_t words,
        const float * __restrict__ down_gain, float down_clip, int down_bits,
        int8_t * __restrict__ down_codes, int32_t * __restrict__ down_int_sums, int n) {
    __shared__ int32_t partial_up[SPLIT][4][32];
    __shared__ int32_t partial_gate[SPLIT][4][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = lane >> 2, in_group = lane & 3;
    const int64_t row0 = (int64_t) blockIdx.x * 16 + group, row1 = row0 + 8;
    int32_t acc_up[4] = {};
    int32_t acc_gate[4] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const bool token_ok = group < n;
    const int8_t * token_codes = codes + (int64_t) (token_ok ? group : 0) * k;
    for (int64_t base = (int64_t) warp * 4; base < words; base += SPLIT * 4) {
        const uint4 wu0 = row0 < m ? *(const uint4 *) (w_up + row0 * words + base) : make_uint4(0, 0, 0, 0);
        const uint4 wu1 = row1 < m ? *(const uint4 *) (w_up + row1 * words + base) : make_uint4(0, 0, 0, 0);
        const uint4 wg0 = row0 < m ? *(const uint4 *) (w_gate + row0 * words + base) : make_uint4(0, 0, 0, 0);
        const uint4 wg1 = row1 < m ? *(const uint4 *) (w_gate + row1 * words + base) : make_uint4(0, 0, 0, 0);
        const uint32_t ru0[4] = {wu0.x, wu0.y, wu0.z, wu0.w};
        const uint32_t ru1[4] = {wu1.x, wu1.y, wu1.z, wu1.w};
        const uint32_t rg0[4] = {wg0.x, wg0.y, wg0.z, wg0.w};
        const uint32_t rg1[4] = {wg1.x, wg1.y, wg1.z, wg1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t kk = (base + j) * 32;
            const int lo = in_group * 4, hi = 16 + in_group * 4;
            const uint32_t b0 = token_ok ? *(const uint32_t *) (token_codes + kk + lo) : 0u;
            const uint32_t b1 = token_ok ? *(const uint32_t *) (token_codes + kk + hi) : 0u;
            const uint32_t au0 = spread_s8(ru0[j] >> lo), au1 = spread_s8(ru1[j] >> lo);
            const uint32_t au2 = spread_s8(ru0[j] >> hi), au3 = spread_s8(ru1[j] >> hi);
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(acc_up[0]), "+r"(acc_up[1]), "+r"(acc_up[2]), "+r"(acc_up[3])
                : "r"(au0), "r"(au1), "r"(au2), "r"(au3), "r"(b0), "r"(b1));
            const uint32_t ag0 = spread_s8(rg0[j] >> lo), ag1 = spread_s8(rg1[j] >> lo);
            const uint32_t ag2 = spread_s8(rg0[j] >> hi), ag3 = spread_s8(rg1[j] >> hi);
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(acc_gate[0]), "+r"(acc_gate[1]), "+r"(acc_gate[2]), "+r"(acc_gate[3])
                : "r"(ag0), "r"(ag1), "r"(ag2), "r"(ag3), "r"(b0), "r"(b1));
        }
    }
#else
    __trap();
#endif
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        partial_up[warp][i][lane] = acc_up[i];
        partial_gate[warp][i][lane] = acc_gate[i];
    }
    __syncthreads();
    if (warp != 0) return;

    const int qm = down_bits <= 2 ? 1 : (1 << (down_bits - 1)) - 1;
    const float inv = __fdiv_rn((float) qm, down_clip);
    const bool finite_inv = isfinite(inv);
    int tok_sum[2] = {0, 0};

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t su = 0, sg = 0;
#pragma unroll
        for (int w = 0; w < SPLIT; ++w) {
            su += partial_up[w][i][lane];
            sg += partial_gate[w][i][lane];
        }
        const int64_t row = i < 2 ? row0 : row1;
        const int token = in_group * 2 + (i & 1);
        if (row < m && token < n) {
            const float up_v = exec_affine(su, a_up[row], act_scales[token], mid_up[row], sums[token]);
            const float gate_v = exec_affine(sg, a_gate[row], act_scales[token], mid_gate[row], sums[token]);
            const float silu_g = gate_v / (1.0f + expf(-gate_v));
            const float act = up_v * silu_g;
            float v = act;
            if (down_gain) {
                const float g = down_gain[row];
                if (!isfinite(g) || g <= 0.0f) __trap();
                v = __fmul_rn(act, g);
            }
            if (!isfinite(v)) __trap();
            int c;
            if (down_bits == 1) {
                c = v >= 0.0f ? 1 : -1;
            } else {
                const float z = finite_inv ? __fmul_rn(v, inv) : __double2float_rn((double) v / (double) down_clip * (double) qm);
                c = max(-qm, min(qm, __float2int_rn(fminf((float) qm, fmaxf(-(float) qm, z)))));
            }
            down_codes[(int64_t) token * m + row] = (int8_t) c;
            tok_sum[i & 1] += c;
        }
    }

    tok_sum[0] += __shfl_xor_sync(0xffffffffu, tok_sum[0], 4);
    tok_sum[0] += __shfl_xor_sync(0xffffffffu, tok_sum[0], 8);
    tok_sum[0] += __shfl_xor_sync(0xffffffffu, tok_sum[0], 16);
    tok_sum[1] += __shfl_xor_sync(0xffffffffu, tok_sum[1], 4);
    tok_sum[1] += __shfl_xor_sync(0xffffffffu, tok_sum[1], 8);
    tok_sum[1] += __shfl_xor_sync(0xffffffffu, tok_sum[1], 16);

    if (group == 0) {
        if (in_group * 2 < n)     atomicAdd(down_int_sums + in_group * 2,     tok_sum[0]);
        if (in_group * 2 + 1 < n) atomicAdd(down_int_sums + in_group * 2 + 1, tok_sum[1]);
    }
}

template <int SPLIT, int TILES>
static __global__ void __launch_bounds__(SPLIT * 32)
wide_imma_swiglu_pack_n(
        const uint32_t * __restrict__ w_up,   const float * __restrict__ a_up,   const float * __restrict__ mid_up,
        const uint32_t * __restrict__ w_gate, const float * __restrict__ a_gate, const float * __restrict__ mid_gate,
        const int8_t * __restrict__ codes, const float * __restrict__ act_scales, const float * __restrict__ sums,
        int64_t m, int64_t k, int64_t words,
        const float * __restrict__ down_gain, float down_clip, int down_bits,
        int8_t * __restrict__ down_codes, int32_t * __restrict__ down_int_sums, int n) {
    static_assert(SPLIT >= TILES, "wide_imma_swiglu_pack_n requires SPLIT >= TILES");
    __shared__ int32_t partial_up[TILES][SPLIT][4][32];
    __shared__ int32_t partial_gate[TILES][SPLIT][4][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = lane >> 2, in_group = lane & 3;
    const int64_t row0 = (int64_t) blockIdx.x * 16 + group, row1 = row0 + 8;
    int32_t acc_up[TILES][4] = {};
    int32_t acc_gate[TILES][4] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    bool tok_ok[TILES];
    const int8_t * token_codes[TILES];
#pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
        const int tok = tile * 8 + group;
        tok_ok[tile] = tok < n;
        token_codes[tile] = codes + (int64_t) (tok_ok[tile] ? tok : 0) * k;
    }
    for (int64_t base = (int64_t) warp * 4; base < words; base += SPLIT * 4) {
        const uint4 wu0 = row0 < m ? *(const uint4 *) (w_up + row0 * words + base) : make_uint4(0, 0, 0, 0);
        const uint4 wu1 = row1 < m ? *(const uint4 *) (w_up + row1 * words + base) : make_uint4(0, 0, 0, 0);
        const uint4 wg0 = row0 < m ? *(const uint4 *) (w_gate + row0 * words + base) : make_uint4(0, 0, 0, 0);
        const uint4 wg1 = row1 < m ? *(const uint4 *) (w_gate + row1 * words + base) : make_uint4(0, 0, 0, 0);
        const uint32_t ru0[4] = {wu0.x, wu0.y, wu0.z, wu0.w};
        const uint32_t ru1[4] = {wu1.x, wu1.y, wu1.z, wu1.w};
        const uint32_t rg0[4] = {wg0.x, wg0.y, wg0.z, wg0.w};
        const uint32_t rg1[4] = {wg1.x, wg1.y, wg1.z, wg1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t kk = (base + j) * 32;
            const int lo = in_group * 4, hi = 16 + in_group * 4;
            uint32_t b0[TILES], b1[TILES];
#pragma unroll
            for (int tile = 0; tile < TILES; ++tile) {
                b0[tile] = (TILES == 2 || tok_ok[tile]) ? *(const uint32_t *) (token_codes[tile] + kk + lo) : 0u;
                b1[tile] = (TILES == 2 || tok_ok[tile]) ? *(const uint32_t *) (token_codes[tile] + kk + hi) : 0u;
            }
            const uint32_t au0 = expand_signs<TILES>(ru0[j] >> lo), au1 = expand_signs<TILES>(ru1[j] >> lo);
            const uint32_t au2 = expand_signs<TILES>(ru0[j] >> hi), au3 = expand_signs<TILES>(ru1[j] >> hi);
#pragma unroll
            for (int tile = 0; tile < TILES; ++tile) {
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(acc_up[tile][0]), "+r"(acc_up[tile][1]), "+r"(acc_up[tile][2]), "+r"(acc_up[tile][3])
                    : "r"(au0), "r"(au1), "r"(au2), "r"(au3), "r"(b0[tile]), "r"(b1[tile]));
            }
            const uint32_t ag0 = expand_signs<TILES>(rg0[j] >> lo), ag1 = expand_signs<TILES>(rg1[j] >> lo);
            const uint32_t ag2 = expand_signs<TILES>(rg0[j] >> hi), ag3 = expand_signs<TILES>(rg1[j] >> hi);
#pragma unroll
            for (int tile = 0; tile < TILES; ++tile) {
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(acc_gate[tile][0]), "+r"(acc_gate[tile][1]), "+r"(acc_gate[tile][2]), "+r"(acc_gate[tile][3])
                    : "r"(ag0), "r"(ag1), "r"(ag2), "r"(ag3), "r"(b0[tile]), "r"(b1[tile]));
            }
        }
    }
#else
    __trap();
#endif
#pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            partial_up[tile][warp][i][lane] = acc_up[tile][i];
            partial_gate[tile][warp][i][lane] = acc_gate[tile][i];
        }
    }
    __syncthreads();
    if (warp >= TILES) return;

    const int qm = down_bits <= 2 ? 1 : (1 << (down_bits - 1)) - 1;
    const float inv = __fdiv_rn((float) qm, down_clip);
    const bool finite_inv = isfinite(inv);
    int tok_sum[2] = {0, 0};

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t su = 0, sg = 0;
#pragma unroll
        for (int w = 0; w < SPLIT; ++w) {
            su += partial_up[warp][w][i][lane];
            sg += partial_gate[warp][w][i][lane];
        }
        const int64_t row = i < 2 ? row0 : row1;
        const int token = warp * 8 + in_group * 2 + (i & 1);
        if (row < m && token < n) {
            const float up_v = exec_affine(su, a_up[row], act_scales[token], mid_up[row], sums[token]);
            const float gate_v = exec_affine(sg, a_gate[row], act_scales[token], mid_gate[row], sums[token]);
            const float silu_g = gate_v / (1.0f + expf(-gate_v));
            const float act = up_v * silu_g;
            float v = act;
            if (down_gain) {
                const float g = down_gain[row];
                if (!isfinite(g) || g <= 0.0f) __trap();
                v = __fmul_rn(act, g);
            }
            if (!isfinite(v)) __trap();
            int c;
            if (down_bits == 1) {
                c = v >= 0.0f ? 1 : -1;
            } else {
                const float z = finite_inv ? __fmul_rn(v, inv) : __double2float_rn((double) v / (double) down_clip * (double) qm);
                c = max(-qm, min(qm, __float2int_rn(fminf((float) qm, fmaxf(-(float) qm, z)))));
            }
            down_codes[(int64_t) token * m + row] = (int8_t) c;
            tok_sum[i & 1] += c;
        }
    }

    tok_sum[0] += __shfl_xor_sync(0xffffffffu, tok_sum[0], 4);
    tok_sum[0] += __shfl_xor_sync(0xffffffffu, tok_sum[0], 8);
    tok_sum[0] += __shfl_xor_sync(0xffffffffu, tok_sum[0], 16);
    tok_sum[1] += __shfl_xor_sync(0xffffffffu, tok_sum[1], 4);
    tok_sum[1] += __shfl_xor_sync(0xffffffffu, tok_sum[1], 8);
    tok_sum[1] += __shfl_xor_sync(0xffffffffu, tok_sum[1], 16);

    if (group == 0) {
        const int t0 = warp * 8 + in_group * 2;
        const int t1 = t0 + 1;
        if (t0 < n) atomicAdd(down_int_sums + t0, tok_sum[0]);
        if (t1 < n) atomicAdd(down_int_sums + t1, tok_sum[1]);
    }
}

static __global__ void w1ax_finish_atomic_sums(int32_t * int_sums, float * scales, float * sums, int n, int bits, float clip) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= n) return;
    const int qm = bits <= 2 ? 1 : (1 << (bits - 1)) - 1;
    const float beta = __fdiv_rn(clip, (float) qm);
    const int total = int_sums[token];
    scales[token] = beta;
    sums[token] = __fmul_rn((float) total, beta);
}

bool ggml_cuda_exec_joint_swiglu_pack(ggml_backend_cuda_context & ctx, ggml_tensor * up, ggml_tensor * gate, ggml_tensor * down_pack) {
    if (!ggml_w1ax_is_supported(up) || !ggml_w1ax_is_supported(gate) || !ggml_w1ax_is_supported(down_pack)) {
        return false;
    }
    const int64_t k = up->src[2]->ne[0], n = up->src[2]->ne[1], m = up->ne[0];
    const int down_bits = ggml_get_op_params_i32(down_pack, 0);
    const int down_mode = ggml_get_op_params_i32(down_pack, 1);
    const float down_clip = ggml_get_op_params_f32(down_pack, 2);
    if (!ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc) ||
            n < 2 || m <= 0 || k <= 0 || (k % 128) != 0 || (m % 4) != 0 ||
            down_mode == 0 || !isfinite(down_clip) || down_clip <= 0.0f ||
            !ggml_cuda_is_aligned(up->src[0], 16) || !ggml_cuda_is_aligned(gate->src[0], 16) ||
            !up->src[4] || !gate->src[4]) {
        return false;
    }
    const auto in_layout = ggml_w1ax_pack_layout(k, n, 8);
    const auto out_layout = ggml_w1ax_pack_layout(m, n, 8);
    const uint32_t * p = (const uint32_t *) up->src[3]->data;
    int8_t * down_codes = (int8_t *) down_pack->data;
    float * down_scales = (float *) ((uint32_t *) down_pack->data + out_layout.scale_offset);
    int32_t * down_int_sums = (int32_t *) (down_scales + n);
    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(cudaMemsetAsync(down_int_sums, 0, (size_t) n * sizeof(int32_t), stream));
    const float * down_gain = down_pack->src[1] ? (const float *) down_pack->src[1]->data : nullptr;
    auto & w1_st = get_pack_w1_stats();
    if (w1_st.wide_mode > 0 || w1_st.trace) w1_st.record_n(n);
    for (int64_t offset = 0; offset < n; ) {
        const int64_t rem = n - offset;
        if (w1_st.wide_mode >= 2 && rem > 16) {
            const int columns = rem < 32 ? (int) rem : 32;
            wide_imma_swiglu_pack_n<4, 4><<<(unsigned) ((m + 15) / 16), 128, 0, stream>>>(
                (const uint32_t *) up->src[0]->data, (const float *) up->src[1]->data, (const float *) up->src[4]->data,
                (const uint32_t *) gate->src[0]->data, (const float *) gate->src[1]->data, (const float *) gate->src[4]->data,
                (const int8_t *) p + offset * k,
                (const float *) (p + in_layout.scale_offset) + offset,
                (const float *) (p + in_layout.scale_offset + n) + offset,
                m, k, k / 32,
                down_gain, down_clip, down_bits,
                down_codes + offset * m, down_int_sums + offset, columns);
            w1_st.swiglu_wide32.fetch_add(1, std::memory_order_relaxed);
            offset += columns;
        } else if (w1_st.wide_mode >= 1 && rem > 8) {
            const int columns = rem < 16 ? (int) rem : 16;
            wide_imma_swiglu_pack_n<2, 2><<<(unsigned) ((m + 15) / 16), 64, 0, stream>>>(
                (const uint32_t *) up->src[0]->data, (const float *) up->src[1]->data, (const float *) up->src[4]->data,
                (const uint32_t *) gate->src[0]->data, (const float *) gate->src[1]->data, (const float *) gate->src[4]->data,
                (const int8_t *) p + offset * k,
                (const float *) (p + in_layout.scale_offset) + offset,
                (const float *) (p + in_layout.scale_offset + n) + offset,
                m, k, k / 32,
                down_gain, down_clip, down_bits,
                down_codes + offset * m, down_int_sums + offset, columns);
            w1_st.swiglu_wide16.fetch_add(1, std::memory_order_relaxed);
            offset += columns;
        } else {
            const int columns = rem < 8 ? (int) rem : 8;
            recovered_imma_swiglu_pack<4><<<(unsigned) ((m + 15) / 16), 128, 0, stream>>>(
                (const uint32_t *) up->src[0]->data, (const float *) up->src[1]->data, (const float *) up->src[4]->data,
                (const uint32_t *) gate->src[0]->data, (const float *) gate->src[1]->data, (const float *) gate->src[4]->data,
                (const int8_t *) p + offset * k,
                (const float *) (p + in_layout.scale_offset) + offset,
                (const float *) (p + in_layout.scale_offset + n) + offset,
                m, k, k / 32,
                down_gain, down_clip, down_bits,
                down_codes + offset * m, down_int_sums + offset, columns);
            if (w1_st.wide_mode > 0 || w1_st.trace) w1_st.swiglu_narrow.fetch_add(1, std::memory_order_relaxed);
            offset += columns;
        }
    }
    w1ax_finish_atomic_sums<<<(unsigned) ((n + 31) / 32), 32, 0, stream>>>(down_int_sums, down_scales, down_scales + n, (int) n, down_bits, down_clip);
    CUDA_CHECK(cudaGetLastError());
    static const bool announced = [] { fprintf(stderr, "W1_M fused gate+up+swiglu+down_pack launched\n"); return true; }();
    (void) announced;
    return true;
}
#else
bool ggml_cuda_exec_joint_swiglu_pack(ggml_backend_cuda_context &, ggml_tensor *, ggml_tensor *, ggml_tensor *) {
    return false;
}
#endif
