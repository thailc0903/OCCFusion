// Same slab intersections and half-voxel sampling as fusion.carve.
#include <algorithm>
#include <cmath>
#include <cstdint>
#ifdef __SSE2__
#include <immintrin.h>
#endif

// Use double precision for each incoming measurement and round after each
// addition to the float grid, as in np.add.at. Keep OpenCV's box filters
// (including their border and summation order) between these two kernels.
extern "C" void health_scatter(int n, const double* points, int width, float* dst) {
    for (int i=0;i<n;i++,points+=width) {
        const double x=points[0], y=points[1], u=x*2+100, v=y*2+100;
        if (!(u>=0 && u<200 && v>=0 && v<200)) continue;
        const int cell=int(u)*200+int(v);
        if (width==4) {
            float* p=dst+2*cell;
            const double r=std::sqrt(x*x+y*y);
            p[0]+=1;
            p[1]+=(r>=2 && r<10 && points[2]>-.5);
        } else {
            float* p=dst+4*cell;
            const double vx=points[3], vy=points[4];
            p[0]+=1;
            p[1]+=vx;
            p[2]+=vy;
            p[3]+=vx*vx+vy*vy;
        }
    }
}

static inline float coherence(const float* p) {
    const float n=p[0], bias=.05f*n*n;
    return (p[1]*p[1]+p[2]*p[2]+bias)/(n*p[3]+bias+1e-5f);
}

extern "C" void health_scores(const float* __restrict laser, const float* __restrict small,
                              const float* __restrict large, float* __restrict quality,
                              float* __restrict doppler) {
    #pragma omp simd
    for (int i=0;i<40000;i++) {
        const float n=laser[2*i];
        quality[i]=(n/(n+4.f))/(1.f+laser[2*i+1]/(n+1.f));
        doppler[i]=std::clamp((coherence(small+i*4)+coherence(large+i*4))*.5f,0.f,1.f);
    }
}

// Encode one 200x200 palette map in display order. Every pair is
// (run length minus one, palette index), so even noise fits 80000 bytes.
extern "C" int pack_plane(const uint8_t* src,uint8_t* dst) {
    int used=0;
    for(int i=0;i<40000;) {
        const auto value=src[i++];
        int length=1;
        while(i<40000 && length<256 && src[i]==value) { ++i; ++length; }
        dst[used++]=uint8_t(length-1);
        dst[used++]=value;
    }
    return used;
}

// Collapse a full 16-bin column in registers. Occupied has precedence
// over free in mixed columns. Only the display projection is reduced.
extern "C" void geometry_map(const float* grid, uint8_t* out) {
    for (int xy=0;xy<40000;xy++,grid+=16) {
#ifdef __AVX2__
        auto a=_mm256_loadu_ps(grid), b=_mm256_loadu_ps(grid+8);
        auto zero=_mm256_setzero_ps();
        int pos=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(a,b),zero,_CMP_GT_OQ));
        int neg=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_min_ps(a,b),zero,_CMP_LT_OQ));
#else
        bool pos=false, neg=false;
        for (int z=0;z<16;z++) { pos|=grid[z]>0; neg|=grid[z]<0; }
#endif
        out[xy]=pos?2:(neg?1:0);
    }
}

// Collapse height and test classes 1..10 in the same read. A larger
// semantic id higher up must not hide a lower obstacle from the guard.
extern "C" void guard_map(const uint8_t* grid, uint8_t* out, uint8_t* obstacles) {
    for (int xy=0;xy<40000;xy++,grid+=16) {
#ifdef __SSE2__
        auto v=_mm_loadu_si128(reinterpret_cast<const __m128i*>(grid));
        auto codes=_mm_sub_epi8(v,_mm_set1_epi8(1));
        auto clipped=_mm_subs_epu8(codes,_mm_set1_epi8(9));
        obstacles[xy]=_mm_movemask_epi8(_mm_cmpeq_epi8(clipped,_mm_setzero_si128()))!=0;
        v=_mm_max_epu8(v,_mm_srli_si128(v,8));
        v=_mm_max_epu8(v,_mm_srli_si128(v,4));
        v=_mm_max_epu8(v,_mm_srli_si128(v,2));
        v=_mm_max_epu8(v,_mm_srli_si128(v,1));
        out[xy]=uint8_t(_mm_cvtsi128_si32(v));
#else
        out[xy]=*std::max_element(grid,grid+16);
        obstacles[xy]=std::any_of(grid,grid+16,[](uint8_t x){return x>=1 && x<=10;});
#endif
    }
}

extern "C" void label_map(const uint8_t* grid, uint8_t* out) {
    for (int xy=0;xy<40000;xy++,grid+=16) {
#ifdef __SSE2__
        auto v=_mm_loadu_si128(reinterpret_cast<const __m128i*>(grid));
        v=_mm_max_epu8(v,_mm_srli_si128(v,8));
        v=_mm_max_epu8(v,_mm_srli_si128(v,4));
        v=_mm_max_epu8(v,_mm_srli_si128(v,2));
        v=_mm_max_epu8(v,_mm_srli_si128(v,1));
        out[xy]=uint8_t(_mm_cvtsi128_si32(v));
#else
        out[xy]=*std::max_element(grid,grid+16);
#endif
    }
}

// Keep the same order of FP32 operations as the NumPy display path.
extern "C" void prior_map(const float* memory, const float* teacher, float scale, uint8_t* out) {
    for(int xy=0;xy<40000;xy++,memory+=16,teacher+=16) {
#ifdef __AVX2__
        auto apply=[&](int i){
            auto t=_mm256_mul_ps(_mm256_loadu_ps(teacher+i),_mm256_set1_ps(scale));
            return _mm256_add_ps(_mm256_loadu_ps(memory+i),_mm256_mul_ps(t,_mm256_set1_ps(.3f)));
        };
        auto a=apply(0), b=apply(8), zero=_mm256_setzero_ps();
        int pos=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(a,b),zero,_CMP_GT_OQ));
        int neg=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_min_ps(a,b),zero,_CMP_LT_OQ));
#else
        bool pos=false, neg=false;
        for(int z=0;z<16;z++){
            float v=memory[z]+.3f*(teacher[z]*scale);
            pos|=v>0;
            neg|=v<0;
        }
#endif
        out[xy]=pos?2:(neg?1:0);
    }
}

// Accumulate evidence and compute visibility in one pass over the voxel grid.
extern "C" double integrate(float* memory, const float* car, const float* air,
                            const float* health, float decay, int fresh, uint8_t* gain) {
    int hidden=0, seen=0;
    for (int xy=0;xy<40000;xy++) {
        float weight=std::clamp(health[xy],0.f,1.f);
#ifdef __AVX2__
        const auto zero=_mm256_setzero_ps(), hi=_mm256_set1_ps(6.f), lo=_mm256_set1_ps(-6.f);
        for (int i=xy*16;i<xy*16+16;i+=8) {
            auto c=_mm256_loadu_ps(car+i);
            auto p=_mm256_mul_ps(_mm256_loadu_ps(air+i),_mm256_set1_ps(weight));
            auto h=_mm256_cmp_ps(c,zero,_CMP_EQ_OQ);
            auto g=_mm256_and_ps(h,_mm256_cmp_ps(p,zero,_CMP_NEQ_OQ));
            hidden+=__builtin_popcount(_mm256_movemask_ps(h));
            seen+=__builtin_popcount(_mm256_movemask_ps(g));
            auto flags=_mm256_castps_si256(g);
            auto packed=_mm_packs_epi32(_mm256_castsi256_si128(flags),_mm256_extracti128_si256(flags,1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(gain+i),
                             _mm_and_si128(_mm_packs_epi16(packed,packed),_mm_set1_epi8(1)));
            auto obs=_mm256_min_ps(hi,_mm256_max_ps(lo,_mm256_add_ps(c,p)));
            if(!fresh) obs=_mm256_sub_ps(obs,c);
            auto old=_mm256_mul_ps(_mm256_loadu_ps(memory+i),_mm256_set1_ps(decay));
            _mm256_storeu_ps(memory+i,_mm256_min_ps(hi,_mm256_max_ps(lo,_mm256_add_ps(old,obs))));
        }
#else
        // One independent column, integer reductions preserve exact counts.
        #pragma omp simd reduction(+:hidden,seen)
        for (int z=0;z<16;z++) {
            int i=xy*16+z;
            float prior=air[i]*weight;
            hidden+=car[i]==0;
            gain[i]=(car[i]==0 && prior!=0);
            seen+=gain[i];
            float obs=std::clamp(car[i]+prior,-6.f,6.f);
            if (!fresh) obs-=car[i];
            memory[i]=std::clamp(memory[i]*decay+obs,-6.f,6.f);
        }
#endif
    }
    return 100.*seen/std::max(1,hidden);
}

static inline int voxel(float x,float y,float z) {
    if (!(x>=0 && x<200 && y>=0 && y<200 && z>=0 && z<16)) return -1;
    return (int(x)*200+int(y))*16+int(z);
}

extern "C" void rays(int count,const float* end,const float* start,float* out) {
    const float limit[3]={200,200,16};
    for (int i=0;i<count;i++) {
        const float* b=end+3*i;
        const float* a=start+3*i;
        float delta[3],lo=0,hi=1,span=1;
        for (int j=0;j<3;j++) {
            float d=delta[j]=a[j]-b[j];
            span=std::max(span,std::abs(d));
            float inv=1.f/(std::abs(d)<1e-8f?1e-8f:d);
            float t0=-b[j]*inv, t1=(limit[j]-b[j])*inv;
            lo=std::max(lo,std::min(t0,t1));
            hi=std::min(hi,std::max(t0,t1));
        }
        for (int k=0;k<402;k++) {
            float t=lo+(k+.5f)/(span*2);
            if (!(t<hi)) break;
            int v=voxel(b[0]+delta[0]*t,b[1]+delta[1]*t,b[2]+delta[2]*t);
            if (v>=0) out[v]=-.45f;
        }
    }
    for (int i=0;i<count;i++) {
        int v=voxel(end[3*i],end[3*i+1],end[3*i+2]);
        if (v>=0) out[v]=1.25f;
    }
}
