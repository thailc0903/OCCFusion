// CPU equivalent of stream_flow.rollout(last_only=True) with all v12 guards.
#include <cmath>
#include <cstdint>
#include <algorithm>

// Same operation order as relative_velocity with -ffp-contract=off.
extern "C" int apply_relative(const float* speed,const float* correction,float gain,float* output) {
    for (int i=0;i<80000;i+=2) {
        const float x=speed[i], y=speed[i+1], a=correction[i], b=correction[i+1];
        if (!std::isfinite(a) || !std::isfinite(b)) return 0;
        output[i] = x + gain*(.1f*x*a - .05f*y*b);
        output[i+1] = y + gain*(.1f*y*a + .05f*x*b);
    }
    return 1;
}

// Pointwise part of robust weighted radar consensus. Box and Gaussian
// filtering stay in OpenCV to retain identical borders and rounding.
extern "C" void radar_consensus(const float* sums,const float* wide,const float* near,
                                float* velocity) {
    for(int i=0;i<40000;i++,sums+=4,wide+=4,near+=4,velocity+=2) {
        float n=sums[0], w=std::max(wide[0],1.f);
        if (n==0 && w<2) {
            velocity[0]=velocity[1]=0;
            continue;
        }
        float mx=20.f*wide[1]/w,my=20.f*wide[2]/w;
        bool coherent=mx*mx+my*my>=.8f*std::max(400.f*wide[3]/w,1.e-4f);
        for(int j=0;j<2;j++) {
            float value=20.f*sums[1+j]/std::max(1.f,n);
            if(n<1 && w>=2 && coherent) value=j?my:mx;
            if(n==1 && !coherent) value=static_cast<float>(.6*value);
            if(n>=2) {
                float est=20.f*near[1+j]/std::max(near[0],1.e-7f);
                value=.75f*est+.25f*value;
            }
            velocity[j]=value;
        }
        if((n==1 && near[0]<.012f && w<2) ||
           velocity[0]*velocity[0]+velocity[1]*velocity[1]<.64f)
            velocity[0]=velocity[1]=0;
    }
}

template<int H>
static void project(const uint8_t* labels, const float* hit, const float* speed,
                    const uint8_t* dynamic, uint8_t* out, int* counts, int* indices, float* vectors) {
    constexpr int N=200, Z=16;
    constexpr int dx[]={-1,1,0,0,-1,-1,1,1,-2,2,0,0};
    constexpr int dy[]={0,0,-1,1,-1,1,-1,1,0,0,-2,2};
    constexpr int volume=N*N*Z;
    for(int i=0;i<volume;i++)
        for(int h=0;h<H;h++) out[h*volume+i]=dynamic[labels[i]] ? 0 : labels[i];
    // Source order is important when multiple dynamic voxels collide.
    for(int i=0;i<N*N*Z;i++) {
        const uint8_t id=labels[i];
        if(!dynamic[id]) continue;
        const int cell=i/Z, x=cell/N, y=cell%N;
        float vx=speed[2*cell], vy=speed[2*cell+1];
        if(vx==0 && vy==0 && hit[cell]==0) {
            float tx=0,ty=0,energy=0;
            int n=0;
            for(int j=0;j<12;j++) {
                if(j==8 && n>=2) break;
                int a=x+dx[j], b=y+dy[j];
                if(a<0 || a>=N || b<0 || b>=N) continue;
                int delta=dx[j]*N+dy[j];
                if(labels[i+delta*Z]!=id) continue;
                if(j>=8 && labels[i+(delta/2)*Z]!=id) continue;
                int s=2*(cell+delta);
                float u=speed[s],v=speed[s+1],power=u*u+v*v;
                if(power<2.25f) continue;
                tx+=u; ty+=v; energy+=power; n++;
            }
            if(n>=2 && tx*tx+ty*ty>=.95*n*energy) {
                vx=tx/n; vy=ty/n;
            }
        }
        if(std::fabs(vx)>N || std::fabs(vy)>N) continue;
        for(int h=0;h<H;h++) {
            const float step=h+4-H;
            int a=x+int(std::nearbyint(step*vx)), b=y+int(std::nearbyint(step*vy));
            if(a<0 || a>=N || b<0 || b>=N) continue;
            int dest=(a*N+b)*Z+i%Z;
            if(labels[dest] && !dynamic[labels[dest]]) continue;
            out[h*volume+dest]=id;
            if (H==3) {
                int k=h*volume+counts[h]++;
                indices[k]=dest;
                vectors[2*k]=vx;
                vectors[2*k+1]=vy;
            }
        }
    }
}

extern "C" void forecast(const uint8_t* labels,const float* hit,const float* speed,
                         const uint8_t* dynamic,uint8_t* out) {
    project<1>(labels,hit,speed,dynamic,out,nullptr,nullptr,nullptr);
}

extern "C" void forecast_all(const uint8_t* labels,const float* hit,const float* speed,
                             const uint8_t* dynamic,uint8_t* out,int* counts,int* indices,float* vectors) {
    project<3>(labels,hit,speed,dynamic,out,counts,indices,vectors);
}
