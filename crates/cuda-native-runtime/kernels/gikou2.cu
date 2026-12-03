#include <cuda_runtime.h>

// Signed pack IDs use 1-based numbering. The CPU provides Gikou's fixed
// phase and the original template's integer score from the side to move.
__device__ float4 gikou_coeff(int term, float phase, float stm, int pp, int tempo) {
    const int id = abs(term) - 1;
    const float sign = term < 0 ? -1.f : 1.f;
    if (id < pp || id == tempo) {
        float k = id == tempo ? .5f : sign * stm;
        float opening = fmaxf(0.f, 1.f - 2.f * phase);
        float ending = fmaxf(0.f, 2.f * phase - 1.f);
        return make_float4(k*opening, k*(1.f-opening-ending), k*ending, 0.f);
    }
    return make_float4((1.f-phase)*stm*sign, (1.f-phase)*.1f, phase*stm*sign, phase*.1f);
}

extern "C" __global__ void gikou_forward(const int* ids, const int* offsets, const float4* metadata,
                                        const float4* weights, float* grad, float* loss, int pp, int tempo) {
    const int row=blockIdx.x, lane=threadIdx.x;
    const float4 m=metadata[row];
    float sum=0.f;
    for(int i=offsets[row]+lane;i<offsets[row+1];i+=blockDim.x) {
        int t=ids[i];
        float4 c=gikou_coeff(t,m.y,m.z,pp,tempo), w=weights[abs(t)-1];
        sum += c.x*w.x+c.y*w.y+c.z*w.z+c.w*w.w;
    }
    __shared__ float partial[64];
    partial[lane]=sum;
    __syncthreads();
    for(int stride=32;stride;stride/=2) {
        if(lane<stride) partial[lane]+=partial[lane+stride];
        __syncthreads();
    }
    if(lane==0) {
        float p=1.f/(1.f+expf(-(m.x/600.f+partial[0])));
        float e=p-m.w;
        grad[row]=2.f*e*p*(1.f-p)/gridDim.x;
        loss[row]=e*e;
    }
}

extern "C" __global__ void gikou_update(const int* ids, const int* offsets, const float4* metadata,
                                       float4* weights, const float* grad,float lr,int pp,int tempo) {
    const int row=blockIdx.x;
    const float step=-lr*grad[row];
    float4 m=metadata[row];
    for(int i=offsets[row]+threadIdx.x;i<offsets[row+1];i+=blockDim.x) {
        int t=ids[i];
        float4 c=gikou_coeff(t,m.y,m.z,pp,tempo);
        float* w=reinterpret_cast<float*>(weights+abs(t)-1);
        if(c.x) atomicAdd(w,step*c.x);
        if(c.y) atomicAdd(w+1,step*c.y);
        if(c.z) atomicAdd(w+2,step*c.z);
        if(c.w) atomicAdd(w+3,step*c.w);
    }
}
