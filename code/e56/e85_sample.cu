// nvcc -arch=sm_75 -O3 --fmad=false --prec-div=true -shared -Xcompiler -fPIC e85_sample.cu -o sample.so
#include <cuda_runtime.h>
__global__ void sample(const double *coeff,const double *basis,const double *boxes,
                       int nb,int steps,double *out,int *bad) {
    const int row=blockIdx.x,j=threadIdx.x;
    double *r=out+row*6*steps;
    if(j<steps){
        for(int m=0;m<3;m++) for(int a=0;a<2;a++) {
            double v=0.;
            for(int k=0;k<6-m;k++)
                v+=basis[(m*steps+j)*6+k]*coeff[row*12+a*6+k+m];
            r[(m*steps+j)*2+a]=v;
        }
    }
    __syncthreads();
    if(j>=steps)return;
    const double *s=r+2*j;
    if(fabs(s[0])>9. || fabs(s[1])>9.) atomicExch(bad+row,1);
    if(j+1==steps)return;
    for(int i=0;i<nb;i++){
        double lo=0.,hi=1.;
        bool hit=true;
        for(int a=0;a<2;a++){
            double d=s[2+a]-s[a];
            const double *b=boxes+i*4+a*2;
            if(fabs(d)<1e-12) {
                if(s[a]<b[0] || s[a]>b[1])hit=false;
            }else{
                double x=(b[0]-s[a])/d,y=(b[1]-s[a])/d;
                lo=fmax(lo,fmin(x,y));hi=fmin(hi,fmax(x,y));
            }
        }
        if(hit && lo<=hi){atomicExch(bad+row,1);return;}
    }
}
extern "C" int run(const double *coeff,const double *basis,const double *boxes,int nb,
                   int steps,double *out,int *bad,int size,cudaStream_t stream) {
    if(steps>128)return -1;
    cudaError_t rc=cudaMemsetAsync(bad,0,sizeof(int)*size,stream);
    if(rc!=cudaSuccess)return (int)rc;
    sample<<<size,128,0,stream>>>(coeff,basis,boxes,nb,steps,out,bad);
    return (int)cudaGetLastError();
}
