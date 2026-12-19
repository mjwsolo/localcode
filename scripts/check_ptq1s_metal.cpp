// PTQ1_S (ternary experts): CPU and Metal products against a dot product of the CPU-decoded weights.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-metal.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <cstring>
static std::mt19937 gen(42);
static void blocks(std::vector<uint8_t>&q,int kind){ // random 36-byte blocks: every byte is a valid trit pack
    std::normal_distribution<float> g(0,1);
    for(size_t o=0;o<q.size();o+=36){ for(int i=0;i<36;i++) q[o+i]=gen();
        float d = kind==1 ? std::exp(3*g(gen))*0.01f : 0.02f; if(kind==2 && gen()%4==0) d=0; // peaked / masked
        ggml_fp16_t h=ggml_fp32_to_fp16(d); memcpy(&q[o+26],&h,2);} }
static void acts(std::vector<float>&b,int kind){ std::normal_distribution<float> g(0,1);
    for(auto&v:b){ v=g(gen); if(kind==1) v=(gen()%64==0)?v*50:v*0.05f; if(kind==2&&gen()%3==0) v=0; } }
static int run(ggml_backend_t be,const char*nm,bool id,int k,int m,int n,int kind,double lim,double&worst){
    const int E=id?8:1,U=id?4:1;
    auto c=ggml_init({4u<<20,nullptr,true});
    auto w=ggml_new_tensor_3d(c,GGML_TYPE_PTQ1_S,k,m,E);
    auto x=id?ggml_new_tensor_3d(c,GGML_TYPE_F32,k,1,n):ggml_new_tensor_3d(c,GGML_TYPE_F32,k,n,1);
    ggml_tensor*ids=id?ggml_new_tensor_2d(c,GGML_TYPE_I32,U,n):nullptr;
    auto y=id?ggml_mul_mat_id(c,w,x,ids):ggml_mul_mat(c,w,x);
    if(!ggml_backend_supports_op(be,y)){printf("%s: op unsupported\n",nm);return 1;}
    auto gr=ggml_new_graph(c); ggml_build_forward_expand(gr,y);
    auto buf=ggml_backend_alloc_ctx_tensors(c,be);
    std::vector<uint8_t>q(ggml_nbytes(w)); blocks(q,kind);
    std::vector<float>a((size_t)k*m*E),b((size_t)k*n),o(ggml_nelements(y)); acts(b,kind);
    ggml_get_type_traits(GGML_TYPE_PTQ1_S)->to_float(q.data(),a.data(),a.size());
    std::vector<int32_t>iv(U*n); for(int j=0;j<n;j++)for(int u=0;u<U;u++)iv[j*U+u]=(gen()%2+2*u)%E;
    ggml_backend_tensor_set(w,q.data(),0,q.size()); ggml_backend_tensor_set(x,b.data(),0,ggml_nbytes(x));
    if(id)ggml_backend_tensor_set(ids,iv.data(),0,ggml_nbytes(ids));
    if(ggml_backend_graph_compute(be,gr)!=GGML_STATUS_SUCCESS)return 1;
    ggml_backend_tensor_get(y,o.data(),0,ggml_nbytes(y));
    double err=0,ref=0;
    for(int j=0;j<n;j++)for(int u=0;u<U;u++){int e=id?iv[j*U+u]:0;for(int i=0;i<m;i++){double s=0,na=0,nb=0;const float*r=&a[((size_t)e*m+i)*k];
        for(int l=0;l<k;l++){double p=b[(size_t)j*k+l];s+=r[l]*p;na+=(double)r[l]*r[l];nb+=p*p;} double d=o[((size_t)j*U+u)*m+i]-s; err+=d*d; ref+=na*nb;}}
    double rel=ref>0?std::sqrt(err/ref):std::sqrt(err); worst=std::max(worst,rel);
    int bad=!(rel<lim); if(bad)printf("BAD %s %s K=%d M=%d N=%d kind=%d rel=%.4g\n",nm,id?"mul_mat_id":"mul_mat",k,m,n,kind,rel);
    ggml_backend_buffer_free(buf); ggml_free(c); return bad; }
int main(){ auto cpu=ggml_backend_cpu_init(),gpu=ggml_backend_metal_init(); if(!gpu)return 2; int bad=0,tot=0;
    for(int g=0;g<2;g++)for(int id=0;id<2;id++){double wv=0,wm=0;for(int k:{128,256,384,2048,3584})for(int m:{1,3,67,128})for(int n:{1,2,4,8,31,33,128})for(int kind=0;kind<3;kind++){
        bool vec = n==1 || (id&&n<32); double&W=vec?wv:wm; // CPU quantizes activations to 8 bit, so its limit is looser
        bad+=run(g?gpu:cpu,g?"metal":"cpu",id,k,m,n,kind,g?(vec?1e-6:1.5e-3):0.01,W);tot++;}
      printf("%s %s worst relative error: few rows %.3g, many rows %.3g\n",g?"metal":"cpu",id?"mul_mat_id":"mul_mat",wv,wm);}
    printf("%d of %d bad\n",bad,tot); return bad!=0; }
