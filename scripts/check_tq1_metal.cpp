// Compare every Metal output to a dot product of the CPU-decoded GGUF weights.
#include "ggml-metal.h"
#include "ggml-alloc.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <chrono>

int main() {
    auto gpu = ggml_backend_metal_init();
    if (!gpu) return 2;
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> sample(-1, 1);
    int checks = 0;
    for (int k : {256, 768, 5120, 6144, 17408}) {
        for (int n : {1, 2, 4, 5, 8, 16, 33, 128}) {
            const int m = k < 1024 ? 67 : 128;
            auto ctx = ggml_init({4u<<20, nullptr, true});
            auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, k, m);
            auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            auto y = ggml_mul_mat(ctx, w, x);
            if (!ggml_backend_supports_op(gpu, y)) return 3;
            auto graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            std::vector<float> a(k*m), b(k*n), out(m*n);
            for (auto &v : a) v = sample(gen);
            for (auto &v : b) v = sample(gen);
            std::vector<unsigned char> q(ggml_nbytes(w));
            ggml_quantize_chunk(w->type, a.data(), q.data(), 0, m, k, nullptr);
            ggml_get_type_traits(w->type)->to_float(q.data(), a.data(), k*m);
            ggml_backend_tensor_set(w,q.data(),0,q.size());
            ggml_backend_tensor_set(x,b.data(),0,ggml_nbytes(x));
            if (ggml_backend_graph_compute(gpu,graph) != GGML_STATUS_SUCCESS) return 4;
            ggml_backend_tensor_get(y,out.data(),0,ggml_nbytes(y));
            double err=0, ref=0;
            for (int j=0; j<n; ++j) for (int i=0; i<m; ++i) {
                float sum = 0;
                for (int l=0; l<k; ++l) sum += a[k*i+l]*b[k*j+l];
                double delta = out[m*j+i]-sum;
                err += delta*delta;
                ref += sum*sum;
            }
            double relative = std::sqrt(err/ref);
            printf("K=%d M=%d N=%d relative RMS %.6g\n",k,m,n,relative);
            if (!(relative < (n == 1 ? 0.0001 : 0.005))) return 5;
            ++checks;
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(gpu);
    printf("%d checks passed\n", checks);
}
