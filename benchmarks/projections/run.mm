#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "fixture.hpp"
#include <chrono>
#include <cstring>
#include <cmath>
using namespace std;

struct Buffers {
    id<MTLBuffer> w, q, a, y, packed;
    unsigned int shape[2];
};

int main() {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device)
            return 1;
        auto queue = [device newCommandQueue];
        NSError *error = nil;
        auto src = [NSString stringWithContentsOfFile:@"projection.metal"
                                             encoding:NSUTF8StringEncoding
                                                error:&error];
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        auto lib = [device newLibraryWithSource:src options:options error:&error];
        if (!lib) {
            NSLog(@"%@", error);
            return 2;
        }
        auto w = fopen("signs.bin", "rb"), f = fopen("fixture.bin", "rb");
        if (!w || !f)
            return 3;
        vector<Fixture> matrices;
        vector<Buffers> buffers;
        auto upload = [&](const void *data, size_t bytes) {
            return [device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        };
        for (int i = 0; i < 18; i++) {
            auto &x = matrices.emplace_back(w, f, i % 3 == 2);
            vector<float> a = x.scale;
            a.insert(a.end(), x.mid.begin(), x.mid.end());
            a.push_back(x.beta);
            a.insert(a.end(), x.sums, x.sums + 8);
            buffers.push_back(
                {upload(x.bits.data(), x.bits.size()),
                 upload(x.codes.data(), x.codes.size()),
                 upload(a.data(), a.size() * 4),
                 upload(x.out.data(), x.out.size() * 4),
                 [device newBufferWithLength : x.codes.size() options : MTLResourceStorageModeShared],
                 { unsigned(x.m), unsigned(x.k) }});
        }
        auto pack = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"planes"]
                                                          error:&error];
        if (!pack || pack.threadExecutionWidth != 32)
            return 7;
        for (int n : {4, 8}) {
            auto fn = [lib newFunctionWithName:n == 4 ? @"batch4a4" : @"batch8a4"];
            auto pipe = [device newComputePipelineStateWithFunction:fn error:&error];
            auto fn8 = [lib newFunctionWithName:n == 4 ? @"batch4a8" : @"batch8a8"];
            auto pipe8 = [device newComputePipelineStateWithFunction:fn8 error:&error];
            if (!pipe8 || pipe8.threadExecutionWidth != 32)
                return 8;
            if (!pipe || pipe.threadExecutionWidth != 32) {
                NSLog(@"%@", error);
                return 4;
            }
            for (int rep = 0; rep < 33; rep++)
                @autoreleasepool {
                    for (auto &b : buffers)
                        memset(b.y.contents, 255, b.y.length);
                    auto start = chrono::steady_clock::now();
                    auto cmd = [queue commandBuffer];
                    auto enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:pack];
                    for (auto &b : buffers) {
                        [enc setBuffer:b.q offset:0 atIndex:0];
                        [enc setBuffer:b.packed offset:0 atIndex:1];
                        [enc setBytes:b.shape length:8 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(n * b.shape[1], 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    for (auto &b : buffers) {
                        [enc setComputePipelineState:b.shape[1] == 2560 ? pipe : pipe8];
                        [enc setBuffer:b.w offset:0 atIndex:0];
                        [enc setBuffer:b.packed offset:0 atIndex:1];
                        [enc setBuffer:b.a offset:0 atIndex:2];
                        [enc setBuffer:b.y offset:0 atIndex:3];
                        [enc setBytes:b.shape length:8 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(32 * b.shape[0], 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    double ms =
                        chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
                    if (cmd.status != MTLCommandBufferStatusCompleted) {
                        NSLog(@"%@", cmd.error);
                        return 5;
                    }
                    int count = 0;
                    for (int i = 0; i < 18; i++) {
                        auto &x = matrices[i];
                        if (memcmp(buffers[i].y.contents, x.expected.data(), 4 * n * x.m)) {
                            auto z = (float *)buffers[i].y.contents;
                            int diffs = 0;
                            float err = 0;
                            for (int j = 0; j < n * x.m; j++)
                                if (memcmp(z + j, x.expected.data() + j, 4)) {
                                    if (diffs++ < 3)
                                        fprintf(stderr, "%d %a %a\n", j, z[j], x.expected[j]);
                                    err = max(err, abs(z[j] - x.expected[j]));
                                }
                            fprintf(stderr, "%d max=%f\n", diffs, err);
                            fprintf(stderr, "mismatch %d %d\n", n, i);
                            return 6;
                        }
                        count += n * x.m;
                    }
                    printf("%d %d %d %.6f %.6f\n", n, rep, count, ms,
                           1000 * (cmd.GPUEndTime - cmd.GPUStartTime));
                }
        }
    }
}
