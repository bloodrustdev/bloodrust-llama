#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
typedef struct {
  void *device;
  void *queue;
  void *pipeline;
  void *transform;
} Context;
void *br_metal_new(const void *bytes, size_t length) {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d)
      return NULL;
    NSError *error = nil;
    dispatch_data_t data = dispatch_data_create(
        bytes, length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> lib = [d newLibraryWithData:data error:&error];
    id<MTLFunction> f = [lib newFunctionWithName:@"gemv"];
    id<MTLComputePipelineState> p =
        f ? [d newComputePipelineStateWithFunction:f error:&error] : nil;
    id<MTLCommandQueue> q = [d newCommandQueue];
    if (!p || !q)
      return NULL;
    id<MTLFunction> tf = [lib newFunctionWithName:@"transform"];
    id<MTLComputePipelineState> tp =
        tf ? [d newComputePipelineStateWithFunction:tf error:&error] : nil;
    if (!tp)
      return NULL;
    Context *c = calloc(1, sizeof(Context));
    if (!c)
      return NULL;
    c->transform = (__bridge_retained void *)tp;
    c->device = (__bridge_retained void *)d;
    c->queue = (__bridge_retained void *)q;
    c->pipeline = (__bridge_retained void *)p;
    return c;
  }
}
void br_metal_free(Context *c) {
  if (c) {
    CFRelease(c->transform);
    CFRelease(c->device);
    CFRelease(c->queue);
    CFRelease(c->pipeline);
    free(c);
  }
}
void *br_metal_weight(Context *c, const void *data, size_t len) {
  id<MTLBuffer> b = [(__bridge id<MTLDevice>)c->device
      newBufferWithBytes:data
                  length:len
                 options:MTLResourceStorageModeShared];
  return (__bridge_retained void *)b;
}
void br_metal_release(void *b) {
  if (b)
    CFRelease(b);
}
int br_metal_mv(Context *c, void *w, const float *x, float *y, uint32_t cols,
                uint32_t rows, uint32_t ty) {
  @autoreleasepool {
    id<MTLDevice> d = (__bridge id<MTLDevice>)c->device;
    id<MTLBuffer> a = [d newBufferWithBytes:x
                                     length:(size_t)cols * 4
                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> b = [d newBufferWithLength:(size_t)rows * 4
                                     options:MTLResourceStorageModeShared];
    if (!a || !b)
      return 0;
    id<MTLCommandBuffer> cb =
        [(__bridge id<MTLCommandQueue>)c->queue commandBuffer];
    if (!cb)
      return 0;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e)
      return 0;
    [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->
                               pipeline];
    [e setBuffer:(__bridge id<MTLBuffer>)w offset:0 atIndex:0];
    [e setBuffer:a offset:0 atIndex:1];
    [e setBuffer:b offset:0 atIndex:2];
    [e setBytes:&cols length:4 atIndex:3];
    [e setBytes:&ty length:4 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
      return 0;
    memcpy(y, b.contents, (size_t)rows * 4);
    return 1;
  }
}

int br_metal_transform(Context *c, const float *a, size_t na, const float *b,
                       size_t nb, const float *v, size_t nv, float *out,
                       size_t n, const uint32_t *p, const float *f) {
  @autoreleasepool {
    id<MTLDevice> d = (__bridge id<MTLDevice>)c->device;
    id<MTLBuffer> aa = [d newBufferWithBytes:a
                                      length:na * 4
                                     options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [d newBufferWithBytes:b
                                      length:nb * 4
                                     options:MTLResourceStorageModeShared];
    id<MTLBuffer> vv = [d newBufferWithBytes:v
                                      length:nv * 4
                                     options:MTLResourceStorageModeShared];
    id<MTLBuffer> oo = [d newBufferWithLength:n * 4
                                      options:MTLResourceStorageModeShared];
    if (!aa || !bb || !vv || !oo)
      return 0;
    id<MTLCommandBuffer> cb =
        [(__bridge id<MTLCommandQueue>)c->queue commandBuffer];
    if (!cb)
      return 0;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e)
      return 0;
    [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->
                               transform];
    [e setBuffer:aa offset:0 atIndex:0];
    [e setBuffer:bb offset:0 atIndex:1];
    [e setBuffer:vv offset:0 atIndex:2];
    [e setBuffer:oo offset:0 atIndex:3];
    [e setBytes:p length:24 atIndex:4];
    [e setBytes:f length:4 atIndex:5];
    [e dispatchThreads:MTLSizeMake(n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
      return 0;
    memcpy(out, oo.contents, n * 4);
    return 1;
  }
}
size_t br_metal_allocated(Context *c) {
  return [(__bridge id<MTLDevice>)c->device currentAllocatedSize];
}
