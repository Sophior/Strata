#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <vector>
#include <cmath>
#include <cstdio>
int main() { @autoreleasepool {
    auto dev=MTLCreateSystemDefaultDevice();
    if (!dev) { puts("No accessible Metal device"); return 2; }
    NSError *err=nil;
    auto src=[NSString stringWithContentsOfFile:@"engine/metal/kernels/gr.metal" encoding:NSUTF8StringEncoding error:&err];
    auto start=[src rangeOfString:@"struct CVArgs {"];
    if(!src || start.location==NSNotFound)return 1;
    auto code=[@"#include <metal_stdlib>\nusing namespace metal;\n" stringByAppendingString:[src substringFromIndex:start.location]];
    auto lib=[dev newLibraryWithSource:code options:nil error:&err];
    if(!lib){NSLog(@"%@",err);return 1;}
    auto pipeline=[&](NSString *name){
        NSError *why=nil;
        auto p=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&why];
        if(!p || p.threadExecutionWidth!=32 || p.maxTotalThreadsPerThreadgroup<256){NSLog(@"%@",why);exit(1);}
        return p;
    };
    auto write=pipeline(@"cv_write"), clear=pipeline(@"cv_clear");
    auto q=[dev newCommandQueue];
    constexpr unsigned n=2560,hc=4;
    for(unsigned m:{1u,17u}) for(int on:{0,1}) for(unsigned mode:{0u,1u}) for(float scale:{0.f,0.5f,1.f}) @autoreleasepool {
        unsigned count=m*n;
        std::vector<float> h(count*hc),d(n),bo(count),inj(m*hc);
        double norm=0;
        for(unsigned i=0;i<n;i++){d[i]=sin(i*0.01);norm+=double(d[i])*d[i];}
        for(auto &x:d)x/=sqrt(norm);
        for(unsigned i=0;i<h.size();i++)h[i]=cos(i*0.02)+20*d[i%n];
        for(unsigned i=0;i<count;i++)bo[i]=sin(i*0.03);
        for(unsigned i=0;i<inj.size();i++)inj[i]=4*sin(i*0.1);
        auto buf=[&](auto &v){return [dev newBufferWithBytes:v.data() length:v.size()*4 options:MTLResourceStorageModeShared];};
        auto a=buf(h),b=buf(bo),c=buf(inj),v=buf(d);
        auto flag=[dev newBufferWithBytes:&on length:4 options:MTLResourceStorageModeShared];
        struct {unsigned width,streams,mode;float scale;} args{n,hc,mode,scale};
        auto cb=[q commandBuffer]; auto e=[cb computeCommandEncoder];
        [e setComputePipelineState:write];
        [e setBuffer:a offset:0 atIndex:0]; [e setBuffer:b offset:0 atIndex:1];
        [e setBuffer:c offset:0 atIndex:2]; [e setBuffer:v offset:0 atIndex:3];
        [e setBuffer:flag offset:0 atIndex:4]; [e setBytes:&args length:sizeof(args) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(hc,m,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:clear]; [e setBuffer:b offset:0 atIndex:0]; [e setBytes:&count length:4 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake((count+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cb.error);return 1;}
        for(unsigned i=0;i<count;i++)if(((float*)b.contents)[i]!=0)return 1;
        for(unsigned r=0;r<m*hc;r++){
            double dot=0,g=2/(1+exp(-double(inj[r])/hc));
            for(unsigned i=0;i<n;i++){h[r*n+i]+=g*bo[(r/hc)*n+i];dot+=double(h[r*n+i])*d[i];}
            for(unsigned i=0;i<n;i++){
                double expected=h[r*n+i]+(on?(mode?1.:-scale*dot)*d[i]:0.);
                if(!(fabs(((float*)a.contents)[r*n+i]-expected)<1e-5)){printf("Mismatch row %u col %u\n",r,i);return 1;}
            }
        }
    }
    puts("24 Metal residual and control-vector tests passed"); return 0;
}}
