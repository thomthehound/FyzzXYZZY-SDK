// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
// SAP and aggregate deltas update one resident finite shape-pair roster.
// A loss or explicit retirement compacts into the alternate buffer;
// found-only frames append to the current buffer without visiting old pairs.
#ifdef __spirv__
[[vk::binding(0,0)]]
#endif
RWByteAddressBuffer descriptor : register(u0,space0);
#ifdef __spirv__
[[vk::binding(1,0)]]
#endif
RWByteAddressBuffer actorFound : register(u1,space0);
#ifdef __spirv__
[[vk::binding(2,0)]]
#endif
RWByteAddressBuffer actorLost : register(u2,space0);
#ifdef __spirv__
[[vk::binding(3,0)]]
#endif
RWByteAddressBuffer aggregateCounts : register(u3,space0);
#ifdef __spirv__
[[vk::binding(4,0)]]
#endif
RWByteAddressBuffer aggregateFound : register(u4,space0);
#ifdef __spirv__
[[vk::binding(5,0)]]
#endif
RWByteAddressBuffer aggregateLost : register(u5,space0);
#ifdef __spirv__
[[vk::binding(6,0)]]
#endif
RWByteAddressBuffer volumes : register(u6,space0);
#ifdef __spirv__
[[vk::binding(7,0)]]
#endif
RWByteAddressBuffer currentPairs : register(u7,space0);
#ifdef __spirv__
[[vk::binding(8,0)]]
#endif
RWByteAddressBuffer nextPairs : register(u8,space0);
#ifdef __spirv__
[[vk::binding(9,0)]]
#endif
RWByteAddressBuffer deltaIndex : register(u9,space0);
#ifdef __spirv__
[[vk::binding(10,0)]]
#endif
RWByteAddressBuffer result : register(u10,space0);

struct Parameters {
    uint phase, gridStride, actorCapacity, aggregateCapacity;
    uint volumeCapacity, priorCount, pairCapacity, hashCapacity;
    uint forceCompact, actorReports, rawCountOffset, aggCountOffset;
    uint descriptorBias, actorFoundBias, actorLostBias, aggregateCountBias;
    uint aggregateFoundBias, aggregateLostBias, volumeBias, currentBias;
    uint nextBias, hashBias, resultBias, reserved;
};
#ifdef __spirv__
[[vk::push_constant]] Parameters p;
#else
ConstantBuffer<Parameters> p : register(b0,space0);
#endif

uint actorCount(bool lost) {
    if(p.actorReports==0u)return 0u;
    const uint offset=lost?4u:0u;
    const uint raw=min(descriptor.Load(p.descriptorBias+p.rawCountOffset+offset),
                       p.actorCapacity);
    const uint aggregate=descriptor.Load(p.descriptorBias+p.aggCountOffset+offset);
    return raw>=aggregate?raw-aggregate:0u;
}
uint aggregateCount(bool lost) {
    return p.aggregateCapacity==0u?0u:min(p.aggregateCapacity,
        aggregateCounts.Load(p.aggregateCountBias+(lost?4u:0u)));
}
uint2 reportPair(bool lost,uint index,uint actors) {
    if(index<actors)
        return lost?actorLost.Load2(p.actorLostBias+index*8u):
                    actorFound.Load2(p.actorFoundBias+index*8u);
    index-=actors;
    return lost?aggregateLost.Load2(p.aggregateLostBias+index*8u):
                aggregateFound.Load2(p.aggregateFoundBias+index*8u);
}
uint hashSize(uint count) {
    if(count<=1u)return count*2u;
    return 1u<<uint(firstbithigh(count-1u)+2);
}
uint hashPair(uint2 key) {
    uint h=key.x*0x9e3779b9u+key.y*0x85ebca6bu;
    h^=h>>16u;
    h*=0x7feb352du;
    return h^(h>>15u);
}
uint hashAddress(bool lost,uint slot) {
    return p.hashBias+((lost?p.hashCapacity:0u)+slot)*4u;
}
// The index stores immutable report ordinals, not partially published
// two-word keys. Concurrent insertion and duplicate elimination need
// only a 32-bit atomic; no per-bucket lock or 64-bit atomic requirement.
void indexReport(bool lost,uint index,uint actors,uint size) {
    const uint2 key=reportPair(lost,index,actors);
    uint slot=hashPair(key)&(size-1u);
    for(uint probe=0u;probe<size;++probe) {
        uint previous;
        deltaIndex.InterlockedCompareExchange(hashAddress(lost,slot),0u,index+1u,previous);
        if(previous==0u)return;
        if(all(reportPair(lost,previous-1u,actors)==key))return;
        slot=(slot+1u)&(size-1u);
    }
    result.InterlockedOr(p.resultBias+8u,1u);
}
uint lookup(bool lost,uint2 key,uint actors,uint size) {
    if(size==0u)return 0u;
    uint slot=hashPair(key)&(size-1u);
    for(uint probe=0u;probe<size;++probe) {
        const uint value=deltaIndex.Load(hashAddress(lost,slot));
        if(value==0u)return 0u;
        if(all(reportPair(lost,value-1u,actors)==key))return value;
        slot=(slot+1u)&(size-1u);
    }
    return 0u;
}
bool livePair(uint2 key) {
    if(key.x>=key.y || key.y>=p.volumeCapacity)return false;
    return volumes.Load(p.volumeBias+key.x*16u+12u)!=0xffffffffu &&
           volumes.Load(p.volumeBias+key.y*16u+12u)!=0xffffffffu;
}
void appendPair(uint2 key,bool compact) {
    uint index;
    result.InterlockedAdd(p.resultBias,1u,index);
    if(index>=p.pairCapacity) {
        result.InterlockedOr(p.resultBias+8u,1u);
        return;
    }
    if(compact)nextPairs.Store2(p.nextBias+index*8u,key);
    else currentPairs.Store2(p.currentBias+index*8u,key);
}

[numthreads(128,1,1)]
void main(uint3 thread:SV_DispatchThreadID) {
    const uint i=thread.x;
    const uint actorNew=actorCount(false),actorOld=actorCount(true);
    const uint found=actorNew+aggregateCount(false);
    const uint lost=actorOld+aggregateCount(true);
    const uint foundSize=hashSize(found),lostSize=hashSize(lost);
    const bool compact=p.forceCompact!=0u || lost!=0u;
    if(p.phase==0u) {
        if(i==0u)result.Store4(p.resultBias,uint4(
            compact?0u:p.priorCount,compact?1u:0u,0u,
            (found!=0u || lost!=0u || p.forceCompact!=0u)?1u:0u));
        for(uint j=i;j<foundSize;j+=p.gridStride)
            deltaIndex.Store(hashAddress(false,j),0u);
        for(uint j=i;j<lostSize;j+=p.gridStride)
            deltaIndex.Store(hashAddress(true,j),0u);
    } else if(p.phase==1u) {
        for(uint j=i;j<found;j+=p.gridStride)indexReport(false,j,actorNew,foundSize);
        for(uint j=i;j<lost;j+=p.gridStride)indexReport(true,j,actorOld,lostSize);
    } else {
        if(compact)for(uint j=i;j<p.priorCount;j+=p.gridStride) {
            const uint2 key=currentPairs.Load2(p.currentBias+j*8u);
            if(livePair(key) && lookup(true,key,actorOld,lostSize)==0u &&
               lookup(false,key,actorNew,foundSize)==0u)
                appendPair(key,true);
        }
        for(uint j=i;j<found;j+=p.gridStride) {
            const uint2 key=reportPair(false,j,actorNew);
            if(lookup(false,key,actorNew,foundSize)!=j+1u)continue;
            if(!livePair(key)) {
                result.InterlockedOr(p.resultBias+8u,1u);
                continue;
            }
            appendPair(key,compact);
        }
    }
}
