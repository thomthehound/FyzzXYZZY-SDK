// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#ifdef __spirv__
[[vk::binding(0,0)]]
#endif
RWByteAddressBuffer order : register(u0,space0);
#ifdef __spirv__
[[vk::binding(1,0)]]
#endif
RWByteAddressBuffer contacts : register(u1,space0);
#ifdef __spirv__
[[vk::binding(2,0)]]
#endif
RWByteAddressBuffer actors : register(u2,space0);
#ifdef __spirv__
[[vk::binding(3,0)]]
#endif
RWByteAddressBuffer routes : register(u3,space0);
#ifdef __spirv__
[[vk::binding(4,0)]]
#endif
RWByteAddressBuffer prefix : register(u4,space0);
#ifdef __spirv__
[[vk::binding(5,0)]]
#endif
RWByteAddressBuffer schedule : register(u5,space0);
#ifdef __spirv__
[[vk::binding(6,0)]]
#endif
RWByteAddressBuffer dispatchArgs : register(u6,space0);

struct Parameters {
    uint count,blocks,phase;
    uint orderBias,contactBias,actorBias,routeBias,prefixBias,scheduleBias,argsBias;
    uint journalGroupsX;
};
#ifdef __spirv__
[[vk::push_constant]] Parameters p;
#else
ConstantBuffer<Parameters> p : register(b0,space0);
#endif

groupshared uint scan[128];

// The count pass needs only the up-sweep. Prefix and scatter complete
// the exclusive scan, retaining source order independent of wave width.
void accumulate(uint lane,uint value) {
    scan[lane]=value;
    GroupMemoryBarrierWithGroupSync();
    for(uint stride=1u;stride<128u;stride<<=1u) {
        const uint index=(lane+1u)*stride*2u-1u;
        if(index<128u)scan[index]+=scan[index-stride];
        GroupMemoryBarrierWithGroupSync();
    }
}

uint exclusiveRank(uint lane) {
    if(lane==0u)scan[127]=0u;
    GroupMemoryBarrierWithGroupSync();
    for(uint stride=64u;stride!=0u;stride>>=1u) {
        const uint index=(lane+1u)*stride*2u-1u;
        if(index<128u) {
            const uint left=scan[index-stride];
            scan[index-stride]=scan[index];
            scan[index]+=left;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    return scan[lane];
}

// A cache reset requires geometry even for dormant endpoints. Kinematics
// refresh unconditionally; ready-for-sleep dynamics are not yet sleeping.
bool needsRefresh(uint edge) {
    // CPU Gu managers may have no resident PCM route at this EdgeIndex.
    if((contacts.Load(p.contactBias+edge*12u+8u)&0x80000000u)==0u)return false;
    if((routes.Load(p.routeBias+edge*16u+12u)&0x80000000u)!=0u)return true;
    const uint2 endpoints=contacts.Load2(p.contactBias+edge*12u);
    const uint a=actors.Load(p.actorBias+endpoints.x*4u);
    const uint b=actors.Load(p.actorBias+endpoints.y*4u);
    if(((a|b)&(1u<<22u))!=0u)return true;
    const uint dynamicBit=1u<<16u,sleepingBit=1u<<21u;
    return ((a|b)&dynamicBit)==0u ||
        (a&(dynamicBit|sleepingBit))==dynamicBit ||
        (b&(dynamicBit|sleepingBit))==dynamicBit;
}

[numthreads(128,1,1)]
void main(uint3 thread:SV_DispatchThreadID,uint3 group:SV_GroupID,
          uint3 local:SV_GroupThreadID) {
    const uint lane=local.x;
    if(p.phase==1u) {
        // One group scans contiguous chunks of block counts. The work is
        // linear in the number of 128-manager blocks, with no global spin.
        const uint chunk=(p.blocks+127u)/128u;
        const uint first=min(lane*chunk,p.blocks);
        const uint end=min(first+chunk,p.blocks);
        uint total=0u;
        for(uint i=first;i<end;++i)total+=prefix.Load(p.prefixBias+i*4u);
        accumulate(lane,total);
        uint rank=exclusiveRank(lane);
        if(lane==127u) {
            const uint selected=rank+total;
            schedule.Store(p.scheduleBias,selected);
            dispatchArgs.Store3(p.argsBias,uint3((selected+63u)/64u,1u,1u));
            dispatchArgs.Store3(p.argsBias+24u,uint3((selected+31u)/32u,1u,1u));
            dispatchArgs.Store3(p.argsBias+36u,uint3((selected+127u)/128u,1u,1u));
            const uint words=selected*81u;
            const uint groups=words/128u+uint(words%128u!=0u);
            const uint rows=groups/p.journalGroupsX+uint(groups%p.journalGroupsX!=0u);
            dispatchArgs.Store3(p.argsBias+12u,uint3(min(groups,p.journalGroupsX),
                max(rows,1u),1u));
        }
        for(uint i=first;i<end;++i) {
            const uint address=p.prefixBias+i*4u;
            const uint n=prefix.Load(address);
            prefix.Store(address,rank);
            rank+=n;
        }
        return;
    }
    uint edge=0u,selected=0u;
    if(thread.x<p.count) {
        edge=order.Load(p.orderBias+thread.x*4u);
        selected=needsRefresh(edge)?1u:0u;
    }
    accumulate(lane,selected);
    if(p.phase==0u) {
        if(lane==127u)prefix.Store(p.prefixBias+group.x*4u,scan[127]);
        return;
    }
    const uint rank=exclusiveRank(lane);
    if(selected) {
        const uint base=prefix.Load(p.prefixBias+group.x*4u);
        schedule.Store(p.scheduleBias+(base+rank+1u)*4u,edge);
    }
}
