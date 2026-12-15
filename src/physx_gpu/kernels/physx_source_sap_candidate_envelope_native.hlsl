// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
// The complete finite roster, authored joints and implicit plane edges
// bound every subsequent numerical touch subset. Physical connectivity
// includes contacts with a zero response cap.
#ifdef __spirv__
[[vk::binding(0,0)]]
#endif
RWByteAddressBuffer currentPairs : register(u0,space0);
#ifdef __spirv__
[[vk::binding(1,0)]]
#endif
RWByteAddressBuffer nextPairs : register(u1,space0);
#ifdef __spirv__
[[vk::binding(2,0)]]
#endif
RWByteAddressBuffer volumes : register(u2,space0);
#ifdef __spirv__
[[vk::binding(3,0)]]
#endif
RWByteAddressBuffer pairHeader : register(u3,space0);
#ifdef __spirv__
[[vk::binding(4,0)]]
#endif
RWByteAddressBuffer actors : register(u4,space0);
#ifdef __spirv__
[[vk::binding(5,0)]]
#endif
RWByteAddressBuffer joints : register(u5,space0);
#ifdef __spirv__
[[vk::binding(6,0)]]
#endif
RWByteAddressBuffer work : register(u6,space0);
#ifdef __spirv__
[[vk::binding(7,0)]]
#endif
RWByteAddressBuffer envelope : register(u7,space0);

struct Parameters {
    uint phase, stride, volumeCount, actorCount;
    uint jointCount, pairCapacity, planes, topologyDirty;
    uint iterationsDirty, currentBias, nextBias, volumeBias;
    uint pairHeaderBias, actorBias, jointBias, workBias;
    uint envelopeBias, wideMin, crossGroup, reserved;
};
#ifdef __spirv__
[[vk::push_constant]] Parameters p;
#else
ConstantBuffer<Parameters> p : register(b0,space0);
#endif

static const uint invalid=0xffffffffu;
static const uint dynamicBit=1u<<16u;
static const uint responseBit=1u<<17u;
static const uint aliveBit=1u<<18u;
static const uint incident=1u;
static const uint covered=2u;
static const uint mandatory=4u;
static const uint recordBytes=40u;

uint record(uint a) { return p.workBias+a*recordBytes; }
void reject() {
    uint previous;
    envelope.InterlockedOr(p.envelopeBias+12u,1u,previous);
}
void setFlags(uint offset,uint bits) {
    uint previous;
    work.InterlockedOr(offset,bits,previous);
}
void maxExtent(uint offset,uint value) {
    uint previous;
    work.InterlockedMax(offset,value,previous);
}
uint actorWord(uint a) {
    if(a>=p.actorCount) {
        reject();
        return 0u;
    }
    const uint word=actors.Load(p.actorBias+a*4u);
    if((word&aliveBit)==0u)reject();
    return word;
}
uint root(uint a) {
    for(uint step=0u;step<p.actorCount;++step) {
        const uint parent=work.Load(record(a));
        if(parent==a)return a;
        if(parent>=a)break;
        const uint grand=work.Load(record(parent));
        if(grand>parent)break;
        if(grand!=parent) {
            uint previous;
            work.InterlockedMin(record(a),grand,previous);
        }
        a=grand;
    }
    reject();
    return invalid;
}
void connect(uint a,uint b) {
    if(a==b) {
        reject();
        return;
    }
    for(uint attempt=0u;attempt<p.actorCount;++attempt) {
        const uint x=root(a),y=root(b);
        if(x==invalid || y==invalid || x==y)return;
        const uint high=max(x,y),low=min(x,y);
        uint old;
        work.InterlockedCompareExchange(record(high),high,low,old);
        if(old==high)return;
    }
    reject();
}
void addExtent(uint offset,uint count) {
    uint old;
    work.InterlockedAdd(offset,count,old);
    if(old>invalid-count)reject();
}
void edge(uint2 bodies,bool joint,bool coverPass) {
    const uint wa=actorWord(bodies.x),wb=actorWord(bodies.y);
    const bool da=(wa&dynamicBit)!=0u,db=(wb&dynamicBit)!=0u;
    if(!da && !db)return;
    const bool response=joint || ((wa&wb&responseBit)!=0u);
    const uint a=bodies.x,b=bodies.y;
    if(coverPass) {
        if(!response || !da || !db)return;
        const uint fa=work.Load(record(a)+8u),fb=work.Load(record(b)+8u);
        if(((fa|fb)&mandatory)!=0u)return;
        // Orient each responding edge toward one endpoint. This is a
        // vertex cover regardless of execution order, and stars select
        // their hub instead of reserving a fictitious wide color.
        const uint degreeA=work.Load(record(a)+4u),degreeB=work.Load(record(b)+4u);
        const uint selected=degreeA>degreeB?a:degreeB>degreeA?b:min(a,b);
        setFlags(record(selected)+8u,covered);
        return;
    }
    if(da)setFlags(record(a)+8u,incident);
    if(db)setFlags(record(b)+8u,incident);
    if(da && db)connect(a,b);
    if(!response)return;
    if(da)addExtent(record(a)+4u,1u);
    if(db)addExtent(record(b)+4u,1u);
    const uint owner=da?a:b;
    addExtent(record(owner)+12u,1u);
    if(!da || !db)setFlags(record(owner)+8u,covered|mandatory);
}
uint2 finiteBodies(uint i,bool compact) {
    const uint2 key=compact?nextPairs.Load2(p.nextBias+i*8u):
                            currentPairs.Load2(p.currentBias+i*8u);
    if(key.x>=key.y || key.y>=p.volumeCount) {
        reject();
        return uint2(invalid,invalid);
    }
    return uint2(volumes.Load(p.volumeBias+key.x*16u+12u),
                 volumes.Load(p.volumeBias+key.y*16u+12u));
}
[numthreads(128,1,1)]
void main(uint3 thread:SV_DispatchThreadID) {
    const uint i=thread.x;
    const uint4 header=pairHeader.Load4(p.pairHeaderBias);
    const bool rebuild=p.topologyDirty!=0u || header.w!=0u;
    if(!rebuild && p.iterationsDirty==0u)return;
    if(p.phase==0u) {
        if(i==0u)envelope.Store4(p.envelopeBias,uint4(0u,0u,0u,0u));
        for(uint a=i;a<p.actorCount;a+=p.stride) {
            const uint offset=record(a);
            if(rebuild) {
                work.Store4(offset,uint4(a,0u,0u,0u));
                work.Store4(offset+16u,uint4(0u,0u,0u,0u));
            }
            work.Store2(offset+32u,uint2(0u,0u));
        }
        return;
    }
    if(p.phase==1u || p.phase==2u) {
        if(!rebuild)return;
        const bool coverPass=p.phase==2u;
        for(uint j=i;j<min(header.x,p.pairCapacity);j+=p.stride) {
            const uint2 bodies=finiteBodies(j,header.y!=0u);
            if(any(bodies==invalid)) {
                reject();
                continue;
            }
            edge(bodies,false,coverPass);
        }
        for(uint j=i;j<p.jointCount;j+=p.stride) {
            const uint2 bodies=joints.Load2(p.jointBias+j*8u);
            if(bodies.x!=invalid)edge(bodies,true,coverPass);
        }
        // Every enabled plane supplies one immovable endpoint for each
        // admitted dynamic finite shape, including aggregate members.
        if(!coverPass && p.planes!=0u)
            for(uint j=i;j<p.volumeCount;j+=p.stride) {
                const uint a=volumes.Load(p.volumeBias+j*16u+12u);
                if(a==invalid)continue;
                const uint word=actorWord(a);
                if((word&dynamicBit)==0u)continue;
                setFlags(record(a)+8u,incident);
                if((word&responseBit)==0u)continue;
                setFlags(record(a)+8u,covered|mandatory);
                addExtent(record(a)+4u,p.planes);
                addExtent(record(a)+12u,p.planes);
            }
        return;
    }
    if(p.phase==3u) {
        for(uint a=i;a<p.actorCount;a+=p.stride) {
            const uint offset=record(a);
            const uint flags=work.Load(offset+8u);
            if((flags&incident)==0u)continue;
            const uint r=root(a);
            if(r==invalid)continue;
            const uint target=record(r);
            if(rebuild) {
                addExtent(target+16u,1u);
                addExtent(target+20u,work.Load(offset+12u));
                if((flags&covered)!=0u)addExtent(target+24u,1u);
                maxExtent(target+28u,work.Load(offset+4u));
            }
            const uint word=actorWord(a);
            maxExtent(target+32u,word&255u);
            maxExtent(target+36u,(word>>8u)&255u);
        }
        return;
    }
    for(uint a=i;a<p.actorCount;a+=p.stride) {
        const uint offset=record(a);
        const uint4 extent=work.Load4(offset+16u);
        if(extent.x<p.wideMin || extent.y<p.wideMin || extent.z<p.crossGroup)continue;
        // Each greedy color is conflict-free. Wide colors and local
        // runs share the response-bounded indirect command envelope.
        const uint colorLimit=extent.w>0x80000000u?invalid:2u*extent.w-1u;
        const uint stageLimit=2u*(extent.y/p.crossGroup)+1u;
        const uint2 iterations=work.Load2(offset+32u);
        uint old;
        envelope.InterlockedAdd(p.envelopeBias,extent.x,old);
        if(old>invalid-extent.x)reject();
        envelope.InterlockedMax(p.envelopeBias+4u,min(colorLimit,stageLimit),old);
        envelope.InterlockedMax(p.envelopeBias+8u,iterations.x+max(iterations.y,1u),old);
    }
}
