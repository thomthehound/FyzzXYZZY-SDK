// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

// Sc contact-manager history has one committed GPU epoch. A frame takes
// its own device journal before Gu mutates the persistent EdgeIndex cache.
// Accepted frames discard that journal; rejected frames restore it before
// the next SAP/PCM submission. No contact history crosses the CPU.
#ifdef __spirv__
[[vk::binding(0,0)]]
#endif
RWByteAddressBuffer pairInputs:register(u0,space0);
#ifdef __spirv__
[[vk::binding(1,0)]]
#endif
RWByteAddressBuffer edgeCaches:register(u1,space0);
#ifdef __spirv__
[[vk::binding(2,0)]]
#endif
RWByteAddressBuffer checkpoint:register(u2,space0);
#ifdef __spirv__
[[vk::binding(3,0)]]
#endif
RWByteAddressBuffer witnesses:register(u3,space0);
#ifdef __spirv__
[[vk::binding(4,0)]]
#endif
RWByteAddressBuffer schedule:register(u4,space0);

struct Parameters {
    uint pairBias,edgeBias,checkpointBias,phase;
    uint wordStart,wordCount,edgeCapacity,clearBegin,witnessBias,contactEpoch,scheduleBias;
};
#ifdef __spirv__
[[vk::push_constant]] Parameters p;
#else
ConstantBuffer<Parameters> p:register(b0,space0);
#endif

[numthreads(128,1,1)]
void main(uint3 dispatch:SV_DispatchThreadID) {
    const uint word=p.wordStart+dispatch.x;
    if(word>=p.wordCount)return;
    const uint epoch=p.contactEpoch<<1u;
    if(p.phase==8u) {
        const uint prior=p.edgeBias+(p.clearBegin+word)*240u+76u;
        edgeCaches.Store(prior,edgeCaches.Load(prior)&1u);
        return;
    }
    if(p.phase==6u || p.phase==7u) {
        // CPU-only Gu uses eight bytes per EdgeIndex, not a synthetic
        // PCM manifold. Journal its physical touch on the same queue
        // before accurate Sc consumes the shared device history.
        const uint source=p.pairBias+word*8u;
        const uint edge=pairInputs.Load(source);
        if(edge>=p.edgeCapacity)return;
        const uint cache=p.edgeBias+edge*240u+72u;
        const uint journal=p.checkpointBias+word*8u;
        if(p.phase==6u) {
            const uint bits=pairInputs.Load(source+4u);
            checkpoint.Store2(journal,edgeCaches.Load2(cache));
            edgeCaches.Store2(cache,uint2(bits&0x2ff01u,epoch|((bits>>1u)&1u)));
        }else edgeCaches.Store2(cache,checkpoint.Load2(journal));
        return;
    }
    if(p.phase==4u || p.phase==5u) {
        const uint record=word/23u,lane=word%23u;
        const uint source=p.pairBias+record*84u;
        const uint entry=p.checkpointBias+record*96u;
        uint edge;
        [branch] if(p.phase==4u) {
            edge=pairInputs.Load(source);
            if(lane==0u)checkpoint.Store(entry,edge);
        }else edge=checkpoint.Load(entry);
        if(edge>=p.edgeCapacity)return;
        const uint saved=entry+4u+lane*4u;
        const uint cache=p.edgeBias+edge*240u+72u;
        if(lane<2u) {
            if(p.phase==4u) {
                const uint packed=pairInputs.Load(source+4u);
                const uint transition=(packed>>13u)&3u;
                const uint emitted=(packed>>10u)&7u;
                checkpoint.Store(saved,edgeCaches.Load(cache+lane*4u));
                const uint value=lane==0u
                    ?(transition==1u || transition==2u?1u:0u)|0x10000u|(emitted<<8u)
                    :epoch|(transition==2u || transition==3u?1u:0u);
                edgeCaches.Store(cache+lane*4u,value);
            }else edgeCaches.Store(cache+lane*4u,checkpoint.Load(saved));
        }else {
            const uint dst=p.witnessBias+edge*84u+(lane-2u)*4u;
            if(p.phase==4u) {
                checkpoint.Store(saved,witnesses.Load(dst));
                witnesses.Store(dst,pairInputs.Load(source+(lane-2u)*4u));
            }else witnesses.Store(dst,checkpoint.Load(saved));
        }
        return;
    }
    if(p.phase==3u) {
        const uint edge=schedule.Load(p.scheduleBias+word*4u);
        if(edge>=p.edgeCapacity)return;
        const uint source=p.pairBias+edge*16u;
        if((pairInputs.Load(source+12u)&0x10000000u)==0u)return;
        const uint packed=witnesses.Load(p.witnessBias+edge*84u+4u);
        const uint transition=(packed>>13u)&3u;
        const uint emitted=(packed>>10u)&7u;
        edgeCaches.Store2(p.edgeBias+edge*240u+72u,uint2(
            (transition==1u || transition==2u?1u:0u)|0x10000u|(emitted<<8u),
            epoch|(transition==2u || transition==3u?1u:0u)));
        return;
    }
    const uint record=word/81u,lane=word%81u;
    if(p.phase==0u) {
        const uint edge=p.clearBegin+record;
        if(edge>=p.edgeCapacity)return;
        if(lane<60u)edgeCaches.Store(p.edgeBias+edge*240u+lane*4u,0u);
        else witnesses.Store(p.witnessBias+edge*84u+(lane-60u)*4u,
            lane==60u?0xffffffffu:0u);
        return;
    }
    const uint entry=p.checkpointBias+record*332u;
    const bool snapshot=p.phase==1u;
    uint edge;
    [branch] if(snapshot) {
        edge=schedule.Load(p.scheduleBias+record*4u);
        if(lane==0u)checkpoint.Store(entry,edge);
    }else edge=checkpoint.Load(entry);
    if(edge>=p.edgeCapacity)return;
    const uint saved=entry+8u+lane*4u;
    if(lane<60u) {
        // Journal the producer ownership alongside identity; rollback does
        // not borrow the refresh worklist or its mutable route records.
        uint host;
        [branch] if(snapshot) {
            host=pairInputs.Load(p.pairBias+edge*16u+12u)&0x10000000u;
            if(lane==0u)checkpoint.Store(entry+4u,host);
        }else host=checkpoint.Load(entry+4u);
        // Host Gu owns world witnesses and touch, not local PCM geometry.
        if(host!=0u && lane!=18u && lane!=19u)return;
        const uint cache=p.edgeBias+edge*240u+lane*4u;
        if(p.phase==1u)checkpoint.Store(saved,edgeCaches.Load(cache));
        else edgeCaches.Store(cache,checkpoint.Load(saved));
    }else {
        const uint dst=p.witnessBias+edge*84u+(lane-60u)*4u;
        if(p.phase==1u)checkpoint.Store(saved,witnesses.Load(dst));
        else witnesses.Store(dst,checkpoint.Load(saved));
    }
}
