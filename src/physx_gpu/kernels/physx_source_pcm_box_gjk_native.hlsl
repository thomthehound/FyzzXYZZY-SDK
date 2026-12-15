// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

// Sparse GuGJK continuation across independent Sc pair lanes.
#ifdef __spirv__
[[vk::binding(0,0)]]
#endif
RWByteAddressBuffer transforms : register(u0,space0);
#ifdef __spirv__
[[vk::binding(1,0)]]
#endif
RWByteAddressBuffer geometry : register(u1,space0);
#ifdef __spirv__
[[vk::binding(2,0)]]
#endif
RWByteAddressBuffer pairs : register(u2,space0);
#ifdef __spirv__
[[vk::binding(3,0)]]
#endif
RWByteAddressBuffer results : register(u3,space0);
#ifdef __spirv__
[[vk::binding(4,0)]]
#endif
RWByteAddressBuffer edgeCaches : register(u4,space0);
#ifdef __spirv__
[[vk::binding(5,0)]]
#endif
RWByteAddressBuffer work : register(u5,space0);
#ifdef __spirv__
[[vk::binding(6,0)]]
#endif
RWByteAddressBuffer streamContacts : register(u6,space0);
#ifdef __spirv__
[[vk::binding(7,0)]]
#endif
RWByteAddressBuffer hullVertices : register(u7,space0);
#ifndef FYZZXYZZY_GJK_STAGED_ADVANCE
#ifdef __spirv__
[[vk::binding(8,0)]]
#endif
RWByteAddressBuffer dispatchArgs : register(u8,space0);
#ifdef __spirv__
[[vk::binding(9,0)]]
#endif
RWByteAddressBuffer selectedSchedule : register(u9,space0);
#endif
struct Parameters {
    uint pairCount;
    uint transformBias;
    uint geometryBias;
    uint pairBias;
    uint resultBias;
    uint edgeCacheBias;
    uint workBias;
    uint shapeCapacity;
    uint edgeCapacity;
    uint outputBias;
    uint hullBias;
    uint hullCount;
#ifdef FYZZXYZZY_GJK_STAGED_ADVANCE
    uint gjkPass;
#endif
    uint headerBias;
#ifndef FYZZXYZZY_GJK_STAGED_ADVANCE
    uint argsBias;
    uint selectedBias;
#endif
};
#ifdef __spirv__
[[vk::push_constant]] Parameters p;
#else
ConstantBuffer<Parameters> p : register(b0,space0);
#endif

#include "physx_source_pcm_box_math_native.hlsli"
#include "physx_source_pcm_box_gjk_native.hlsli"
#ifdef FYZZXYZZY_GJK_STAGED_ADVANCE
#include "physx_source_pcm_gjk_state_native.hlsli"
#endif
#include "physx_source_pcm_sc_contact_publish_native.hlsli"

// Sparse admission is recorded in the dense Sc pair result buffer.
// One lane owns each pending pair. No simplex data is shared between lanes,
// and GJK requires no workgroup barriers or private global scratch.
[numthreads(32,1,1)]
void main(uint3 thread : SV_DispatchThreadID) {
#ifdef FYZZXYZZY_GJK_STAGED_ADVANCE
    if(thread.x>=work.Load(p.workBias))return;
    const uint i=work.Load(p.workBias+(thread.x+1u)*4u);
#else
    const uint i=thread.x;
    if(p.selectedBias!=0xffffffffu && i>=selectedSchedule.Load(p.selectedBias))return;
#endif
    if(i>=p.pairCount)return;
    uint result=p.resultBias+i*32u;
    const uint2 admission=results.Load2(result+8u);
    if(admission.x!=3u)return;
    const uint edge=admission.y;
    if(edge>=p.edgeCapacity)return;
    const uint source=p.pairBias+edge*16u;
    uint a=pairs.Load(source),b=pairs.Load(source+4u);
    const uint geometryPolicy=pairs.Load(source+8u);
    uint limit=pairs.Load(source+12u)&0x0fffffffu;
    if(a>=p.shapeCapacity || b>=p.shapeCapacity ||
       limit>16u || geometryPolicy>1u)return;
    uint ta=p.transformBias+a*32u,tb=p.transformBias+b*32u;
    float3 pa=asfloat(transforms.Load3(ta+16u));
    float3 pb=asfloat(transforms.Load3(tb+16u));
    float4 qa=asfloat(transforms.Load4(ta));
    float4 qb=asfloat(transforms.Load4(tb));
    uint ga=p.geometryBias+a*64u,gb=p.geometryBias+b*64u;
    GjkBoxPair boxPair=(GjkBoxPair)0;
    boxPair.halfA=asfloat(geometry.Load3(ga));
    boxPair.halfB=asfloat(geometry.Load3(gb));
    boxPair.aInB=rotateSource(conjugate(qb),pa-pb);
    boxPair.relative=quatProduct(conjugate(qb),qa);
    boxPair.kindA=geometry.Load(ga+28u);
    boxPair.kindB=geometry.Load(gb+28u);
    if(boxPair.kindA>3u || boxPair.kindB>3u)return;
    boxPair.radiusA=boxPair.kindA==1u?boxPair.halfA.x:boxPair.kindA==3u?boxPair.halfA.y:0.f;
    boxPair.radiusB=boxPair.kindB==1u?boxPair.halfB.x:boxPair.kindB==3u?boxPair.halfB.y:0.f;
    if(boxPair.kindA==3u)boxPair.halfA.x=asfloat(geometry.Load(ga+60u));
    if(boxPair.kindB==3u)boxPair.halfB.x=asfloat(geometry.Load(gb+60u));
    boxPair.firstA=geometry.Load(ga+52u);
    boxPair.countA=geometry.Load(ga+56u);
    boxPair.firstB=geometry.Load(gb+52u);
    boxPair.countB=geometry.Load(gb+56u);
    if(boxPair.kindA==2u &&
       (boxPair.countA<4u || boxPair.firstA>p.hullCount ||
        boxPair.countA>p.hullCount-boxPair.firstA))return;
    if(boxPair.kindB==2u &&
       (boxPair.countB<4u || boxPair.firstB>p.hullCount ||
        boxPair.countB>p.hullCount-boxPair.firstB))return;
    if(boxPair.kindA==1u)boxPair.halfA=boxPair.radiusA;
    if(boxPair.kindB==1u)boxPair.halfB=boxPair.radiusB;
    // Support vertices retain their original local coordinates; EPA
    // convergence uses hull dimensions, not their origin-relative reach.
    if(boxPair.kindA==2u) {
        const float extent=asfloat(geometry.Load(ga+60u));
        if(!(extent>0.f) || !isfinite(extent))return;
        boxPair.halfA=float3(extent,extent,extent);
    }
    if(boxPair.kindB==2u) {
        const float extent=asfloat(geometry.Load(gb+60u));
        if(!(extent>0.f) || !isfinite(extent))return;
        boxPair.halfB=float3(extent,extent,extent);
    }
    float distance=asfloat(geometry.Load(ga+12u))+
                   asfloat(geometry.Load(gb+12u));
    GjkWitness contact=(GjkWitness)0;
    GjkSimplex simplex;
#ifdef FYZZXYZZY_GJK_STAGED_ADVANCE
    const uint cacheBase=p.edgeCacheBias+edge*240u;
    GjkGpuState state;
#ifdef FYZZXYZZY_GJK_STAGED_PUBLISH
    state=gjkLoadGpuState(cacheBase);
    if(state.phase!=2u)return;
    uint outcome=state.outcome;
#else
    if(p.gjkPass==0u)state=gjkInitialState(boxPair,distance);
    else state=gjkLoadGpuState(cacheBase);
    uint outcome=0u;
    if(state.phase==2u) {
        outcome=state.outcome;
    }else if(p.gjkPass==32u) {
        outcome=state.pointCore!=0u && state.simplex.count>0u?3u:0u;
    }else {
        const float dist=sqrt(gjkLength2(state.closest));
        const float epsilon=0.005f*min(
            min(boxPair.halfA.x,min(boxPair.halfA.y,boxPair.halfA.z)),
            min(boxPair.halfB.x,min(boxPair.halfB.y,boxPair.halfB.z)));
        if(state.simplex.count>0u && dist<=epsilon && state.pointCore==0u) {
            outcome=3u;
        }else if(!(dist>0.f)) {
            outcome=state.pointCore!=0u && state.simplex.count>0u?3u:0u;
        }else {
            const GjkSupportPoint support=gjkSupport(boxPair,-state.closest);
            const float projection=gjkDot(state.closest*(1.f/dist),support.q);
            if(projection>state.contactLimit) {
                outcome=0u;
            }else if(state.simplex.count>0u &&
                     projection>dist*(1.f-0.000225f)) {
                outcome=1u;
            }else {
                const bool duplicate=
                    (state.simplex.count>0u && support.ai==state.simplex.point0.ai &&
                     support.bi==state.simplex.point0.bi) ||
                    (state.simplex.count>1u && support.ai==state.simplex.point1.ai &&
                     support.bi==state.simplex.point1.bi) ||
                    (state.simplex.count>2u && support.ai==state.simplex.point2.ai &&
                     support.bi==state.simplex.point2.bi) ||
                    (state.simplex.count>3u && support.ai==state.simplex.point3.ai &&
                     support.bi==state.simplex.point3.bi);
                if(duplicate)outcome=projection>0.f?1u:(state.pointCore!=0u?3u:0u);
                else if(state.simplex.count==4u)outcome=3u;
                else {
                    gjkAppend(state.simplex,support);
                    state.projection=projection;
                    state.phase=1u;
                    gjkStoreGpuState(cacheBase,state);
                    return;
                }
            }
        }
    }
    state.phase=2u;
    state.outcome=outcome;
    gjkStoreGpuState(cacheBase,state);
    return;
#endif
    if(outcome==1u) {
        const GjkClosest nearest=gjkCachedClosest(state);
        outcome=nearest.mask!=0u &&
                gjkContact(boxPair,nearest,state.simplex,contact) &&
                contact.separation<=distance?1u:0u;
    }
    simplex=state.simplex;
#else
    const uint outcome=gjkBoxContinuationState(
        boxPair,distance,contact,simplex);
#endif
    if(outcome==3u) {
        const uint pending=p.edgeCacheBias+edge*240u;
        if(simplex.count==0u || simplex.count>4u) {
            results.Store(result+8u,5u);
            publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
                p.transformBias,p.geometryBias,p.edgeCacheBias,
                p.shapeCapacity,p.edgeCapacity);
            return;
        }
        // EPA reconstructs the simplex from immutable shape feature IDs.
        // The inactive contact slots hold only the admitted feature pairs.
        edgeCaches.Store2(pending+80u,uint2(simplex.point0.ai,simplex.point0.bi));
        if(simplex.count>1u)
            edgeCaches.Store2(pending+88u,uint2(simplex.point1.ai,simplex.point1.bi));
        if(simplex.count>2u)
            edgeCaches.Store2(pending+96u,uint2(simplex.point2.ai,simplex.point2.bi));
        if(simplex.count>3u)
            edgeCaches.Store2(pending+104u,uint2(simplex.point3.ai,simplex.point3.bi));
        results.Store(result+24u,simplex.count);
        results.Store(result+8u,4u);
#ifndef FYZZXYZZY_GJK_STAGED_ADVANCE
        uint destination;
        dispatchArgs.InterlockedAdd(p.argsBias,1u,destination);
        work.Store(p.workBias+destination*4u,i);
#endif
        return;
    }
    const bool admitted=outcome==1u;
    uint cache=p.edgeCacheBias+edge*240u;
    if(admitted && limit==0u) {
        // A valid contact with no destination must regenerate later.
        results.Store(result+8u,2u);
        edgeCaches.Store(cache+12u,0u);
        edgeCaches.Store(cache+64u,0u);
        edgeCaches.Store(cache+68u,0u);
        publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
        p.transformBias,p.geometryBias,p.edgeCacheBias,
        p.shapeCapacity,p.edgeCapacity);
        return;
    }
    if(admitted) {
        const uint persistent=cache+80u;
        edgeCaches.Store3(persistent,asuint(contact.localA));
        edgeCaches.Store3(persistent+12u,asuint(contact.localB));
        edgeCaches.Store3(persistent+24u,asuint(contact.normalB));
        edgeCaches.Store(persistent+36u,asuint(contact.separation));
        edgeCaches.Store(cache+12u,1u);
        results.Store(result,1u);
        results.Store(result+20u,1u);
        results.Store(result+24u,0u);
    }else {
        edgeCaches.Store(cache+12u,0u);
        results.Store(result,0u);
        results.Store(result+4u,0u);
        results.Store(result+20u,0u);
        results.Store(result+24u,0u);
    }
    edgeCaches.Store(cache+68u,0u);
    results.Store(result+8u,0u);
    if(admitted && geometryPolicy!=0u &&
       boxPair.kindA!=1u && boxPair.kindB!=1u &&
       (boxPair.kindA>=2u || boxPair.kindB>=2u) &&
       results.Load(result+28u)!=0u) {
        results.Store(result+16u,1u);
        return;
    }
    publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
        p.transformBias,p.geometryBias,p.edgeCacheBias,
        p.shapeCapacity,p.edgeCapacity);
}

