// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

// GuPCMContactBoxBox: source box SAT, reference-face selection and
// incident-polygon clipping. Manifold persistence belongs to Sc's manager.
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
RWByteAddressBuffer dispatchArgs : register(u5,space0);
#ifdef __spirv__
[[vk::binding(6,0)]]
#endif
RWByteAddressBuffer streamContacts : register(u6,space0);
#ifdef __spirv__
[[vk::binding(7,0)]]
#endif
RWByteAddressBuffer hullVertices : register(u7,space0);
#ifdef __spirv__
[[vk::binding(8,0)]]
#endif
RWByteAddressBuffer schedule : register(u8,space0);

struct Parameters {
    uint pairCount;
    uint transformBias;
    uint geometryBias;
    uint pairBias;
    uint resultBias;
    uint edgeCacheBias;
    uint shapeCapacity;
    uint edgeCapacity;
    uint argsBias;
    uint outputBias;
    uint hullBias;
    uint hullCount;
    uint headerBias;
    uint contactEpoch;
    uint scheduleBias;
    uint selectedSchedule;
};
#ifdef __spirv__
[[vk::push_constant]] Parameters p;
#else
ConstantBuffer<Parameters> p : register(b0,space0);
#endif

struct Frame {
    float3 x,y,z,position;
};
#include "physx_source_pcm_box_math_native.hlsli"
float3x3 quaternionBasis(float4 q) {
    // GuPCMContactBoxBox builds axes by rotating unit vectors. Retain
    // that operation order where incident-face alignment is nearly tied.
    return float3x3(
        rotateSource(q,float3(1.f,0.f,0.f)),
        rotateSource(q,float3(0.f,1.f,0.f)),
        rotateSource(q,float3(0.f,0.f,1.f)));
}
float3 apply(float3x3 basis,float3 v) {
    return basis[0]*v.x+basis[1]*v.y+basis[2]*v.z;
}
float3 local(float3x3 basis,float3 position,float3 world) {
    float3 v=world-position;
    return float3(dot(v,basis[0]),dot(v,basis[1]),dot(v,basis[2]));
}
float3 project(Frame f,float3 world) {
    float3 v=world-f.position;
    return float3(dot(v,f.x),dot(v,f.y),dot(v,f.z));
}
float3 unproject(Frame f,float3 v) {
    return f.position+((f.x*v.x+f.y*v.y)+f.z*v.z);
}
float component(float3 v,uint i) {
    return i==0u?v.x:(i==1u?v.y:v.z);
}
#include "physx_source_pcm_sc_contact_publish_native.hlsli"

uint cachePointAddress(uint edgeBase,uint contactIndex) {
    return edgeBase+80u+contactIndex*40u;
}
// Each lane owns its clip points. The vertex/corner/segment enumeration
// emits at most 15 points; point-major storage keeps lane writes adjacent.
groupshared float clipX[1024],clipY[1024],clipZ[1024];
float3 clipPoint(uint lane,uint index) {
    const uint slot=index*64u+lane;
    return float3(clipX[slot],clipY[slot],clipZ[slot]);
}
void storeSelectedContact(uint edgeBase,uint slot,float3 v,Frame f,
                          float3x3 A,float3 pa,float3x3 B,float3 pb,
                          float3 normalB,bool flipped) {
    const float3 reference=float3(v.xy,0.f);
    const float3 w0=unproject(f,flipped?v:reference);
    const float3 w1=unproject(f,flipped?reference:v);
    const uint dst=cachePointAddress(edgeBase,slot);
    edgeCaches.Store3(dst,asuint(local(A,pa,w0)));
    edgeCaches.Store3(dst+12u,asuint(local(B,pb,w1)));
    edgeCaches.Store3(dst+24u,asuint(normalB));
    edgeCaches.Store(dst+36u,asuint(-v.z));
}
// GuPersistentContactManifold::refreshContactPoints and
// invalidate_BoxConvex, operating directly on the Sc EdgeIndex record.
// The relative transform belongs to B; no independently owned cache.
bool refreshEdge(uint edgeBase,float3 pa,float3 pb,float4 qa,float4 qb,
                 float3 ea,float3 eb,float minExtentA,float minExtentB,
                 float contactDistance) {
    const float4 inverseB=conjugate(qb);
    const float3 relative=rotateSource(inverseB,pa-pb);
    const float4 rotation=quatProduct(inverseB,qa);
    const uint initialized=edgeCaches.Load(edgeBase+64u);
    if(initialized==0u) {
        // GuPersistentContactManifold::clear discards the old count;
        // stale witness and pose bytes are unreachable until rebuilt.
        // Publish the new B-local frame without reading either stale
        // quaternion or the old contact slots.
        edgeCaches.Store(edgeBase+12u,0u);
        edgeCaches.Store(edgeBase+68u,0u);
        edgeCaches.Store3(edgeBase,asuint(relative));
        edgeCaches.Store4(edgeBase+16u,asuint(rotation));
        edgeCaches.Store4(edgeBase+32u,asuint(qa));
        edgeCaches.Store4(edgeBase+48u,asuint(qb));
        edgeCaches.Store(edgeBase+64u,1u);
        return true;
    }
    uint count=edgeCaches.Load(edgeBase+12u);
    const uint initial=count;
    const float margin=min(min(0.15f*minExtentA,0.15f),
                           min(0.15f*minExtentB,0.15f));
    const float breakingSq=(margin*0.8f)*(margin*0.8f);
    for(uint i=count;i>0u;--i) {
        uint offset=cachePointAddress(edgeBase,i-1u);
        float3 localA=asfloat(edgeCaches.Load3(offset));
        float3 localB=asfloat(edgeCaches.Load3(offset+12u));
        float3 normal=asfloat(edgeCaches.Load3(offset+24u));
        float3 v=relative+rotateSource(rotation,localA)-localB;
        float distance=dot(v,normal);
        float3 tangent=v-normal*distance;
        if(dot(tangent,tangent)>breakingSq) {
            --count;
            if(i-1u!=count) {
                uint from=cachePointAddress(edgeBase,count);
                [unroll]
                for(uint k=0u;k<10u;++k)
                    edgeCaches.Store(offset+k*4u,
                                    edgeCaches.Load(from+k*4u));
            }
        }else
            edgeCaches.Store(offset+36u,asuint(distance));
    }
    edgeCaches.Store(edgeBase+12u,count);
    const float3 previous=asfloat(edgeCaches.Load3(edgeBase));
    const float4 previousA=asfloat(edgeCaches.Load4(edgeBase+32u));
    const float4 previousB=asfloat(edgeCaches.Load4(edgeBase+48u));
    const float translation=max(abs(relative.x-previous.x),
        max(abs(relative.y-previous.y),abs(relative.z-previous.z)));
    const float thresholds[5]={0.5f,0.125f,0.25f,0.375f,0.375f};
    const float quaternionThresholds[5]={
        0.9998f,0.9999f,0.9999f,0.9999f,0.9999f};
    float qaDot=dot(qa,previousA),qbDot=dot(qb,previousB);
    float limit=margin*thresholds[count];
    bool regenerate=count!=initial ||
        translation>limit || qaDot<quaternionThresholds[count] ||
        qbDot<quaternionThresholds[count];
    if(!regenerate) {
        float arcA=qaDot<1.f?acos(max(-1.f,qaDot)):0.f;
        float arcB=qbDot<1.f?acos(max(-1.f,qbDot)):0.f;
        regenerate=arcA*sqrt(dot(ea,ea))>limit ||
                   arcB*sqrt(dot(eb,eb))>limit;
    }
    if(regenerate) {
        edgeCaches.Store3(edgeBase,asuint(relative));
        edgeCaches.Store4(edgeBase+16u,asuint(rotation));
        edgeCaches.Store4(edgeBase+32u,asuint(qa));
        edgeCaches.Store4(edgeBase+48u,asuint(qb));
        edgeCaches.Store(edgeBase+64u,1u);
    }
    return regenerate;
}
void publishPair(uint offset,uint count,uint overlap,uint status,uint edge,
                 uint selectedCount,uint packed,uint regenerated) {
    results.Store4(offset,uint4(count,overlap,status,edge));
    results.Store4(offset+16u,uint4(0u,selectedCount,packed,regenerated));
}

void emit(float3 v,uint lane,uint limit,inout uint count,inout uint status) {
    if(count>=limit || count>=16u) {
        status=2u;
        return;
    }
    const uint slot=count*64u+lane;
    clipX[slot]=v.x;
    clipY[slot]=v.y;
    clipZ[slot]=v.z;
    ++count;
}
bool contains(float3 poly[4],float3 v,float3 low,float3 high) {
    if(v.x<low.x || v.y<low.y || v.x>high.x || v.y>high.y)return false;
    uint hits=0u;
    float eps=1.1920928955078125e-7f;
    [unroll]
    for(uint i=0u,j=3u;i<4u;j=i++) {
        float3 a=poly[j],b=poly[i];
        if((v.x==a.x && v.y==a.y) ||
           (v.x==b.x && v.y==b.y))return true;
        if((a.y>v.y)!=(b.y>v.y)) {
            float dx=b.x-a.x,dy=b.y-a.y;
            float part=(v.y-a.y)*dx+(a.x+eps)*dy;
            float target=v.x*dy;
            bool intersection=dy>0.f?part>=target:target>=part;
            if(intersection && ++hits==2u)return false;
        }
    }
    return hits>0u;
}
bool intersectSegment(float3 start,float3 delta,float3 high,float3 low,
                      out float enter,out float leave) {
    enter=0.f; leave=1.f;
    [unroll]
    for(uint axis=0u;axis<3u;++axis) {
        float x=component(start,axis),d=component(delta,axis);
        float mn=component(low,axis),mx=component(high,axis);
        if(abs(d)<1.e-6f) {
            if(x<mn || x>mx)return false;
            continue;
        }
        float one=(mn-x)/d,two=(mx-x)/d;
        enter=max(enter,min(one,two));
        leave=min(leave,max(one,two));
    }
    return enter<=leave && enter<=1.f;
}
void clip(float3 poly[4],float3 incidentNormal,
          float faceX,float faceY,float distance,
          uint lane,uint limit,inout uint count,inout uint status) {
    faceX*=1.0001f;faceY*=1.0001f;
    bool penetrating[4],inside[4];
    float3 minimum=float3(3.402823466e38f,3.402823466e38f,3.402823466e38f);
    float3 maximum=-minimum;
    float3 high=float3(faceX,faceY,3.402823466e38f);
    [unroll]
    for(uint i=0u;i<4u;++i) {
        float3 v=poly[i];
        minimum.xy=min(minimum.xy,v.xy);
        maximum.xy=max(maximum.xy,v.xy);
        penetrating[i]=-v.z<distance;
        inside[i]=penetrating[i] &&
            abs(v.x)<=faceX && abs(v.y)<=faceY;
        if(inside[i])
            emit(v,lane,limit,count,status);
    }
    if(count==4u)return;
    if(incidentNormal.z!=0.f) {
        float3 corners[4]={
            float3(faceX,faceY,0.f),float3(faceX,-faceY,0.f),
            float3(-faceX,faceY,0.f),float3(-faceX,-faceY,0.f)};
        [unroll]
        for(uint i=0u;i<4u;++i) {
            float3 corner=corners[i];
            if(!contains(poly,corner,minimum,maximum))continue;
            float nom=dot(incidentNormal,poly[0]-corner);
            float depth=nom/incidentNormal.z;
            float separation=-depth;
            if(distance>separation)
                emit(float3(corner.xy,depth),lane,limit,count,status);
        }
    }
    float3 low=float3(-faceX,-faceY,
                       -distance-1.1920928955078125e-7f);
    [unroll]
    for(uint i=0u,j=3u;i<4u;j=i++) {
        if(!penetrating[i]&&!penetrating[j])continue;
        bool c0=penetrating[i]&&inside[i];
        bool c1=penetrating[j]&&inside[j];
        if(c0&&c1)continue;
        float3 edge=poly[j]-poly[i];
        float t0,t1;
        if(!intersectSegment(poly[i],edge,high,low,t0,t1))continue;
        if(!c0) {
            float3 v=poly[i]+edge*t0;
            emit(v,lane,limit,count,status);
        }
        if(!c1) {
            float3 v=poly[i]+edge*t1;
            emit(v,lane,limit,count,status);
        }
    }
}

// Reduction uses the same B-local projection and swap-last ordering as
// the selected witnesses, without materializing discarded local points.
float3 candidateLocalB(uint lane,uint index,Frame f,float3x3 B,
                       float3 pb,bool flipped) {
    const float3 v=clipPoint(lane,index);
    return local(B,pb,unproject(f,flipped?float3(v.xy,0.f):v));
}
float candidateDepth(uint lane,uint index) {
    return -clipZ[index*64u+lane];
}
float candidateDistanceSquared(float3 a,float3 b) {
    float3 d=a-b;
    return dot(d,d);
}
uint4 selectBatch(uint lane,uint count,Frame f,float3x3 B,
                  float3 pb,float3 normalB,bool flipped) {
    uint available[16];
    for(uint i=0u;i<count;++i)available[i]=i;
    uint remaining=count;
    uint4 selected=uint4(0u,0u,0u,0u);
    float deepestDepth=candidateDepth(lane,0u);
    float shallowestDepth=deepestDepth;
    uint deepest=0u;
    for(uint i=1u;i<count;++i) {
        float depth=candidateDepth(lane,i);
        shallowestDepth=max(shallowestDepth,depth);
        if(deepestDepth>depth) {
            deepestDepth=depth;
            deepest=i;
        }
    }
    selected.x=deepest;
    --remaining;
    available[deepest]=available[remaining];

    uint furthestPosition=0u;
    float3 anchor=candidateLocalB(lane,selected.x,f,B,pb,flipped);
    float farthestSquared=candidateDistanceSquared(
        candidateLocalB(lane,available[0],f,B,pb,flipped),anchor);
    for(uint i=1u;i<remaining;++i) {
        float value=candidateDistanceSquared(
            candidateLocalB(lane,available[i],f,B,pb,flipped),anchor);
        if(value>farthestSquared) {
            farthestSquared=value;
            furthestPosition=i;
        }
    }
    selected.y=available[furthestPosition];
    --remaining;
    available[furthestPosition]=available[remaining];

    float3 baseline=candidateLocalB(lane,selected.y,f,B,pb,flipped)-anchor;
    float3 transverse=cross(baseline,normalB);
    float transverseSquared=dot(transverse,transverse);
    if(transverseSquared>0.f)
        transverse*=1.f/sqrt(transverseSquared);
    else
        transverse=normalB;

    float greatest=-3.402823466e38f;
    float least=3.402823466e38f;
    uint greatestPosition=0u,leastPosition=0u;
    for(uint i=0u;i<remaining;++i) {
        float side=dot(candidateLocalB(lane,available[i],f,B,pb,flipped)-anchor,transverse);
        if(side>greatest) {
            greatest=side;
            greatestPosition=i;
        }
        if(side<least) {
            least=side;
            leastPosition=i;
        }
    }
    selected.z=available[greatestPosition];
    --remaining;
    available[greatestPosition]=available[remaining];
    if(leastPosition==remaining)leastPosition=greatestPosition;
    if(least*greatest>0.f) {
        greatest=-3.402823466e38f;
        for(uint i=0u;i<remaining;++i) {
            float side=dot(candidateLocalB(lane,available[i],f,B,pb,flipped)-anchor,transverse);
            if(side>greatest) {
                greatest=side;
                leastPosition=i;
            }
        }
    }
    selected.w=available[leastPosition];
    --remaining;
    available[leastPosition]=available[remaining];

    const float threshold=0.02f; // PxTolerancesScale.length = 1
    if(deepestDepth<threshold && shallowestDepth>threshold) {
        for(uint i=0u;i<4u;++i) {
            float depth=candidateDepth(lane,selected[i]);
            if(depth>threshold) {
                uint replacement=remaining;
                for(uint j=0u;j<remaining;++j) {
                    float candidate=candidateDepth(lane,available[j]);
                    if(depth>candidate && threshold>candidate) {
                        depth=candidate;
                        replacement=j;
                    }
                }
                if(replacement<remaining) {
                    uint prior=selected[i];
                    selected[i]=available[replacement];
                    available[replacement]=prior;
                }
            }
        }
    }
    return selected;
}

#include "physx_source_pcm_sphere_native.hlsli"
#include "physx_source_pcm_plane_native.hlsli"

[numthreads(64,1,1)]
void main(uint3 thread : SV_DispatchThreadID,uint3 lane : SV_GroupThreadID) {
    uint i=thread.x;
    // The counted path leaves continuation initialization to its producer,
    // which must also run when selection emits zero candidate groups.
    if(p.selectedSchedule==0u && i==0u)
        dispatchArgs.Store3(p.argsBias,uint3(0u,1u,1u));
    if(i>=p.pairCount)return;
    if(p.selectedSchedule!=0u && i>=schedule.Load(p.scheduleBias))return;
    const uint refresh=schedule.Load(p.scheduleBias+(i+p.selectedSchedule)*4u);
    const uint edge=refresh&0x0fffffffu;
    const uint result=p.resultBias+i*32u;
    if(edge>=p.edgeCapacity) {
        publishPair(result,0u,0u,1u,edge,0u,0u,0u);
        publishScContacts(i,0u,0u,edge,result,p.outputBias,p.headerBias,
            p.transformBias,p.geometryBias,p.edgeCacheBias,
            p.shapeCapacity,p.edgeCapacity);
        return;
    }
    const uint source=p.pairBias+edge*16u;
    uint a=pairs.Load(source),b=pairs.Load(source+4u);
    uint geometryPolicy=pairs.Load(source+8u);
    uint flags=pairs.Load(source+12u)|(refresh&0x10000000u);
    // Cache invalidation is addressed by manager identity, not refresh rank.
    if((flags&0xa0000000u)!=0u)
        pairs.Store(source+12u,flags&~0xb0000000u);
    uint limit=flags&0x0fffffffu;
    if((flags&0x10000000u)!=0u) {
        // Sc's bounded Gu witness already occupies this output slot.
        // Leave its contact stream and device witness history untouched.
        results.Store3(result+8u,uint3(0u,edge,0u));
        return;
    }
    uint state=p.edgeCacheBias+edge*240u;
    uint prior=(flags&0x80000000u)!=0u
        ? ((flags&0x20000000u)!=0u?1u:0u)
        : (edgeCaches.Load(state+72u)&1u);
    edgeCaches.Store(state+76u,(p.contactEpoch<<1u)|prior);
    if((flags&0x40000000u)!=0u) {
        sourcePcmPlanePair(i,b,edge,result,asfloat(a),asfloat(geometryPolicy),flags);
        return;
    }
    uint count=0u,overlap=0u,status=0u,regenerated=0u;
    uint4 selection=uint4(0u,1u,2u,3u);
    if(a>=p.shapeCapacity || b>=p.shapeCapacity || a==b ||
       limit>16u || geometryPolicy>1u) {
        status=1u;
    }else {
        uint ta=p.transformBias+a*32u,tb=p.transformBias+b*32u;
        float3 pa=asfloat(transforms.Load3(ta+16u));
        float3 pb=asfloat(transforms.Load3(tb+16u));
        uint ga=p.geometryBias+a*64u,gb=p.geometryBias+b*64u;
        float3 ea=asfloat(geometry.Load3(ga));
        float3 eb=asfloat(geometry.Load3(gb));
        float distance=asfloat(geometry.Load(ga+12u))+
                       asfloat(geometry.Load(gb+12u));
        uint edgeBase=p.edgeCacheBias+edge*240u;
        if((flags&0x80000000u)!=0u) {
            // Source PxsContactManager reset invalidates the witness
            // count and GJK continuation, not the 240-byte storage.
            // refreshEdge overwrites the relative pose on first use.
            edgeCaches.Store(edgeBase+12u,0u);
            edgeCaches.Store2(edgeBase+64u,uint2(0u,0u));
        }
        float4 qa=asfloat(transforms.Load4(ta));
        float4 qb=asfloat(transforms.Load4(tb));
        if(edgeCaches.Load(edgeBase+12u)>4u ||
           edgeCaches.Load(edgeBase+64u)>1u) {
            publishPair(result,0u,0u,1u,edge,0u,0u,0u);
            publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
                p.transformBias,p.geometryBias,p.edgeCacheBias,
                p.shapeCapacity,p.edgeCapacity);
            return;
        }
        const uint kindA=geometry.Load(ga+28u);
        const uint kindB=geometry.Load(gb+28u);
        const float marginA=kindA==2u?asfloat(geometry.Load(ga+60u)):
            min(ea.x,min(ea.y,ea.z));
        const float marginB=kindB==2u?asfloat(geometry.Load(gb+60u)):
            min(eb.x,min(eb.y,eb.z));
        const bool capsule=kindA==3u || kindB==3u;
        const float halfA=kindA==3u?asfloat(geometry.Load(ga+60u)):0.f;
        const float halfB=kindB==3u?asfloat(geometry.Load(gb+60u)):0.f;
        if(capsule &&
           (kindA==1u || kindA==3u) && (kindB==1u || kindB==3u)) {
            sourcePcmRoundedPair(i,a,b,edge,limit,result,pa,pb,qa,qb,
                ea.y,eb.y,halfA,halfB,distance);
            return;
        }
        if(kindA>=2u || kindB>=2u) {
            // Support-mapped pairs skip box SAT. Rounded witnesses
            // are regenerated at the current orientation.
            const uint startA=geometry.Load(ga+52u);
            const uint countA=geometry.Load(ga+56u);
            const uint startB=geometry.Load(gb+52u);
            const uint countB=geometry.Load(gb+56u);
            const bool validA=kindA!=2u ||
                (countA>=4u && startA<=p.hullCount &&
                 countA<=p.hullCount-startA);
            const bool validB=kindB!=2u ||
                (countB>=4u && startB<=p.hullCount &&
                 countB<=p.hullCount-startB);
            if((kindA>3u || kindB>3u) || !validA || !validB ||
               !(marginA>0.f) || !(marginB>0.f) ||
               (kindA==3u && (!(halfA>0.f) || !isfinite(halfA))) ||
               (kindB==3u && (!(halfB>0.f) || !isfinite(halfB)))) {
                publishPair(result,0u,0u,1u,edge,0u,0u,0u);
                publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
                    p.transformBias,p.geometryBias,p.edgeCacheBias,
                    p.shapeCapacity,p.edgeCapacity);
                return;
            }
            bool regenerate=true;
            if(!capsule)regenerate=refreshEdge(
                edgeBase,pa,pb,qa,qb,ea,eb,marginA,marginB,distance);
            if(!regenerate) {
                const uint cached=edgeCaches.Load(edgeBase+12u);
                if(cached>4u) {
                    publishPair(result,0u,0u,1u,edge,0u,0u,0u);
                    publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
                        p.transformBias,p.geometryBias,p.edgeCacheBias,
                        p.shapeCapacity,p.edgeCapacity);
                    return;
                }
                uint packed=0u;
                for(uint j=0u;j<cached;++j) {
                    const float depth=asfloat(
                        edgeCaches.Load(edgeBase+80u+j*40u+36u));
                    if(depth>distance)continue;
                    if(count<limit)packed|=count<<(count*8u);
                    ++count;
                }
                overlap=count>0u?1u:0u;
                status=count>limit?2u:0u;
                count=min(count,limit);
                publishPair(result,count,overlap,status,edge,
                    count,packed,0u);
                publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
                    p.transformBias,p.geometryBias,p.edgeCacheBias,
                    p.shapeCapacity,p.edgeCapacity);
                return;
            }
            edgeCaches.Store(edgeBase+12u,0u);
            if(capsule)edgeCaches.Store(edgeBase+64u,1u);
            edgeCaches.Store(edgeBase+68u,1u);
            publishPair(result,0u,1u,3u,edge,0u,0u,1u);
            publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
                p.transformBias,p.geometryBias,p.edgeCacheBias,
                p.shapeCapacity,p.edgeCapacity);
            return;
        }
        if(sourcePcmSpherePair(i,a,b,edge,limit,result,
                               ga,gb,pa,pb,qa,qb,distance))
            return;
        bool regenerate=refreshEdge(
            edgeBase,pa,pb,qa,qb,ea,eb,marginA,marginB,distance);
        if(!regenerate) {
            uint cached=edgeCaches.Load(edgeBase+12u);
            uint eligible=0u;
            for(uint j=0u;j<cached;++j) {
                uint source=cachePointAddress(edgeBase,j);
                float depth=asfloat(edgeCaches.Load(source+36u));
                if(depth<=distance)++eligible;
            }
            count=min(eligible,limit);
            uint needsGjk=edgeCaches.Load(edgeBase+68u);
            overlap=(eligible>0u || needsGjk!=0u)?1u:0u;
            if(eligible>limit)status=2u;
            else if(needsGjk!=0u)status=3u;
            uint selection=count==0u?0u:
                0u|(1u<<8u)|(2u<<16u)|(3u<<24u);
            publishPair(result,count,overlap,status,edge,
                        min(count,4u),selection,0u);
            publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
                p.transformBias,p.geometryBias,p.edgeCacheBias,
                p.shapeCapacity,p.edgeCapacity);
            return;
        }
        regenerated=1u;
        float3x3 A=quaternionBasis(qa);
        float3x3 B=quaternionBasis(qb);
        precise float3 delta=pb-pa;
        const float3 pairA=0.f,pairB=delta;
        float3 s[6]={A[0],A[1],A[2],B[0],B[1],B[2]};
        float3x3 incident;
        float overlapFaces[6],sign[6];
        bool separated=false;
        [unroll]
        for(uint axis=0u;axis<6u;++axis) {
            bool isA=axis<3u;
            float3 n=s[axis];
            uint k=axis%3u;
            float3x3 other=isA?B:A;
            float3 h=isA?eb:ea;
            float radius=(abs(dot(n,other[0]))+1.e-6f)*h.x+
                         (abs(dot(n,other[1]))+1.e-6f)*h.y+
                         (abs(dot(n,other[2]))+1.e-6f)*h.z;
            sign[axis]=dot(delta,n);
            overlapFaces[axis]=component(isA?ea:eb,k)+radius-
                               abs(sign[axis])+distance;
            if(overlapFaces[axis]<0.f)separated=true;
        }
        [unroll]
        for(uint j=0u;j<3u;++j) {
            [unroll]
            for(uint k=0u;k<3u;++k) {
                float3 axis=cross(A[j],B[k]);
                float ra=0.f,rb=0.f;
                [unroll]
                for(uint m=0u;m<3u;++m) {
                    if(m!=j)ra+=(abs(dot(axis,A[m]))+1.e-6f)*ea[m];
                    if(m!=k)rb+=(abs(dot(axis,B[m]))+1.e-6f)*eb[m];
                }
                if(abs(dot(delta,axis))>ra+rb+distance)separated=true;
            }
        }
        if(!separated) {
            overlap=1u;
            uint feature=0u;
            float best=overlapFaces[0];
            [unroll]
            for(uint axis=1u;axis<6u;++axis) {
                if(best>overlapFaces[axis]) {
                    best=overlapFaces[axis];
                    feature=axis;
                }
            }
            bool flipped=feature>=3u;
            bool nonpositive=sign[feature]<=0.f;
            float3x3 face=flipped?B:A;
            float3 referenceHalf=flipped?eb:ea;
            // Clip in the pair frame before storing shape-local witnesses.
            float3 facePosition=flipped?pairB:pairA;
            incident=flipped?A:B;
            float3 incidentPosition=flipped?pairA:pairB;
            float3 incidentHalf=flipped?ea:eb;
            Frame f;
            float3 normal;
            float faceX,faceY;
            if(feature%3u==0u) {
                normal=nonpositive?face[0]:-face[0];
                f.x=flipped
                    ? (nonpositive?face[2]:-face[2])
                    : (nonpositive?-face[2]:face[2]);
                f.y=face[1];f.z=flipped?-normal:normal;
                f.position=facePosition+face[0]*
                    (flipped?(nonpositive?referenceHalf.x:-referenceHalf.x):
                             (nonpositive?-referenceHalf.x:referenceHalf.x));
                faceX=referenceHalf.z;faceY=referenceHalf.y;
            }else if(feature%3u==1u) {
                normal=nonpositive?face[1]:-face[1];
                f.x=face[0];
                f.y=flipped
                    ? (nonpositive?face[2]:-face[2])
                    : (nonpositive?-face[2]:face[2]);
                f.z=flipped?-normal:normal;
                f.position=facePosition+face[1]*
                    (flipped?(nonpositive?referenceHalf.y:-referenceHalf.y):
                             (nonpositive?-referenceHalf.y:referenceHalf.y));
                faceX=referenceHalf.x;faceY=referenceHalf.z;
            }else {
                normal=nonpositive?face[2]:-face[2];
                f.x=face[0];
                f.y=flipped
                    ? (nonpositive?-face[1]:face[1])
                    : (nonpositive?face[1]:-face[1]);
                f.z=flipped?-normal:normal;
                f.position=facePosition+face[2]*
                    (flipped?(nonpositive?referenceHalf.z:-referenceHalf.z):
                             (nonpositive?-referenceHalf.z:referenceHalf.z));
                faceX=referenceHalf.x;faceY=referenceHalf.y;
            }
            float3 search=-f.z;
            // Preserve source scalar evaluation order at incident-face ties.
            precise float3 scoreX=search*incident[0];
            precise float3 scoreY=search*incident[1];
            precise float3 scoreZ=search*incident[2];
            precise float dx=abs((scoreX.x+scoreX.y)+scoreX.z);
            precise float dy=abs((scoreY.x+scoreY.y)+scoreY.z);
            precise float dz=abs((scoreZ.x+scoreZ.y)+scoreZ.z);
            uint axis=dx>=dy&&dx>=dz?0u:(dy>=dz?1u:2u);
            float facing=dot(search,incident[axis]);
            float signedExtent=facing>0.f
                ?-component(incidentHalf,axis)
                : component(incidentHalf,axis);
            float3 center=incidentPosition+
                incident[axis]*signedExtent;
            uint uAxis=axis==0u?1u:0u;
            uint vAxis=axis==2u?1u:2u;
            float3 u=incident[uAxis]*component(incidentHalf,uAxis);
            float3 v=incident[vAxis]*component(incidentHalf,vAxis);
            float3 poly[4]={
                project(f,center+(u+v)),
                project(f,center+(u-v)),
                project(f,center-(u+v)),
                project(f,center-(u-v))};
            float3 incidentNormal=project(f,
                f.position+(facing>0.f?-incident[axis]:incident[axis]));
            clip(poly,incidentNormal,faceX,faceY,distance,
                 lane.x,limit,count,status);
            if(status==0u && count!=0u) {
                const float3 normalB=local(B,float3(0.f,0.f,0.f),normal);
                if(count>4u)
                    selection=selectBatch(lane.x,count,f,B,pairB,normalB,flipped);
                for(uint j=0u;j<min(count,4u);++j)
                    storeSelectedContact(edgeBase,j,clipPoint(lane.x,selection[j]),
                                         f,A,pairA,B,pairB,normalB,flipped);
            }
        }
        // Box clipping owns SAT contacts. A clip without witnesses
        // enters the sparse GJK continuation, not a second inline solve.
        if(overlap!=0u && count==0u && status==0u)
            status=3u;
    }
    uint selectedCount=status==0u?min(count,4u):0u;
    uint packed=selectedCount==0u?0u:
        selection.x|(selection.y<<8u)|(selection.z<<16u)|(selection.w<<24u);
    if(regenerated!=0u && status==2u) {
        // A partial clip is not a valid PCM manifold. Require full
        // regeneration even when the next frame has the same pose.
        uint edgeBase=p.edgeCacheBias+edge*240u;
        edgeCaches.Store(edgeBase+12u,0u);
        edgeCaches.Store(edgeBase+64u,0u);
        edgeCaches.Store(edgeBase+68u,0u);
    }
    if(regenerated!=0u && (status==0u || status==3u)) {
        uint edgeBase=p.edgeCacheBias+edge*240u;
        edgeCaches.Store(edgeBase+12u,selectedCount);
        // GJK/EPA owns cases where overlap has no clipped witnesses.
        uint needsGjk=status==3u?1u:0u;
        edgeCaches.Store(edgeBase+68u,needsGjk);
        if(needsGjk!=0u)status=3u;
    }
    publishPair(result,count,overlap,status,edge,selectedCount,
                packed,regenerated);
    publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
                p.transformBias,p.geometryBias,p.edgeCacheBias,
                p.shapeCapacity,p.edgeCapacity);
}
