// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

// GuEPA box continuation. Per-pair facet and vertex storage belongs to
// the sparse workgroup, outside the ordinary box SAT/GJK kernel.

struct EpaFacet {
    uint i,j,k;
    float3 normal;
    float distance;
    uint valid,inHeap;
};
struct EpaEdge { uint from,to; };

// Each sparse continuation owns one workgroup. Bounded EPA topology is
// shared storage rather than repeated private-array function arguments.
groupshared GjkSupportPoint epa_vertices[64];
groupshared EpaFacet epa_facets[64];
groupshared EpaEdge epa_boundary[32];

EpaFacet epaFacet(GjkBoxPair pair,uint i,uint j,uint k) {
    EpaFacet result=(EpaFacet)0;
    float3 a=epa_vertices[i].q;
    float3 e0=epa_vertices[j].q-a,e1=epa_vertices[k].q-a;
    float3 normal=cross(e0,e1);
    float norm2=gjkLength2(normal);
    float minArea=1.1920928955078125e-7f;
    if(pair.kindA>=2u || pair.kindB>=2u)
        minArea*=gjkLength2(e0)*gjkLength2(e1);
    if(!(norm2>minArea))return result;
    normal*=1.f/sqrt(norm2);
    result.i=i;result.j=j;result.k=k;
    result.normal=normal;
    result.distance=gjkDot(normal,a);
    result.valid=1u;result.inHeap=1u;
    return result;
}
bool epaInitialize(
    GjkBoxPair pair,inout uint count,out uint facetCount) {
    facetCount=0u;
    if(count==0u || count>4u)return false;
    if(count==1u) {
        GjkSupportPoint next=gjkSupport(pair,float3(1.f,0.f,0.f));
        if(gjkLength2(next.q-epa_vertices[0].q)==0.f)return false;
        epa_vertices[count++]=next;
    }
    if(count==2u) {
        float3 edge=epa_vertices[1].q-epa_vertices[0].q;
        float3 ab=abs(edge);
        float3 axis=float3(1.f,0.f,0.f);
        if(ab.x>ab.y && ab.z>ab.y)
            axis=float3(0.f,1.f,0.f);
        else if(ab.x>ab.z)
            axis=float3(0.f,0.f,1.f);
        float3 perpendicular=cross(axis,edge);
        float sq=gjkLength2(perpendicular);
        if(!(sq>0.f))return false;
        perpendicular*=1.f/sqrt(sq);
        epa_vertices[count++]=gjkSupport(pair,perpendicular);
    }
    if(count==3u) {
        EpaFacet f0=epaFacet(pair,0u,1u,2u);
        EpaFacet f1=epaFacet(pair,1u,0u,2u);
        if(f0.valid==0u || f1.valid==0u)return false;
        epa_facets[facetCount++]=f0;
        epa_facets[facetCount++]=f1;
        return true;
    }
    float3 p0=epa_vertices[0].q;
    if(gjkDot(cross(epa_vertices[1].q-p0,epa_vertices[2].q-p0),
              epa_vertices[3].q-p0)>0.f) {
        GjkSupportPoint swap=epa_vertices[1];
        epa_vertices[1]=epa_vertices[2];
        epa_vertices[2]=swap;
    }
    uint3 faces[4]={
        uint3(0u,1u,2u),uint3(0u,3u,1u),
        uint3(0u,2u,3u),uint3(1u,3u,2u)};
    for(uint i=0u;i<4u;++i) {
        EpaFacet f=epaFacet(pair,faces[i].x,faces[i].y,faces[i].z);
        if(f.valid==0u)return false;
        epa_facets[facetCount++]=f;
    }
    return true;
}

bool epaContact(GjkBoxPair pair,EpaFacet facet,
                out GjkWitness witness) {
    witness=(GjkWitness)0;
    GjkSupportPoint a=epa_vertices[facet.i];
    GjkSupportPoint b=epa_vertices[facet.j];
    GjkSupportPoint c=epa_vertices[facet.k];
    float3 e0=b.q-a.q,e1=c.q-a.q;
    float x=gjkDot(e0,e0),y=gjkDot(e0,e1),z=gjkDot(e1,e1);
    float denominator=x*z-y*y;
    if(!(denominator>1.1920928955078125e-7f*x*z))return false;
    float h=-gjkDot(a.q,e0),k=-gjkDot(a.q,e1);
    float u=(h*z-k*y)/denominator;
    float v=(k*x-h*y)/denominator;
    float w=1.f-u-v;
    float3 pa=(a.a*w+b.a*u)+c.a*v;
    float3 pb=(a.b*w+b.b*u)+c.b*v;
    if(!isfinite(pa.x) || !isfinite(pb.x) ||
       !isfinite(facet.distance))return false;
    float depth=abs(facet.distance);
    witness.normalB=-facet.normal;
    witness.localA=rotateSource(conjugate(pair.relative),
        pa-pair.aInB-witness.normalB*pair.radiusA);
    witness.localB=pb+witness.normalB*pair.radiusB;
    witness.separation=-depth-pair.radiusA-pair.radiusB;
    const float scale=max(
        max(pair.halfA.x,max(pair.halfA.y,pair.halfA.z)),
        max(pair.halfB.x,max(pair.halfB.y,pair.halfB.z)));
    const float tolerance=(pair.kindA>=2u || pair.kindB>=2u)
        ?1.e-3f*scale:1.e-3f;
    return sqrt(gjkLength2(pa-pb))<=depth+tolerance;
}
// One workgroup owns a penetration pair. Facet visibility and closest-facet
// selection run across lanes; topology updates retain deterministic edge order.
groupshared uint epa_vertex_count;
groupshared uint epa_facet_count;
groupshared uint epa_finished;
groupshared uint epa_succeeded;
groupshared uint epa_visible[64];
groupshared float epa_distances[64];
groupshared GjkSupportPoint epa_next_support;
groupshared GjkWitness epa_finished_witness;

// Large hulls use independent 16-lane searches per shape. Each partial
// retains the first feature on a projection tie.
static const uint epaSupportLanes=16u;
static const uint epaSupportThreshold=64u;
groupshared uint epa_support_mask;
groupshared uint4 epa_support_hulls;
groupshared uint epa_support_facet;
groupshared float3 epa_support_direction_a,epa_support_direction_b;
groupshared float epa_support_scores[32];
groupshared uint epa_support_indices[32];

void epaSearchSupport(uint lane) {
    const uint shape=lane/epaSupportLanes;
    if(shape>=2u || (epa_support_mask&(1u<<shape))==0u)return;
    const uint first=shape==0u?epa_support_hulls.x:epa_support_hulls.z;
    const uint count=shape==0u?epa_support_hulls.y:epa_support_hulls.w;
    const float3 direction=shape==0u?epa_support_direction_a:
                                      epa_support_direction_b;
    float best=asfloat(0xff800000u);
    uint index=0xffffffffu;
    for(uint i=lane%epaSupportLanes;i<count;i+=epaSupportLanes) {
        const float3 vertex=asfloat(hullVertices.Load3(
            p.hullBias+(first+i)*12u));
        const float score=gjkDot(vertex,direction);
        if(score>best || (score==best && i<index)) {
            best=score;
            index=i;
        }
    }
    epa_support_scores[lane]=best;
    epa_support_indices[lane]=index;
}

uint epaSelectSupport(uint shape,uint first,float3 direction) {
    // The serial scan starts at feature zero even if its score is NaN.
    const float zero=gjkDot(asfloat(hullVertices.Load3(
        p.hullBias+first*12u)),direction);
    if(isnan(zero))return 0u;
    float best=zero;
    uint index=0u;
    for(uint i=0u;i<epaSupportLanes;++i) {
        const uint slot=shape*epaSupportLanes+i;
        const float score=epa_support_scores[slot];
        const uint feature=epa_support_indices[slot];
        if(score>best || (score==best && feature<index)) {
            best=score;
            index=feature;
        }
    }
    return index;
}

GjkSupportPoint epaCollectSupport(GjkBoxPair pair,float3 direction) {
    GjkSupportPoint support;
    float3 localA;
    if((epa_support_mask&1u)!=0u) {
        support.ai=epaSelectSupport(0u,pair.firstA,epa_support_direction_a);
        localA=gjkVertex(pair.kindA,pair.halfA,pair.firstA,support.ai);
    }else {
        localA=gjkShapeSupport(pair.kindA,pair.halfA,
            rotateSource(conjugate(pair.relative),direction),
            pair.firstA,pair.countA,support.ai);
    }
    if((epa_support_mask&2u)!=0u) {
        support.bi=epaSelectSupport(1u,pair.firstB,epa_support_direction_b);
        support.b=gjkVertex(pair.kindB,pair.halfB,pair.firstB,support.bi);
    }else {
        support.b=gjkShapeSupport(pair.kindB,pair.halfB,-direction,
            pair.firstB,pair.countB,support.bi);
    }
    support.a=pair.aInB+rotateSource(pair.relative,localA);
    support.q=support.a-support.b;
    return support;
}

bool epaBoxContinuation(GjkBoxPair pair,
                        uint simplexAddress,uint simplexCount,
                        bool admitted,uint lane,out GjkWitness witness) {
    witness=(GjkWitness)0;
    if(lane==0u) {
        uint vertices=simplexCount,facets=0u;
        const uint countA=pair.kindA==2u?pair.countA:(pair.kindA==1u?1u:pair.kindA==3u?2u:8u);
        const uint countB=pair.kindB==2u?pair.countB:(pair.kindB==1u?1u:pair.kindB==3u?2u:8u);
        bool valid=admitted && simplexCount>0u && simplexCount<=4u;
        for(uint i=0u;valid && i<simplexCount;++i) {
            const uint2 features=edgeCaches.Load2(simplexAddress+i*8u);
            if(features.x>=countA || features.y>=countB) {
                valid=false;
                break;
            }
            GjkCompactPoint compact;
            compact.q=float3(0.f,0.f,0.f);
            compact.ai=features.x;
            compact.bi=features.y;
            GjkSupportPoint support=gjkRestoreSupport(pair,compact);
            support.q=support.a-support.b;
            epa_vertices[i]=support;
        }
        bool ready=false;
        if(valid)ready=epaInitialize(pair,vertices,facets);
        epa_vertex_count=vertices;
        epa_facet_count=facets;
        epa_finished=ready?0u:1u;
        epa_succeeded=0u;
        epa_support_mask=(pair.kindA==2u && pair.countA>=epaSupportThreshold?1u:0u) |
                         (pair.kindB==2u && pair.countB>=epaSupportThreshold?2u:0u);
        epa_support_hulls=uint4(pair.firstA,pair.countA,pair.firstB,pair.countB);
    }
    GroupMemoryBarrierWithGroupSync();
    float epsilon=0.f;
    if(lane==0u)
        epsilon=0.005f*min(
            min(pair.halfA.x,min(pair.halfA.y,pair.halfA.z)),
            min(pair.halfB.x,min(pair.halfB.y,pair.halfB.z)));
    float upperBound=3.402823466e+38f;
    [loop]
    for(uint iteration=0u;iteration<60u && epa_finished==0u;++iteration) {
        const uint facetCount=epa_facet_count;
        float distance=3.402823466e+38f;
        if(lane<facetCount) {
            const EpaFacet facet=epa_facets[lane];
            if(facet.valid!=0u && facet.inHeap!=0u)
                distance=facet.distance;
        }
        epa_distances[lane]=distance;
        GroupMemoryBarrierWithGroupSync();
        uint closest=0xffffffffu;
        if(lane==0u) {
            float best=3.402823466e+38f;
            for(uint i=0u;i<facetCount;++i)
                if(epa_distances[i]<best) {
                    closest=i;
                    best=epa_distances[i];
                }
            if(epa_support_mask!=0u) {
                epa_support_facet=closest;
                if(closest!=0xffffffffu) {
                    const float3 direction=epa_facets[closest].normal;
                    epa_support_direction_a=rotateSource(
                        conjugate(pair.relative),direction);
                    epa_support_direction_b=-direction;
                }
            }
        }
        if(epa_support_mask!=0u) {
            GroupMemoryBarrierWithGroupSync();
            if(epa_support_facet!=0xffffffffu)
                epaSearchSupport(lane);
            GroupMemoryBarrierWithGroupSync();
        }
        if(lane==0u) {
            if(closest==0xffffffffu) {
                epa_finished=1u;
            }else {
                const EpaFacet selected=epa_facets[closest];
                GjkSupportPoint next;
                if(epa_support_mask!=0u)
                    next=epaCollectSupport(pair,selected.normal);
                else next=gjkSupport(pair,selected.normal);
                const float projection=gjkDot(next.q,selected.normal);
                if(abs(projection-selected.distance)<=epsilon) {
                    epa_succeeded=epaContact(pair,selected,epa_finished_witness)?1u:0u;
                    epa_finished=1u;
                }else if(epa_vertex_count==64u) {
                    epa_finished=1u;
                }else {
                    upperBound=min(upperBound,projection);
                    bool duplicate=false;
                    for(uint i=0u;i<epa_vertex_count;++i)
                        if(epa_vertices[i].ai==next.ai &&
                           epa_vertices[i].bi==next.bi) {
                            duplicate=true;
                            break;
                        }
                    if(duplicate) {
                        epa_succeeded=epaContact(pair,selected,epa_finished_witness)?1u:0u;
                        epa_finished=1u;
                    }else {
                        epa_next_support=next;
                        epa_vertices[epa_vertex_count++]=next;
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if(epa_finished!=0u)break;

        const GjkSupportPoint next=epa_next_support;
        uint visible=0u;
        if(lane<facetCount) {
            const EpaFacet facet=epa_facets[lane];
            visible=(facet.valid!=0u &&
                gjkDot(facet.normal,next.q-epa_vertices[facet.i].q)>=0.f)?1u:0u;
        }
        epa_visible[lane]=visible;
        GroupMemoryBarrierWithGroupSync();
        if(lane==0u) {
            uint boundaryCount=0u;
            for(uint i=0u;i<facetCount;++i) {
                if(epa_visible[i]==0u)continue;
                const EpaFacet f=epa_facets[i];
                epa_facets[i].valid=0u;
                const uint2 edges[3]={
                    uint2(f.i,f.j),uint2(f.j,f.k),uint2(f.k,f.i)};
                for(uint e=0u;e<3u;++e) {
                    int reverse=-1;
                    for(uint j=0u;j<boundaryCount;++j)
                        if(epa_boundary[j].from==edges[e].y &&
                           epa_boundary[j].to==edges[e].x) {
                            reverse=int(j);
                            break;
                        }
                    if(reverse>=0)
                        epa_boundary[reverse]=epa_boundary[--boundaryCount];
                    else if(boundaryCount==32u) {
                        epa_finished=1u;
                        break;
                    }else {
                        EpaEdge entry;
                        entry.from=edges[e].x;
                        entry.to=edges[e].y;
                        epa_boundary[boundaryCount++]=entry;
                    }
                }
                if(epa_finished!=0u)break;
            }
            if(epa_finished==0u) {
                if(boundaryCount==0u) {
                    epa_finished=1u;
                }else {
                    uint slots=64u-facetCount;
                    for(uint i=0u;i<facetCount;++i)
                        if(epa_facets[i].valid==0u)++slots;
                    if(boundaryCount>slots) {
                        epa_finished=1u;
                    }else {
                        const uint newIndex=epa_vertex_count-1u;
                        for(uint i=0u;i<boundaryCount;++i) {
                            const EpaEdge edge=epa_boundary[i];
                            EpaFacet f=epaFacet(pair,edge.from,edge.to,newIndex);
                            if(f.valid==0u) {
                                epa_finished=1u;
                                break;
                            }
                            f.inHeap=f.distance<=upperBound?1u:0u;
                            int slot=-1;
                            for(uint j=0u;j<epa_facet_count;++j)
                                if(epa_facets[j].valid==0u) {
                                    slot=int(j);
                                    break;
                                }
                            if(slot<0)slot=int(epa_facet_count++);
                            epa_facets[slot]=f;
                        }
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0u && epa_succeeded!=0u)
        witness=epa_finished_witness;
    return epa_succeeded!=0u;
}
