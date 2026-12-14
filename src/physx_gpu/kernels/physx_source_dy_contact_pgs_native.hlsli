// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

// Source DySolverConstraintsShared.h contact and friction PGS, executing
// correlated Gu contact runs in source DyConstraintPartition order.
// The source PCM producer already writes contact points in Gu order.
// The high bit selects that resident range; CPU Gu patches retain
// their explicit correlated-order upload.
static const uint sourceDyDirectContactOrder=0x80000000u;
bool sourceDyContactOrderValid(uint order,uint count) {
    const uint begin=order&~sourceDyDirectContactOrder;
    const uint limit=(order&sourceDyDirectContactOrder)!=0u
        ?sourceDyContactLogicalCount():p.orderCount;
    return begin<=limit && count<=limit-begin;
}
uint sourceDyContactOrderPoint(uint order,uint relative) {
    const uint index=(order&~sourceDyDirectContactOrder)+relative;
    return (order&sourceDyDirectContactOrder)!=0u
        ?index:arena.Load(p.orderBias+index*4u);
}
bool contactImpulse(uint a,uint b,
                    float3 n,float3 ja,float3 jb,
                    inout float3 va,inout float3 vb,
                    inout float3 aa,inout float3 ab,
                    float delta,float ma,float mb,uint errorAddress) {
    // Source contact PGS multiplies impulse by inverse mass first.
    precise float da=delta*ma,db=delta*mb;
    precise float3 v0=va+n*da;
    precise float3 v1=vb-n*db;
    precise float3 w0=aa+ja*delta;
    precise float3 w1=ab-jb*delta;
    if(!all(isfinite(v0)) || !all(isfinite(v1)) ||
       !all(isfinite(w0)) || !all(isfinite(w1))) {
        sourceDyTaskErrorOr(errorAddress,16u);
        return false;
    }
    if(a!=invalidBody && ma>0.f) {
        va=v0;
        aa=w0;
    }
    if(b!=invalidBody && mb>0.f) {
        vb=v1;
        ab=w1;
    }
    return true;
}
static const uint sourceDyLocalFrictionRow=0xfffffffeu;
static const uint sourceDyFrictionBasisBytes=24u;
static const uint sourceDyFrictionPayloadBytes=40u;
static const uint sourceDyFrictionAnchorBytes=104u;
static const uint sourceDyFrictionImpulseOffset=36u;
bool sourceDyFrictionStorage(uint4 patch,out uint physical) {
    physical=0u;
    const uint rows=patch.z*2u;
    if(sourceDyDeviceAnchorPublication()) {
        if(patch.z>2u)return false;
        if(rows==0u)return true;
        physical=patch.x;
        if(physical==sourceDyLocalFrictionRow)return true;
        const uint capacity=arena.Load(p.integrationBias+84u);
        const uint bytes=sourceDyFrictionBasisBytes+rows*sourceDyFrictionPayloadBytes;
        return (physical&3u)==0u && physical<=capacity && bytes<=capacity-physical;
    }
    if(patch.x>p.frictionCount || patch.z>2u ||
       rows>p.frictionCount-patch.x || (patch.x&1u)!=0u)return false;
    if(rows==0u)return true;
    if((patch.w&0x02000000u)==0u) {
        physical=(patch.x/2u)*sourceDyFrictionAnchorBytes;
        return true;
    }
    const uint map=sourceDyFrictionMapAddress();
    const uint header=arena.Load(map);
    if(header==0u) {
        physical=sourceDyLocalFrictionRow;
        return true;
    }
    if(header==0xfffffffcu) {
        const uint capacity=arena.Load(map+4u);
        if((patch.x&3u)!=0u)return false;
        physical=(patch.x/4u)*(2u*sourceDyFrictionAnchorBytes-sourceDyFrictionBasisBytes);
        const uint bytes=sourceDyFrictionBasisBytes+rows*sourceDyFrictionPayloadBytes;
        return physical<=capacity && bytes<=capacity-physical;
    }
    if(header==0xfffffffdu) {
        const uint capacity=arena.Load(map+4u);
        const uint anchor=patch.x/2u,bit=anchor&31u;
        const uint block=map+8u+(anchor>>5u)*12u;
        const uint3 rank=arena.Load3(block);
        const uint flag=1u<<bit;
        const bool local=(rank.x&flag)!=0u;
        if(rows==4u) {
            const uint2 next=bit==31u?arena.Load2(block+12u):rank.xy;
            const uint nextFlag=1u<<((bit+1u)&31u);
            if(local!=((next.x&nextFlag)!=0u) ||
               (!local && (next.y&nextFlag)==0u))return false;
        }
        if(local) {
            physical=sourceDyLocalFrictionRow;
            return true;
        }
        if((rank.y&flag)!=0u)return false;
        const uint lower=flag-1u;
        const uint globalBefore=bit-countbits(rank.x&lower);
        const uint sharedBefore=countbits(rank.y&lower);
        physical=rank.z+globalBefore*sourceDyFrictionAnchorBytes-
            sharedBefore*sourceDyFrictionBasisBytes;
        const uint bytes=sourceDyFrictionBasisBytes+rows*sourceDyFrictionPayloadBytes;
        return physical<=capacity && bytes<=capacity-physical;
    }
    const uint capacity=header&0x7fffffffu;
    if((header&0x80000000u)!=0u) {
        const uint prefix=arena.Load(map+4u);
        if(patch.x<prefix) {
            physical=sourceDyLocalFrictionRow;
            return rows<=prefix-patch.x;
        }
        const uint first=patch.x-prefix;
        if(first>capacity || rows>capacity-first)return false;
        physical=(first/2u)*sourceDyFrictionAnchorBytes;
        return true;
    }
    const uint anchor=patch.x/2u,bit=anchor&31u;
    const uint block=map+4u+(anchor>>5u)*8u;
    const uint2 rank=arena.Load2(block);
    const bool local=(rank.x&(1u<<bit))!=0u;
    if(rows==4u) {
        const uint nextMask=bit==31u?arena.Load(block+8u):rank.x;
        const bool nextLocal=(nextMask&(1u<<((bit+1u)&31u)))!=0u;
        if(local!=nextLocal)return false;
    }
    if(local) {
        physical=sourceDyLocalFrictionRow;
        return true;
    }
    const uint before=rank.y+countbits(rank.x&((1u<<bit)-1u));
    if(before>anchor)return false;
    const uint first=(anchor-before)*2u;
    if(first>capacity || rows>capacity-first)return false;
    physical=(first/2u)*sourceDyFrictionAnchorBytes;
    return true;
}
struct SourceDyContactSpan {
    uint4 manager;
    uint sourceBegin,normalBegin,publicationBegin,reportFirst;
    float impulseLimit;
    uint guNormalBase;
    float3 pcmNormal;
    uint4 singlePatch,singleSettings;
    uint singleFrictionBase;
};

bool sourceDyLoadContactSpan(uint4 descriptor,uint errorAddress,
                            out SourceDyContactSpan span) {
    span=(SourceDyContactSpan)0;
    if(descriptor.x>=p.manifoldCount ||
       (descriptor.y!=invalidBody && descriptor.y>=p.bodyCount) ||
       (descriptor.z!=invalidBody && descriptor.z>=p.bodyCount)) {
        sourceDyTaskErrorOr(errorAddress,32u);
        return false;
    }
    const uint managerAddress=p.manifoldBias+descriptor.x*24u;
    span.manager=arena.Load4(managerAddress);
    // Zero-response descriptors carry source endpoint ordinals in the
    // otherwise unused patch offsets. They have no contact rows to read.
    if(span.manager.y==0u)return true;
    if(span.manager.x>=p.patchCount ||
       span.manager.y>p.patchCount-span.manager.x) {
        sourceDyTaskErrorOr(errorAddress,64u);
        return false;
    }
    span.sourceBegin=arena.Load(managerAddress+20u);
    span.normalBegin=span.manager.z;
    const uint prepIndex=arena.Load(managerAddress+16u);
    if(prepIndex>=p.prepCount) {
        sourceDyTaskErrorOr(errorAddress,64u);
        return false;
    }
    const uint pair=sourceDyPrepAddress(prepIndex);
    const uint edge=contactPreps.Load(pair+12u);
    span.reportFirst=sourceDyPatchReportSlot(span.manager.x,edge);
    span.publicationBegin=sourceDyDeviceAdmission()
        ?arena.Load(sourceDyPatchReportAddress(span.reportFirst)+4u):span.sourceBegin;
    if(!sourceDyDeviceAdmission() || span.normalBegin==sourceDyLocalNormalRow)
        span.manager.z=span.sourceBegin;
    const uint4 manager=span.manager;
    const uint logicalCount=sourceDyContactLogicalCount();
    if(manager.x>p.patchCount || manager.y>p.patchCount-manager.x ||
       (dySinglePatchContact && manager.y!=1u) ||
       (dyPointContact && (manager.w>1u ||
        (manager.w!=0u && span.normalBegin!=sourceDyLocalNormalRow))) ||
       manager.z>logicalCount || manager.w>logicalCount-manager.z ||
       span.sourceBegin>logicalCount || manager.w>logicalCount-span.sourceBegin ||
       span.publicationBegin>logicalCount || manager.w>logicalCount-span.publicationBegin ||
       !sourceDyNormalStorageValid(span.normalBegin,manager.w)) {
        sourceDyTaskErrorOr(errorAddress,64u);
        return false;
    }
    const bool pcm=edge!=invalidBody;
    if(pcm) {
        const uint pcmIndex=edge;
        if(pcmIndex>=arena.Load(p.prepBias+36u)) {
            sourceDyTaskErrorOr(errorAddress,64u);
            return false;
        }
        span.pcmNormal=asfloat(pcmContacts.Load3(p.pcmBias+pcmIndex*84u+8u));
    }else {
        const uint cpuOffset=contactPreps.Load(pair+16u);
        if(cpuOffset==invalidBody) {
            sourceDyTaskErrorOr(errorAddress,64u);
            return false;
        }
        span.guNormalBase=sourceDyGuBase()+cpuOffset*28u;
    }
    span.impulseLimit=asfloat(contactMaterials.Load(sourceDyPrepMaterial(pair)+24u));
    // Patch ranges and coefficients are immutable during PGS.
    if(dySinglePatchContact || manager.y==1u) {
        const uint po=p.patchBias+manager.x*32u;
        span.singlePatch=arena.Load4(po);
        span.singleSettings=arena.Load4(po+16u);
        const uint count=span.singlePatch.y,order=span.singleSettings.z;
        if(count>manager.w ||
           !sourceDyContactOrderValid(order,count) ||
           !sourceDyFrictionStorage(span.singlePatch,span.singleFrictionBase) ||
           (dyPointContact && span.singlePatch.z!=0u &&
            span.singleFrictionBase!=sourceDyLocalFrictionRow)) {
            sourceDyTaskErrorOr(errorAddress,128u);
            return false;
        }
        if(count!=manager.w) {
            sourceDyTaskErrorOr(errorAddress,512u);
            return false;
        }
        // The immutable order is checked before the iteration loop.
        if((order&sourceDyDirectContactOrder)!=0u) {
            const uint first=order&~sourceDyDirectContactOrder;
            if(first!=manager.z && count!=0u) {
                sourceDyTaskErrorOr(errorAddress,256u);
                return false;
            }
        }else {
            for(uint i=0u;i<count;++i) {
                const uint pointIndex=sourceDyContactOrderPoint(order,i);
                if(pointIndex<manager.z || pointIndex-manager.z>=manager.w) {
                    sourceDyTaskErrorOr(errorAddress,256u);
                    return false;
                }
            }
        }
    }
    return true;
}

struct SourceDyNormalRow {
    float3 normal,ja,jb;
    float4 coefficients;
    float impulse;
};

struct SourceDyNormalCoefficients {
    float3 ja,jb;
    float4 coefficients;
};
// A single PCM patch shares one normal; impulses remain separately indexed.
struct SourceDyPreparedNormal {
    float3 normal;
    SourceDyNormalCoefficients first;
#if FYZZXYZZY_DY_MULTIPOINT_NORMAL
    SourceDyNormalCoefficients second,third,fourth;
#endif
    uint count;
};
void sourceDyRetainNormalRow(inout SourceDyPreparedNormal prepared,uint index,
                             SourceDyNormalRow row) {
    SourceDyNormalCoefficients coefficients;
    coefficients.ja=row.ja;
    coefficients.jb=row.jb;
    coefficients.coefficients=row.coefficients;
#if FYZZXYZZY_DY_MULTIPOINT_NORMAL
    if(index==0u) {
        prepared.normal=row.normal;
        prepared.first=coefficients;
    }else if(index==1u)prepared.second=coefficients;
    else if(index==2u)prepared.third=coefficients;
    else prepared.fourth=coefficients;
#else
    prepared.normal=row.normal;
    prepared.first=coefficients;
#endif
    prepared.count=max(prepared.count,index+1u);
}
SourceDyNormalRow sourceDyReadRetainedNormal(SourceDyPreparedNormal prepared,
                                             float4 normalImpulses,uint index) {
    SourceDyNormalCoefficients coefficients;
#if FYZZXYZZY_DY_MULTIPOINT_NORMAL
    if(index==0u)coefficients=prepared.first;
    else if(index==1u)coefficients=prepared.second;
    else if(index==2u)coefficients=prepared.third;
    else coefficients=prepared.fourth;
#else
    coefficients=prepared.first;
#endif
    SourceDyNormalRow row;
    row.normal=prepared.normal;
    row.ja=coefficients.ja;
    row.jb=coefficients.jb;
    row.coefficients=coefficients.coefficients;
#if FYZZXYZZY_DY_MULTIPOINT_NORMAL
    row.impulse=sourceDyCachedImpulse(normalImpulses,index);
#else
    row.impulse=normalImpulses.x;
#endif
    return row;
}

struct SourceDyFrictionRow {
    float3 tangent,ja,jb,coefficients;
};
struct SourceDyFrictionCoefficients {
    float3 ja,jb,coefficients;
};
struct SourceDyPreparedFriction {
    float3 tangent0,tangent1;
    SourceDyFrictionCoefficients first,second;
#if FYZZXYZZY_DY_TWO_ANCHOR_LOCAL
    SourceDyFrictionCoefficients third,fourth;
#endif
    bool local;
};
SourceDyFrictionCoefficients sourceDyFrictionCoefficients(SourceDyFrictionRow row) {
    SourceDyFrictionCoefficients result;
    result.ja=row.ja;result.jb=row.jb;result.coefficients=row.coefficients;
    return result;
}
SourceDyFrictionRow sourceDyReadRetainedFriction(SourceDyPreparedFriction prepared,uint index) {
    SourceDyFrictionCoefficients coefficients;
#if FYZZXYZZY_DY_TWO_ANCHOR_LOCAL
    if(index==0u)coefficients=prepared.first;
    else if(index==1u)coefficients=prepared.second;
    else if(index==2u)coefficients=prepared.third;
    else coefficients=prepared.fourth;
#else
    if(index==0u)coefficients=prepared.first;
    else coefficients=prepared.second;
#endif
    SourceDyFrictionRow row;
    row.tangent=(index&1u)==0u?prepared.tangent0:prepared.tangent1;
    row.ja=coefficients.ja;row.jb=coefficients.jb;
    row.coefficients=coefficients.coefficients;
    return row;
}
static const uint sourceDyNormalRowBytes=44u;
static const uint sourceDyNormalImpulseOffset=40u;

SourceDyNormalRow sourceDyLoadNormalRow(uint address,SourceDyContactSpan span,
                                       uint pointIndex) {
    SourceDyNormalRow row;
    row.normal=span.guNormalBase!=0u
        ?asfloat(arena.Load3(span.guNormalBase+(pointIndex-span.manager.z)*28u))
        :span.pcmNormal;
    row.ja=asfloat(arena.Load3(address));
    row.jb=asfloat(arena.Load3(address+12u));
    row.coefficients=asfloat(arena.Load4(address+24u));
    row.impulse=dyWideInitial?0.0f:
        asfloat(arena.Load(address+sourceDyNormalImpulseOffset));
    return row;
}

bool solveContactRows(uint4 descriptor,SourceDyContactSpan span,
                      uint errorAddress,bool biased,
                      bool frictionEnabled,bool finalPass,
                      inout SourceDySolverPair state,
                      bool retainNormal,SourceDyPreparedNormal retainedNormal,
                      inout float4 normalImpulses,bool cacheFriction,inout float4 impulses,
                      SourceDyPreparedFriction preparedFriction) {
    const uint4 manager=span.manager;
    if(manager.y==0u)return true;
    const uint publicationBegin=span.publicationBegin;
    const bool singlePatch=dySinglePatchContact || manager.y==1u;
    const uint a=descriptor.y,b=descriptor.z;
    const float ma=state.ma,mb=state.mb;
    float3 va=state.va,vb=state.vb;
    float3 aa=state.aa,ab=state.ab;
    uint contactCursor=0u;
#if FYZZXYZZY_DY_STAGE == 10 || FYZZXYZZY_DY_STAGE == 11 || FYZZXYZZY_DY_STAGE == 12 || FYZZXYZZY_DY_STAGE == 13 || FYZZXYZZY_DY_STAGE == 14
    [unroll]
#endif
    for(uint patchOrdinal=0u;patchOrdinal<(dySinglePatchContact?1u:manager.y);
        ++patchOrdinal) {
        const uint patchIndex=manager.x+patchOrdinal;
        uint po=p.patchBias+patchIndex*32u;
        uint4 patch,settings;
        uint frictionBase;
        if(singlePatch) {
            patch=span.singlePatch;
            settings=span.singleSettings;
            frictionBase=span.singleFrictionBase;
        } else {
            patch=arena.Load4(po);
            settings=arena.Load4(po+16u);
            if(!sourceDyFrictionStorage(patch,frictionBase) ||
               contactCursor>manager.w || patch.y>manager.w-contactCursor ||
               !sourceDyContactOrderValid(settings.z,patch.y)) {
                sourceDyTaskErrorOr(errorAddress,128u);
                return false;
            }
            if(patch.z!=0u && frictionBase==sourceDyLocalFrictionRow) {
                sourceDyTaskErrorOr(errorAddress,128u);
                return false;
            }
        }
        precise float normalImpulse=0.0;
#if FYZZXYZZY_DY_STAGE == 12 || FYZZXYZZY_DY_STAGE == 13
        if(patch.y!=0u) {
            const uint i=0u;
#else
        for(uint i=0;i<patch.y;++i) {
#endif
            const uint pointIndex=dyPointContact || (singlePatch && manager.w==1u)
                ?manager.z:sourceDyContactOrderPoint(settings.z,i);
            if(!singlePatch && (pointIndex<manager.z ||
                pointIndex-manager.z>=manager.w)) {
                sourceDyTaskErrorOr(errorAddress,256u);
                return false;
            }
            uint co=dyPointContact || span.normalBegin==sourceDyLocalNormalRow?0u:
                p.contactBias+(span.normalBegin+pointIndex-manager.z)*sourceDyNormalRowBytes;
            SourceDyNormalRow row;
            if(dyPointContact || retainNormal)row=sourceDyReadRetainedNormal(retainedNormal,normalImpulses,i);
            else row=sourceDyLoadNormalRow(co,span,pointIndex);
            const float3 n=row.normal,ja=row.ja,jb=row.jb;
            precise float normalVelocity=
                sourceDyDot3(n,va)-sourceDyDot3(n,vb)+
                sourceDyDot3(aa,ja)-sourceDyDot3(ab,jb);
            const float4 coefficients=row.coefficients;
            const float oldForce=row.impulse;
            float error=biased?coefficients.z:coefficients.w;
            precise float proposed=-normalVelocity*coefficients.x+error;
            if(!isfinite(proposed) || !isfinite(oldForce)) {
                sourceDyTaskErrorOr(errorAddress,1024u);
                return false;
            }
            precise float candidate=max(proposed,-oldForce);
            precise float nextForce=min(span.impulseLimit,
                coefficients.y*oldForce+candidate);
            if(!isfinite(nextForce)) {
                sourceDyTaskErrorOr(errorAddress,1024u);
                return false;
            }
            if(!contactImpulse(a,b,n,ja,jb,
                               va,vb,aa,ab,nextForce-oldForce,
                               ma,mb,errorAddress))return false;
            if(dyPointContact || retainNormal) {
#if FYZZXYZZY_DY_MULTIPOINT_NORMAL
                sourceDySetCachedImpulse(normalImpulses,i,nextForce);
#else
                normalImpulses.x=nextForce;
#endif
            }
            if(finalPass)
                arena.Store(p.writebackBias+p.resultContactOffset+
                    (publicationBegin+(pointIndex-manager.z))*4u,asuint(nextForce));
            else if(!dyPointContact && !retainNormal)
                arena.Store(co+sourceDyNormalImpulseOffset,asuint(nextForce));
            normalImpulse+=nextForce;
        }
        if(!singlePatch)contactCursor+=patch.y;
        if(!frictionEnabled || patch.z==0u)continue;
        float coeff=patch.z==2u?0.5:1.0;
        precise float maxStatic=asfloat(settings.x)*coeff*normalImpulse;
        precise float maxDynamic=asfloat(settings.y)*coeff*normalImpulse;
        bool broken=false;
        const bool publishAnchors=finalPass &&
            (p.launchControl&0x20000000u)!=0u;
        const uint anchorBegin=publishAnchors
            ?sourceDyAnchorPublicationBegin(span.reportFirst+patchOrdinal,patch.x/2u):0u;
        precise float3 firstImpulse=0.0f;
        const bool localFriction=dyPointContact || frictionBase==sourceDyLocalFrictionRow;
        const uint frictionAddress=localFriction?0u:p.frictionBias+frictionBase;
        float3 basis0=0.0f,basis1=0.0f;
        if(!localFriction) {
            basis0=asfloat(arena.Load3(frictionAddress));
            basis1=asfloat(arena.Load3(frictionAddress+12u));
        }
        const uint rows=patch.z*2u;
        for(uint rowIndex=0u;rowIndex<rows;++rowIndex) {
            const uint k=patch.x+rowIndex;
            const uint fo=localFriction?0u:frictionAddress+
                sourceDyFrictionBasisBytes+rowIndex*sourceDyFrictionPayloadBytes;
            float3 n,ja,jb,coefficients;
            if(localFriction) {
                const SourceDyFrictionRow row=sourceDyReadRetainedFriction(
                    preparedFriction,rowIndex);
                n=row.tangent;ja=row.ja;jb=row.jb;coefficients=row.coefficients;
            }else {
                n=(rowIndex&1u)==0u?basis0:basis1;
                ja=asfloat(arena.Load3(fo));
                jb=asfloat(arena.Load3(fo+12u));
                coefficients=asfloat(arena.Load3(fo+24u));
            }
            precise float tangentDelta=
                sourceDyDot3(n,va)-sourceDyDot3(n,vb)+
                sourceDyDot3(aa,ja)-sourceDyDot3(ab,jb);
            float oldForce;
            if(dyPointContact || cacheFriction)oldForce=sourceDyCachedImpulse(impulses,rowIndex);
            else oldForce=dyWideInitial?0.0f:
                asfloat(arena.Load(fo+sourceDyFrictionImpulseOffset));
            float bias=biased?coefficients.y:0.0;
            precise float candidate=oldForce+
                (coefficients.z-bias-tangentDelta)*coefficients.x;
            if(!isfinite(candidate) || !isfinite(maxStatic) ||
               !isfinite(maxDynamic)) {
                sourceDyTaskErrorOr(errorAddress,2048u);
                return false;
            }
            bool saturated=abs(candidate)>maxStatic;
            // Source signed FMin/FMax also handles negative compliant bounds.
            precise float nextForce=saturated
                ? min(maxDynamic,max(-maxDynamic,candidate)):candidate;
            if(!isfinite(nextForce)) {
                sourceDyTaskErrorOr(errorAddress,2048u);
                return false;
            }
            if(!contactImpulse(a,b,n,ja,jb,
                               va,vb,aa,ab,nextForce-oldForce,
                               ma,mb,errorAddress))return false;
            if(dyPointContact || cacheFriction)sourceDySetCachedImpulse(impulses,rowIndex,nextForce);
            else if(!finalPass)
                arena.Store(fo+sourceDyFrictionImpulseOffset,asuint(nextForce));
            broken=broken||saturated;
            if(publishAnchors) {
                // Consecutive tangent rows form one world-space anchor.
                precise float3 tangentImpulse=n*nextForce;
                if((rowIndex&1u)==0u) {
                    firstImpulse=tangentImpulse;
                } else {
                    precise float3 impulse=firstImpulse+tangentImpulse;
                    if(!all(isfinite(impulse))) {
                        sourceDyTaskErrorOr(errorAddress,2048u);
                        return false;
                    }
                    arena.Store3(p.writebackBias+p.resultFrictionOffset+
                        (anchorBegin+rowIndex/2u)*24u,asuint(impulse));
                }
            } else if(finalPass) {
                const uint target=p.writebackBias+p.resultFrictionOffset+k*16u;
                arena.Store3(target,asuint(n));
                arena.Store(target+12u,asuint(nextForce));
            }
        }
        if(finalPass) {
            bool gpuGrowth=(patch.w&0x80000000u)!=0u;
            arena.Store(po+12u,broken?1u:0u);
            uint reportAddress=sourceDyPatchReportAddress(span.reportFirst+patchOrdinal);
            uint report=(gpuGrowth ||
                sourceDyDeviceAdmission())
                ?arena.Load(reportAddress):0u;
            arena.Store(reportAddress,(report&~1u)|(broken?1u:0u));
            if(gpuGrowth && broken) {
                const uint prep=arena.Load(p.manifoldBias+descriptor.x*24u+16u);
                const uint edge=contactPreps.Load(sourceDyPrepAddress(prep)+12u);
                const uint history=sourceDyHistoryAddress(edge);
                frictionHistory.Store(history,
                    frictionHistory.Load(history)|sourceDyHistoryBroken);
            }
        }
    }
    if(!singlePatch && contactCursor!=manager.w) {
        sourceDyTaskErrorOr(errorAddress,512u);
        return false;
    }
    state.va=va;
    state.vb=vb;
    state.aa=aa;
    state.ab=ab;
    return true;
}

bool solveContactRows(uint4 descriptor,SourceDyContactSpan span,
                      uint errorAddress,bool biased,
                      bool frictionEnabled,bool finalPass,
                      inout SourceDySolverPair state) {
    if(span.manager.w!=0u && span.normalBegin==sourceDyLocalNormalRow) {
        sourceDyTaskErrorOr(errorAddress,256u);
        return false;
    }
    if(span.manager.y==1u && span.singlePatch.z!=0u &&
       span.singleFrictionBase==sourceDyLocalFrictionRow) {
        sourceDyTaskErrorOr(errorAddress,128u);
        return false;
    }
    SourceDyPreparedNormal unused=(SourceDyPreparedNormal)0;
    float4 impulses=0.0f,normalImpulses=0.0f;
    return solveContactRows(descriptor,span,errorAddress,biased,
                            frictionEnabled,finalPass,state,false,unused,normalImpulses,false,impulses,
                            (SourceDyPreparedFriction)0);
}

float3 prepSlop(float3 value,float slop) {
    return float3(abs(value.x)<slop?0.0f:value.x,
                  abs(value.y)<slop?0.0f:value.y,
                  abs(value.z)<slop?0.0f:value.z);
}
// Packed body references distinguish inline standalone data (00),
// integrated solver rows (01), and actor-local relative offsets (11).
bool prepBodyPose(uint source,out float3 position,out float4 orientation) {
    position=0.0f;orientation=0.0f;
    const uint tag=source&3u;
    [branch]
    if(source==invalidBody || tag==2u)return false;
    [branch]
    if(tag==3u) {
        const uint local=arena.Load(p.integrationBias+48u)+(source&~3u);
        const float3 actorPosition=asfloat(
            scActorLocals.Load3(local+116u));
        const float4 actorAxes=asfloat(
            scActorLocals.Load4(local+128u));
        const float3 massLocal=asfloat(scActorLocals.Load3(local));
        const float4 massAxes=asfloat(scActorLocals.Load4(local+12u));
        position=actorPosition+sourceRigidRotate(actorAxes,massLocal);
        orientation=sourceRigidMultiply(actorAxes,massAxes);
    } else if(tag==0u) {
        const uint base=p.prepBias+source;
        position=asfloat(arena.Load3(base));
        orientation=asfloat(arena.Load4(base+80u));
    } else {
        const uint ordinal=source>>2u;
        [branch]
        if(ordinal>=p.bodyCount)return false;
        const uint input=sourceDyIntegrationRecord(ordinal);
        const uint flags=integrationRecords.Load(input+4u);
        const uint local=sourceDyIntegrationLocal(input);
        if((flags&1u)==0u || local==invalidBody)return false;
        return sourceDyMassPose(input,flags,local,position,orientation);
    }
    return all(isfinite(position)) && all(isfinite(orientation));
}
struct SourceDyContactBody {
    float3 position,velocity,angular;
    float4 orientation;
    float mass;
    float3 inertia0,inertia1,inertia2;
    bool immovable;
};
bool sourceDyLoadContactBody(uint source,SourceDyLaneBodies owned,bool poseReady,
                             inout SourceDyContactBody body) {
    const uint tag=source&3u;
    [branch]
    if(source==invalidBody || tag==2u)return false;
    body.immovable=tag==3u;
    [branch]
    if(tag==1u) {
        const uint ordinal=source>>2u;
        [branch]
        if(ordinal>=p.bodyCount)return false;
        const uint input=sourceDyIntegrationRecord(ordinal);
        const uint flags=integrationRecords.Load(input+4u);
        const uint local=sourceDyIntegrationLocal(input);
        if((flags&1u)==0u || local==invalidBody)return false;
        if(!poseReady && !sourceDyMassPose(input,flags,local,body.position,body.orientation))
            return false;
        sourceDyPreparedVelocity(ordinal,input,flags,local,owned,body.velocity,body.angular);
        [branch]
        if(sourceDyLocalBodies())
            body.mass=asfloat(scActorLocals.Load(local+28u));
        else
            body.mass=asfloat(arena.Load(p.bodyBias+ordinal*52u+48u));
        const SourceDyWorldInertia inertia=sourceDyReadWorldInertia(ordinal,owned);
        body.inertia0=inertia.c0;
        body.inertia1=inertia.c1;
        body.inertia2=inertia.c2;
    }else if(body.immovable) {
        if(!poseReady && !prepBodyPose(source,body.position,body.orientation))return false;
        const uint local=arena.Load(p.integrationBias+48u)+(source&~3u);
        body.velocity=asfloat(scActorLocals.Load3(local+64u));
        body.angular=asfloat(scActorLocals.Load3(local+76u));
        body.mass=0.0f;
        body.inertia0=0.0f;
        body.inertia1=0.0f;
        body.inertia2=0.0f;
    }else {
        if(!poseReady && !prepBodyPose(source,body.position,body.orientation))return false;
        const uint base=p.prepBias+source;
        body.velocity=asfloat(arena.Load3(base+12u));
        body.angular=asfloat(arena.Load3(base+24u));
        body.mass=asfloat(arena.Load(base+72u));
        body.inertia0=asfloat(arena.Load3(base+36u));
        body.inertia1=asfloat(arena.Load3(base+48u));
        body.inertia2=asfloat(arena.Load3(base+60u));
    }
    return all(isfinite(body.inertia0)) && all(isfinite(body.inertia1)) &&
        all(isfinite(body.inertia2));
}
float3 sourceDyContactInertia(SourceDyContactBody body,float3 v) {
    if(body.immovable)return 0.0f;
    return body.inertia0*v.x+body.inertia1*v.y+body.inertia2*v.z;
}
struct SourceDyContactFrame {
    SourceDyContactBody a,b;
    float restDistance,slop,restitution,damping,maxPenBias;
    float invDt,seconds,rigidBias,bounceThreshold;
    bool acceleration;
    uint geometryBase;
    bool pcmGeometry;
    float3 pcmNormal;
};
bool sourceDyEnsurePatchPose(uint source,uint bit,inout uint poseMask,
                             inout SourceDyContactBody body) {
    if((poseMask&bit)!=0u)return true;
    if(!prepBodyPose(source,body.position,body.orientation))return false;
    poseMask|=bit;
    return true;
}
bool sourceDyEnsureContactFrame(uint pair,uint2 refs,uint contactCount,uint errorAddress,
                                SourceDyLaneBodies owned,
                                inout SourceDyContactFrame frame,inout bool ready,
                                inout uint poseMask) {
    if(ready)return true;
    if(!sourceDyLoadContactBody(refs.x,owned,(poseMask&1u)!=0u,frame.a) ||
       !sourceDyLoadContactBody(refs.y,owned,(poseMask&2u)!=0u,frame.b)) {
        sourceDyTaskErrorOr(errorAddress,524288u);
        return false;
    }
    const uint material=sourceDyPrepMaterial(pair);
    const float4 coefficients=asfloat(contactMaterials.Load4(material));
    poseMask=3u;
    const uint2 settings=contactMaterials.Load2(material+16u);
    const float4 timing=asfloat(arena.Load4(p.prepBias));
    frame.restDistance=coefficients.x;
    frame.slop=coefficients.y;
    frame.restitution=coefficients.z;
    frame.damping=coefficients.w;
    frame.maxPenBias=asfloat(settings.x);
    frame.acceleration=settings.y!=0u;
    frame.invDt=timing.x;
    frame.seconds=timing.y;
    frame.rigidBias=timing.z;
    frame.bounceThreshold=timing.w;
    frame.pcmGeometry=contactPreps.Load(pair+12u)!=invalidBody;
    if(frame.pcmGeometry) {
        const uint pcmIndex=contactPreps.Load(pair+12u);
        if(pcmIndex>=arena.Load(p.prepBias+36u)) {
            sourceDyTaskErrorOr(errorAddress,65536u);
            return false;
        }
        const uint source=p.pcmBias+pcmIndex*84u;
        const uint packed=pcmContacts.Load(source+4u);
        if(contactCount>4u ||
           pcmContacts.Load(source)!=contactPreps.Load(pair+12u) ||
           ((packed>>3u)&7u)!=0u ||
           contactCount!=((packed>>10u)&7u)) {
            sourceDyTaskErrorOr(errorAddress,65536u);
            return false;
        }
        frame.geometryBase=source+20u;
        frame.pcmNormal=asfloat(pcmContacts.Load3(source+8u));
    }else {
        const uint cpuOffset=contactPreps.Load(pair+16u);
        if(cpuOffset==invalidBody) {
            sourceDyTaskErrorOr(errorAddress,131072u);
            return false;
        }
        frame.geometryBase=sourceDyGuBase()+cpuOffset*28u;
    }
    ready=true;
    return true;
}
// Each preparation owner resolves the manager's geometry once.
bool sourceDyContactGeometry(uint index,uint contactBegin,uint contactCount,
                             SourceDyContactFrame frame,uint errorAddress,
                             out float3 n,out float3 pos,out float separation) {
    n=0.0f;pos=0.0f;separation=0.0f;
    if(index>=sourceDyContactLogicalCount()) {
        sourceDyTaskErrorOr(errorAddress,0x08000000u);
        return false;
    }
    const uint local=index-contactBegin;
    if(index<contactBegin || local>=contactCount) {
        sourceDyTaskErrorOr(errorAddress,frame.pcmGeometry?65536u:131072u);
        return false;
    }
    if(frame.pcmGeometry) {
        n=frame.pcmNormal;
        const float4 pointData=asfloat(pcmContacts.Load4(frame.geometryBase+local*16u));
        pos=pointData.xyz;
        separation=pointData.w;
    }else {
        const uint raw=frame.geometryBase+local*28u;
        n=asfloat(arena.Load3(raw));
        const float4 pointData=asfloat(arena.Load4(raw+12u));
        pos=pointData.xyz;
        separation=pointData.w;
    }
    return true;
}
void prepareContactRow(uint index,uint contactBegin,
                       uint contactCount,uint normalBegin,
                       SourceDyContactFrame frame,uint errorAddress,
                       bool retainNormal,uint retainedIndex,
                       inout SourceDyPreparedNormal prepared) {
    float3 n,pos;
    float separation;
    if(!sourceDyContactGeometry(index,contactBegin,contactCount,frame,
                                errorAddress,n,pos,separation))return;
    float3 w0=frame.a.angular,w1=frame.b.angular;
    float3 r0=cross(pos-frame.a.position,n);
    float3 r1=cross(pos-frame.b.position,n);
    float linearRel=sourceDyDot3(n,frame.a.velocity-frame.b.velocity);
    float pairSlop=frame.slop;
    if(pairSlop>0.0f) {
        float angularRel=sourceDyDot3(r0,w0)-sourceDyDot3(r1,w1);
        float ratio=linearRel==0.0f
            ? 3.402823466e+38f : angularRel/linearRel;
        float slop=pairSlop*max(ratio,1.0f);
        r0=prepSlop(r0,slop);
        r1=prepSlop(r1,slop);
    }
    float3 ja=sourceDyContactInertia(frame.a,r0);
    float3 jb=sourceDyContactInertia(frame.b,r1);
    float angularRel=sourceDyDot3(r0,w0)-sourceDyDot3(r1,w1);
    float vrel=linearRel+angularRel;
    precise float response=(frame.a.mass+sourceDyDot3(ja,ja))+
        (frame.b.mass+sourceDyDot3(jb,jb));
    precise float multiplier=response>0.0?1.0/response:0.0;
    float restDistance=frame.restDistance;
    float restitution=frame.restitution;
    float damping=frame.damping;
    float maxPenBias=frame.maxPenBias;
    float invDt=frame.invDt;
    float seconds=frame.seconds;
    float rigidBias=frame.rigidBias;
    float bounceThreshold=frame.bounceThreshold;
    bool acceleration=frame.acceleration;
    float penetration=separation-restDistance;
    float penetrationInvDt=penetration*invDt;
    bool separated=penetration>=0.0f;
    bool closing=-vrel>penetrationInvDt;
    bool bouncing=restitution>0.0f &&
        bounceThreshold>vrel && closing;
    float targetVelocity=bouncing?-vrel*restitution:0.0f;
    float target=(targetVelocity-vrel);
    float impulseMultiplier=1.0;
    precise float biasedError,unbiasedError;
    if(restitution<0.0f) {
        float enabledDamping=separated&&!closing?0.0f:damping;
        float nrdt=seconds*restitution;
        float aCoeff=seconds*
            (enabledDamping-nrdt);
        float massFactor=acceleration?multiplier:1.0;
        float x=1.0/(1.0+aCoeff*(acceleration?1.0:response));
        float bias=x*(-nrdt*penetration*massFactor);
        multiplier=x*aCoeff*massFactor;
        impulseMultiplier=1.0-x;
        biasedError=target*multiplier-bias;
        unbiasedError=biasedError;
    } else {
        float penetrationScaled=separated?penetrationInvDt:
            penetration*(invDt*rigidBias);
        float scaledBias=bouncing?0.0:
            multiplier*max(maxPenBias,penetrationScaled);
        biasedError=target*multiplier-scaledBias;
        unbiasedError=target*multiplier-
            (bouncing?0.0:max(scaledBias,0.0));
    }
    if(!isfinite(response) || !isfinite(multiplier) ||
       !isfinite(impulseMultiplier) ||
       !isfinite(biasedError) || !isfinite(unbiasedError) ||
       !all(isfinite(ja)) || !all(isfinite(jb))) {
        sourceDyTaskErrorOr(errorAddress,8192u);
        return;
    }
    const float4 coefficients=float4(multiplier,impulseMultiplier,
                                      biasedError,unbiasedError);
    if(dyPointContact || retainNormal) {
        SourceDyNormalRow row;
        row.normal=n;row.ja=ja;row.jb=jb;
        row.coefficients=coefficients;row.impulse=0.0f;
        sourceDyRetainNormalRow(prepared,retainedIndex,row);
    }else {
        if(normalBegin==sourceDyLocalNormalRow) {
            sourceDyTaskErrorOr(errorAddress,8192u);
            return;
        }
        const uint co=p.contactBias+(normalBegin+index-contactBegin)*sourceDyNormalRowBytes;
        arena.Store3(co,asuint(ja));
        arena.Store3(co+12u,asuint(jb));
        arena.Store4(co+24u,asuint(coefficients));
        if(!dyWideInitial)arena.Store(co+sourceDyNormalImpulseOffset,0u);
    }
}

SourceDyFrictionRow prepareFrictionRow(uint address,float3 tangent,float3 r0,float3 r1,
                        float3 error,SourceDyContactBody a,SourceDyContactBody b,
                        float slop,float invDt,float rigidBias,uint errorAddress,
                        bool retain) {
    SourceDyFrictionRow row=(SourceDyFrictionRow)0;
    float3 ax0=prepSlop(cross(r0,tangent),slop);
    float3 ax1=prepSlop(cross(r1,tangent),slop);
    float3 ja=sourceDyContactInertia(a,ax0);
    float3 jb=sourceDyContactInertia(b,ax1);
    precise float response=(a.mass+sourceDyDot3(ja,ja))+(b.mass+sourceDyDot3(jb,jb));
    precise float velocityMultiplier=response>0.0
        ? rigidBias/response:0.0;
    precise float bias=(sourceDyDot3(tangent,error)*invDt);
    float3 relative=a.velocity-b.velocity;
    precise float targetVelocity=(-(sourceDyDot3(tangent,relative)+
        sourceDyDot3(ax0,a.angular)-sourceDyDot3(ax1,b.angular)));
    if(!isfinite(response) || !isfinite(velocityMultiplier) ||
       !isfinite(bias) ||
       !isfinite(targetVelocity) || !all(isfinite(ja)) ||
       !all(isfinite(jb))) {
        sourceDyTaskErrorOr(errorAddress,32768u);
        return row;
    }
    row.tangent=tangent;row.ja=ja;row.jb=jb;
    row.coefficients=float3(velocityMultiplier,bias,targetVelocity);
    if(!dyPointContact && !retain) {
        arena.Store3(address,asuint(row.ja));
        arena.Store3(address+12u,asuint(row.jb));
        arena.Store4(address+24u,asuint(float4(row.coefficients,0.0f)));
    }
    return row;
}

// Each PCM edge owns its persistent friction history. This pass correlates
// its anchors against the current witnesses before preparing tangent rows.
// Source output: broken bit 0, resulting count bits 1-2, and changed
// Gu contact indices (+1) in bits 3-5 and 6-8. Zero means retained.
void growPcmFrictionAnchors(uint patchIndex,uint pairIndex,uint2 refs,
                            uint errorAddress,inout SourceDyContactFrame frame,
                            inout uint poseMask) {
    uint po=p.patchBias+patchIndex*32u;
    uint4 patch=arena.Load4(po);
    uint pair=sourceDyPrepAddress(pairIndex);
    uint pcmIndex=contactPreps.Load(pair+12u);
    const bool singleAnchor=(patch.w&0x08000000u)!=0u;
    const bool residentHistory=(patch.w&sourceDyPcmResidentHistory)!=0u;
    const bool probeHistory=(patch.w&sourceDyPcmProbeHistory)!=0u;
    const uint capacity=singleAnchor?1u:2u;
    if(contactPreps.Load(pair+12u)==invalidBody || pcmIndex>=arena.Load(p.prepBias+36u) ||
       (probeHistory && !residentHistory) || patch.y>4u || patch.z>capacity ||
       (residentHistory && (patch.z!=0u || (patch.w&0x78000000u)!=0u)) ||
       (singleAnchor && (patch.y>1u || patch.z!=0u ||
                         (patch.w&0x30000000u)!=0u)) ||
       (!sourceDyDeviceAnchorPublication() && ((patch.x&1u)!=0u ||
        patch.x>p.frictionCount || capacity*2u>p.frictionCount-patch.x))) {
        sourceDyTaskErrorOr(errorAddress,262144u);
        return;
    }
    uint stream=p.pcmBias+pcmIndex*84u;
    uint packed=pcmContacts.Load(stream+4u);
    if(((packed>>3u)&7u)!=0u || ((packed>>10u)&7u)!=patch.y ||
       pcmContacts.Load(stream)!=contactPreps.Load(pair+12u)) {
        sourceDyTaskErrorOr(errorAddress,262144u);
        return;
    }
    const uint body0=refs.x;
    const uint body1=refs.y;
    // The edge record supplies both correlation and tangent preparation.
    const uint edge=contactPreps.Load(pair+12u);
    const uint history=sourceDyHistoryAddress(edge);
    // A reserved contact manager can resolve to no physical touch.
    // Discard its previous anchors before any friction-row preparation.
    if(patch.y==0u) {
        frictionHistory.Store2(history,sourceDyHistoryState(0u));
        arena.Store(po+8u,0u);
        const uint report=sourceDyPatchReportAddress(sourceDyPatchReportSlot(patchIndex,edge));
        arena.Store(report,arena.Load(report)&
            (sourceDyPcmExtentValid|(7u<<sourceDyPcmExtentShift)|sourceDyPcmCompacted));
        return;
    }
    // The source PCM manager has one contiguous correlated contact run.
    // Reuse this resident geometry for both source patch extent and
    // anchor selection, rather than uploading the host-computed diagonal.
    float3 lower=asfloat(pcmContacts.Load3(stream+20u));
    float3 upper=lower;
    [loop]
    for(uint j=1u;j<patch.y;++j) {
        const float3 position=asfloat(pcmContacts.Load3(stream+20u+j*16u));
        lower=min(lower,position);
        upper=max(upper,position);
    }
    const float3 extent=upper-lower;
    precise float diagonal=(extent.x*extent.x+extent.y*extent.y)+
        extent.z*extent.z;
    uint count=patch.z;
    uint retainedOrdinal=0u;
    const float3 current=asfloat(pcmContacts.Load3(stream+8u));
    bool normalOwned=false;
    bool normalChanged=false;
    bool residentAccepted=false;
    if(residentHistory) {
        const uint previous=sourceDyPreviousHistoryAddress(edge);
        const uint2 state=frictionHistory.Load2(previous);
        const uint2 epoch=uint2(state.y,state.x>>3u);
        const bool currentEpoch=all(epoch==sourceDyCompletedHistoryEpoch()) &&
            any(epoch!=0u);
        const bool available=currentEpoch &&
            (!probeHistory || ((packed>>13u)&3u)==2u);
        if((!available && !probeHistory) ||
           (available && (state.x&sourceDyHistoryCountMask)>capacity)) {
            sourceDyTaskErrorOr(errorAddress,262144u);
            return;
        }
        if(available) {
            count=state.x&sourceDyHistoryCountMask;
            if((state.x&sourceDyHistoryBroken)!=0u || count==0u) {
                normalChanged=true;
                count=0u;
            } else {
                if(!sourceDyEnsurePatchPose(body0,1u,poseMask,frame.a) ||
                   !sourceDyEnsurePatchPose(body1,2u,poseMask,frame.b)) {
                    sourceDyTaskErrorOr(errorAddress,262144u);
                    return;
                }
                const float4 qa=frame.a.orientation,qb=frame.b.orientation;
                const float4 invA=float4(-qa.xyz,qa.w);
                const float3 localA=asfloat(frictionHistory.Load3(previous+56u));
                const float3 localB=asfloat(frictionHistory.Load3(previous+68u));
                const float3 worldA=sourceRigidRotate(qa,localA);
                const float3 worldB=sourceRigidRotate(qb,localB);
                const float3 normalBInA=sourceRigidRotate(invA,worldB);
                if(!all(isfinite(localA)) || !all(isfinite(normalBInA)) ||
                   !all(isfinite(worldA)) || !all(isfinite(current))) {
                    sourceDyTaskErrorOr(errorAddress,262144u);
                    return;
                }
                bool valid=sourceDyDot3(localA,normalBInA)>0.999f &&
                           sourceDyDot3(worldA,current)>=0.999f;
                [loop]
                for(uint k=0u;k<count && valid;++k) {
                    const float3 a=asfloat(frictionHistory.Load3(previous+8u+k*24u));
                    const float3 b=asfloat(frictionHistory.Load3(previous+20u+k*24u));
                    const float3 world=sourceRigidRotate(qb,b)+frame.b.position;
                    const float3 inA=sourceRigidRotate(invA,world-frame.a.position);
                    const float separation=sourceDyDot3(a-inA,localA);
                    if(!isfinite(separation)) {
                        sourceDyTaskErrorOr(errorAddress,262144u);
                        return;
                    }
                    valid=abs(separation)<0.025f;
                    if(valid) {
                        frictionHistory.Store3(history+8u+k*24u,asuint(a));
                        frictionHistory.Store3(history+20u+k*24u,asuint(b));
                    }
                }
                if(valid) {
                    frictionHistory.Store(history,count);
                    frictionHistory.Store3(history+56u,asuint(localA));
                    frictionHistory.Store3(history+68u,asuint(localB));
                }
                normalOwned=valid;
                residentAccepted=valid;
                normalChanged=!valid;
                if(!valid)count=0u;
            }
        }
    }
    // Host-owned history imports retain their source order. The selected
    // record becomes the resident edge history, including both local normals.
    if((patch.w&0x10000000u)!=0u) {
        const uint candidates=(patch.w>>8u)&63u;
        const uint first=arena.Load(po+28u);
        const uint2 imported=arena.Load2(p.prepBias+48u);
        if(candidates==0u || candidates>32u || first>imported.y ||
           candidates>imported.y-first ||
           !sourceDyEnsurePatchPose(body0,1u,poseMask,frame.a)) {
            sourceDyTaskErrorOr(errorAddress,262144u);
            return;
        }
        if(!all(isfinite(current))) {
            sourceDyTaskErrorOr(errorAddress,262144u);
            return;
        }
        [loop]
        for(uint j=0u;j<candidates;++j) {
            const uint src=imported.x+(first+j)*80u;
            const float3 local=asfloat(retainedSources.Load3(src));
            const float3 localB=asfloat(retainedSources.Load3(src+68u));
            const float3 previous=sourceRigidRotate(frame.a.orientation,local);
            if(!all(isfinite(previous)) || !all(isfinite(localB))) {
                sourceDyTaskErrorOr(errorAddress,262144u);
                return;
            }
            if(sourceDyDot3(previous,current)<0.999f)continue;
            const uint ordinal=retainedSources.Load(src+12u);
            const uint anchors=retainedSources.Load(src+64u);
            if(ordinal>=32u || anchors==0u || anchors>2u) {
                sourceDyTaskErrorOr(errorAddress,262144u);
                return;
            }
            count=anchors;
            retainedOrdinal=ordinal+1u;
            frictionHistory.Store(history,count);
            frictionHistory.Store3(history+56u,asuint(local));
            frictionHistory.Store3(history+68u,asuint(localB));
            normalOwned=true;
            [unroll]
            for(uint k=0u;k<2u;++k) {
                if(k>=count)break;
                frictionHistory.Store3(history+8u+k*24u,
                             retainedSources.Load3(src+16u+k*24u));
                frictionHistory.Store3(history+20u+k*24u,
                             retainedSources.Load3(src+28u+k*24u));
            }
            break;
        }
        if(retainedOrdinal==0u && (patch.w&0x04000000u)!=0u) {
            sourceDyTaskErrorOr(errorAddress,262144u);
            return;
        }
        normalChanged=retainedOrdinal==0u;
        arena.Store(po+8u,count);
    }
    if((patch.w&0x20000000u)!=0u) {
        if(!sourceDyEnsurePatchPose(body0,1u,poseMask,frame.a)) {
            sourceDyTaskErrorOr(errorAddress,524288u);
            return;
        }
        const uint encoded=arena.Load(po+28u);
        float2 oct=float2(int(encoded<<16u)>>16u,int(encoded)>>16u)*
            (1.0f/32767.0f);
        float3 localNormal=float3(oct,1.0f-abs(oct.x)-abs(oct.y));
        if(localNormal.z<0.0f) {
            const float2 xy=localNormal.xy;
            localNormal.xy=float2(
                (1.0f-abs(xy.y))*(xy.x>=0.0f?1.0f:-1.0f),
                (1.0f-abs(xy.x))*(xy.y>=0.0f?1.0f:-1.0f));
        }
        const float3 previous=sourceRigidRotate(
            frame.a.orientation,normalize(localNormal));
        if(!all(isfinite(previous)) || !all(isfinite(current))) {
            sourceDyTaskErrorOr(errorAddress,262144u);
            return;
        }
        normalChanged=sourceDyDot3(previous,current)<0.999f;
        if(normalChanged)count=0u;
    }
    if(count>0u) {
        if((patch.w&0x40000000u)!=0u) {
            uint backward=contactPreps.Load(pair+16u);
            if(backward==0xffffffffu || backward==0u ||
               backward>p.contactBias-p.writebackBias) {
                sourceDyTaskErrorOr(errorAddress,262144u);
                return;
            }
            uint source=p.contactBias-backward;
            [unroll]
            for(uint k=0u;k<2u;++k) {
                if(k>=count)break;
                frictionHistory.Store3(history+8u+k*24u,
                             arena.Load3(source+k*24u));
                frictionHistory.Store3(history+20u+k*24u,
                             arena.Load3(source+k*24u+12u));
            }
        }else if((frictionHistory.Load(history)&sourceDyHistoryCountMask)!=count) {
            sourceDyTaskErrorOr(errorAddress,262144u);
            return;
        }
    }
    float3 local0=count>0u?asfloat(frictionHistory.Load3(history+8u)):
                            float3(0.f,0.f,0.f);
    float3 local1=count>1u?asfloat(frictionHistory.Load3(history+32u)):
                            float3(0.f,0.f,0.f);
    bool keepPair=false;
    if(count==2u) {
        float3 delta=local0-local1;
        float distance=delta.x*delta.x+delta.y*delta.y+delta.z*delta.z;
        keepPair=distance*4.0f>=diagonal;
        if(!keepPair)count=0u;
    }
    float3 anchor0=0.0f,anchor1=0.0f;
    uint selected0=0u,selected1=0u;
    bool changed0=false,changed1=false;
    float pointDistance=0.0f;
    if(!keepPair) {
        if(!sourceDyEnsurePatchPose(body0,1u,poseMask,frame.a) ||
           !sourceDyEnsurePatchPose(body1,2u,poseMask,frame.b)) {
            sourceDyTaskErrorOr(errorAddress,524288u);
            return;
        }
        if(count==1u)
            anchor0=sourceRigidRotate(frame.a.orientation,local0)+frame.a.position;
        float limit=asfloat(contactMaterials.Load(sourceDyPrepMaterial(pair)))+0.04f;
        [loop]
        for(uint j=0u;j<patch.y;++j) {
            const float4 contactData=asfloat(pcmContacts.Load4(stream+20u+j*16u));
            if(contactData.w>=limit)continue;
            const float3 world=contactData.xyz;
            if(count==0u) {
                anchor0=world;
                selected0=j;
                changed0=true;
                ++count;
            }else if(count==1u) {
                float3 v=world-anchor0;
                float distance=v.x*v.x+v.y*v.y+v.z*v.z;
                if(distance>1.0e-8f) {
                    anchor1=world;
                    selected1=j;
                    changed1=true;
                    pointDistance=distance;
                    ++count;
                }
            }else {
                float3 v0=world-anchor0;
                float3 v1=world-anchor1;
                float d0=v0.x*v0.x+v0.y*v0.y+v0.z*v0.z;
                float d1=v1.x*v1.x+v1.y*v1.y+v1.z*v1.z;
                if(d0>d1 && d0>pointDistance) {
                    anchor1=world;
                    selected1=j;
                    changed1=true;
                    pointDistance=d0;
                } else if(d1>=d0 && d1>pointDistance) {
                    anchor0=world;
                    selected0=j;
                    changed0=true;
                    pointDistance=d1;
                }
            }
        }
        [unroll]
        for(uint k=0u;k<2u;++k) {
            if(k>=count || !(k==0u?changed0:changed1))continue;
            float3 w=k==0u?anchor0:anchor1;
            float3 a=frame.a.position,b=frame.b.position;
            float4 qa=frame.a.orientation,qb=frame.b.orientation;
            float3 da=w-a,db=w-b;
            float3 ta=cross(-qa.xyz,da)*2.0f;
            float3 tb=cross(-qb.xyz,db)*2.0f;
            float3 la=da+qa.w*ta+cross(-qa.xyz,ta);
            float3 lb=db+qb.w*tb+cross(-qb.xyz,tb);
            frictionHistory.Store3(history+8u+k*24u,asuint(la));
            frictionHistory.Store3(history+20u+k*24u,asuint(lb));
        }
    }
    if(count>capacity) {
        sourceDyTaskErrorOr(errorAddress,262144u);
        return;
    }
    // A newly correlated patch owns exact normals in both mass frames.
    if(count!=0u && !normalOwned && (patch.z==0u || normalChanged)) {
        if(!sourceDyEnsurePatchPose(body0,1u,poseMask,frame.a) ||
           !sourceDyEnsurePatchPose(body1,2u,poseMask,frame.b) ||
           !all(isfinite(current))) {
            sourceDyTaskErrorOr(errorAddress,262144u);
            return;
        }
        const float4 qa=frame.a.orientation,qb=frame.b.orientation;
        frictionHistory.Store3(history+56u,
            asuint(sourceRigidRotate(float4(-qa.xyz,qa.w),current)));
        frictionHistory.Store3(history+68u,
            asuint(sourceRigidRotate(float4(-qb.xyz,qb.w),current)));
        normalOwned=true;
    }
    frictionHistory.Store2(history,sourceDyHistoryState(count));
    arena.Store(po+8u,count);
    uint report=(count<<1u) |
        (normalOwned || count==0u?sourceDyPcmHistoryOwnedReport:0u) |
        (residentAccepted?sourceDyPcmHistoryRetainedReport:0u) |
        ((changed0?(selected0+1u):0u)<<3u) |
        ((changed1?(selected1+1u):0u)<<6u) |
        (normalChanged?0x200u:0u) |
        (retainedOrdinal<<19u);
    const uint reportAddress=sourceDyPatchReportAddress(sourceDyPatchReportSlot(patchIndex,edge));
    report|=arena.Load(reportAddress)&
        (sourceDyPcmExtentValid|(7u<<sourceDyPcmExtentShift)|sourceDyPcmCompacted);
    arena.Store(reportAddress,report);
}

bool sourceDyAdmitFrictionPatch(uint patchIndex,uint pairIndex,uint2 refs,uint orderOffset,
                                uint errorAddress,bool exclusive,
                                inout uint4 patch,out uint frictionBase,
                                inout SourceDyContactFrame frame,inout uint poseMask) {
    frictionBase=0u;
    if(patchIndex>=p.patchCount || pairIndex>=p.prepCount) {
        sourceDyTaskErrorOr(errorAddress,16384u);
        return false;
    }
    if((patch.w&0x80000000u)!=0u) {
        growPcmFrictionAnchors(patchIndex,pairIndex,refs,errorAddress,frame,poseMask);
        patch=arena.Load4(p.patchBias+patchIndex*32u);
    }
    if(patch.z==0u)return false;
    if(patch.y==0u || patch.z>2u || !sourceDyContactOrderValid(orderOffset,patch.y)) {
        sourceDyTaskErrorOr(errorAddress,16384u);
        return false;
    }
    if(sourceDyDeviceAnchorPublication()) {
        if(exclusive) {
            frictionBase=sourceDyLocalFrictionRow;
        }else {
            const uint bytes=sourceDyFrictionBasisBytes+patch.z*2u*sourceDyFrictionPayloadBytes;
            arena.InterlockedAdd(p.integrationBias+80u,bytes,frictionBase);
            const uint capacity=arena.Load(p.integrationBias+84u);
            if(frictionBase>capacity || bytes>capacity-frictionBase) {
                sourceDyTaskErrorOr(errorAddress,16384u);
                return false;
            }
        }
        // The expanded patch owns the numerical address after correlation.
        arena.Store(p.patchBias+patchIndex*32u,frictionBase);
    }else if(!sourceDyFrictionStorage(patch,frictionBase)) {
        sourceDyTaskErrorOr(errorAddress,16384u);
        return false;
    }
    if((dyPointContact && frictionBase!=sourceDyLocalFrictionRow) ||
       (frictionBase==sourceDyLocalFrictionRow &&
        (!exclusive || (!FYZZXYZZY_DY_TWO_ANCHOR_LOCAL && patch.z>1u)))) {
        sourceDyTaskErrorOr(errorAddress,16384u);
        return false;
    }
    return true;
}

void prepareFrictionPatch(uint patchIndex,uint pair,uint4 patch,uint orderOffset,
                          uint frictionBase,uint contactBegin,uint contactCount,
                          uint errorAddress,SourceDyContactFrame frame,
                          inout SourceDyPreparedFriction prepared) {
    const uint po=p.patchBias+patchIndex*32u;
    // setupFinalizeSolverConstraints chooses the first normal from the
    // source's reverse correlated contact-run list for this patch.
    uint first=sourceDyContactOrderPoint(orderOffset,0u);
    if(first>=sourceDyContactLogicalCount()) {
        sourceDyTaskErrorOr(errorAddress,16384u);
        return;
    }
    float3 n,pos;
    float separation;
    if(!sourceDyContactGeometry(first,contactBegin,contactCount,frame,
                                errorAddress,n,pos,separation))return;
    const SourceDyContactBody a=frame.a,b=frame.b;
    float3 relative=a.velocity-b.velocity;
    float projection=sourceDyDot3(relative,n);
    float3 tangent0=relative-float3(
        n.x*projection,n.y*projection,n.z*projection);
    float squared=tangent0.x*tangent0.x+
        tangent0.y*tangent0.y+tangent0.z*tangent0.z;
    if(squared<=0.0001f)
        tangent0=abs(n.x)<0.70710678f
            ? float3(0.0f,-n.z,n.y)
            : float3(-n.y,n.x,0.0f);
    float lengthSq=tangent0.x*tangent0.x+
        tangent0.y*tangent0.y+tangent0.z*tangent0.z;
    float inverseLength=1.0f/sqrt(lengthSq);
    tangent0=tangent0*inverseLength;
    float3 tangent1=cross(n,tangent0);
    if(!all(isfinite(tangent0)) || !all(isfinite(tangent1))) {
        sourceDyTaskErrorOr(errorAddress,32768u);
        return;
    }
    uint anchorBase;
    const bool residentAnchors=contactPreps.Load(pair+12u)!=invalidBody;
    if(residentAnchors) {
        uint history=sourceDyHistoryAddress(contactPreps.Load(pair+12u));
        if((frictionHistory.Load(history)&sourceDyHistoryCountMask)<patch.z) {
            sourceDyTaskErrorOr(errorAddress,262144u);
            return;
        }
        anchorBase=history+8u;
    }else {
        uint backward=arena.Load(po+28u);
        if(backward==0u || backward>p.contactBias-p.writebackBias) {
            sourceDyTaskErrorOr(errorAddress,16384u);
            return;
        }
        anchorBase=p.contactBias-backward;
    }
    const float slop=frame.slop;
    const float invDt=frame.invDt;
    const float rigidBias=frame.rigidBias;
    const bool local=dyPointContact || frictionBase==sourceDyLocalFrictionRow;
    if(local) {
        prepared.tangent0=tangent0;
        prepared.tangent1=tangent1;
    }else {
        const uint basis=p.frictionBias+frictionBase;
        arena.Store3(basis,asuint(tangent0));
        arena.Store3(basis+12u,asuint(tangent1));
    }
    uint publicationBegin=patch.x/2u;
    if(sourceDyDeviceAnchorPublication()) {
        // Correlation owns the exact anchor extent before either result is written.
        arena.InterlockedAdd(p.integrationBias+76u,patch.z,publicationBegin);
        const uint capacity=(p.resultPatchOffset-p.resultFrictionOffset)/24u;
        if(publicationBegin>capacity || patch.z>capacity-publicationBegin) {
            sourceDyTaskErrorOr(errorAddress,16384u);
            return;
        }
        arena.Store(sourceDyPatchReportAddress(sourceDyPatchReportSlot(
            patchIndex,contactPreps.Load(pair+12u)))+8u,publicationBegin);
    }
    for(uint anchor=0u;anchor<patch.z;++anchor) {
        const uint address=anchorBase+anchor*24u;
        const float3 localA=asfloat(residentAnchors
            ?frictionHistory.Load3(address):arena.Load3(address));
        const float3 localB=asfloat(residentAnchors
            ?frictionHistory.Load3(address+12u):arena.Load3(address+12u));
        const float3 r0=sourceRigidRotate(a.orientation,localA);
        const float3 r1=sourceRigidRotate(b.orientation,localB);
        const float3 worldA=r0+a.position;
        if((p.launchControl&0x20000000u)!=0u) {
            const uint result=p.writebackBias+p.resultFrictionOffset+
                (publicationBegin+anchor)*24u;
            arena.Store3(result+12u,asuint(worldA));
        }
        const float3 error=prepSlop(worldA-(r1+b.position),slop);
        const uint row=local?0u:p.frictionBias+frictionBase+
            sourceDyFrictionBasisBytes+anchor*2u*sourceDyFrictionPayloadBytes;
        [loop]
        for(uint axis=0u;axis<2u;++axis) {
            const SourceDyFrictionRow tangent=prepareFrictionRow(
                row+axis*sourceDyFrictionPayloadBytes,
                axis==0u?tangent0:tangent1,r0,r1,error,a,b,
                slop,invDt,rigidBias,errorAddress,local);
            if(local) {
                const SourceDyFrictionCoefficients coefficients=sourceDyFrictionCoefficients(tangent);
                if(anchor==0u) {
                    if(axis==0u)prepared.first=coefficients;
                    else prepared.second=coefficients;
                }
#if FYZZXYZZY_DY_TWO_ANCHOR_LOCAL
                else {
                    if(axis==0u)prepared.third=coefficients;
                    else prepared.fourth=coefficients;
                }
#endif
            }
        }
    }
    if(local)prepared.local=true;
}
