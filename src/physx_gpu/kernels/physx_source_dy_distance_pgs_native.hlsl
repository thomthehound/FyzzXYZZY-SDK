// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "physx_source_box_bounds_math_native.hlsli"

// DyConstraintPartition supplies disjoint writes within each partition.
// Wide tasks use device dispatch boundaries between partitions. Compact
// tasks keep those dependencies inside their owning workgroup.
#ifdef __spirv__
[[vk::binding(0,0)]]
#endif
RWByteAddressBuffer arena : register(u0,space0);
#ifdef __spirv__
[[vk::binding(1,0)]]
#endif
RWByteAddressBuffer pcmContacts : register(u1,space0);
#ifdef __spirv__
[[vk::binding(2,0)]]
#endif
RWByteAddressBuffer scTransforms : register(u2,space0);
#ifdef __spirv__
[[vk::binding(3,0)]]
#endif
RWByteAddressBuffer scBounds : register(u3,space0);
#ifdef __spirv__
[[vk::binding(4,0)]]
#endif
RWByteAddressBuffer scGeometry : register(u4,space0);
#ifdef __spirv__
[[vk::binding(5,0)]]
#endif
RWByteAddressBuffer scActorLocals : register(u5,space0);
#ifdef FYZZXYZZY_CONVEX
#ifdef __spirv__
[[vk::binding(6,0)]]
#endif
RWByteAddressBuffer scHullVertices : register(u6,space0);
#endif
#ifdef __spirv__
[[vk::binding(7,0)]]
#endif
RWByteAddressBuffer scIslandWork : register(u7,space0);
#ifdef __spirv__
[[vk::binding(8,0)]]
#endif
RWByteAddressBuffer jointSources : register(u8,space0);
#ifdef __spirv__
[[vk::binding(9,0)]]
#endif
RWByteAddressBuffer retainedSources : register(u9,space0);
#ifdef __spirv__
[[vk::binding(10,0)]]
#endif
RWByteAddressBuffer frictionHistory : register(u10,space0);
#ifdef __spirv__
[[vk::binding(11,0)]]
#endif
RWByteAddressBuffer contactPreps : register(u11,space0);
#ifdef __spirv__
[[vk::binding(12,0)]]
#endif
RWByteAddressBuffer contactMaterials : register(u12,space0);
#ifdef __spirv__
[[vk::binding(13,0)]]
#endif
RWByteAddressBuffer pcmPatchSeeds : register(u13,space0);
#ifdef __spirv__
[[vk::binding(14,0)]]
#endif
RWByteAddressBuffer integrationRecords : register(u14,space0);
#ifdef __spirv__
[[vk::binding(15,0)]]
#endif
RWByteAddressBuffer actorNumerical : register(u15,space0);

struct Parameters {
    uint bodyBias, distanceBias, descriptorBias, partitionBias;
    uint ordinalBias, taskBias;
    uint bodyCount, rowCount, launchBegin, partitionCount;
    uint launchControl, integrationBias;
    uint contactBias,frictionBias,patchBias,manifoldBias,orderBias;
    uint contactCount,frictionCount,patchCount,manifoldCount,orderCount;
    uint resultBodyOffset,resultTaskOffset,resultContactOffset;
    uint resultFrictionOffset,resultPatchOffset,reservedOutput;
    uint writebackBias;
    uint prepBias,prepCount,pcmBias;
};
#ifdef __spirv__
[[vk::push_constant]] Parameters p;
#else
ConstantBuffer<Parameters> p : register(b0,space0);
#endif
static const uint invalidBody = 0xffffffffu;
static const uint sourceDyWakeIntegrationFlag=0x10000000u;
uint sourceDyIntegrationRecord(uint ordinal) {
    const uint graphCapacity=arena.Load(p.integrationBias+100u);
    const uint slot=graphCapacity!=0u && ordinal>=p.bodyCount
        ?graphCapacity+(ordinal-p.bodyCount):ordinal;
    return arena.Load(p.integrationBias+44u)+slot*24u;
}
uint sourceDyIntegrationFlags(uint ordinal) {
    return integrationRecords.Load(sourceDyIntegrationRecord(ordinal)+4u);
}
float sourceDyIntegrationSeconds(uint input) {
    const uint seconds=arena.Load(p.integrationBias+64u);
    return asfloat(seconds!=0u?seconds:integrationRecords.Load(input));
}
uint sourceDyIntegrationLocal(uint input) {
    const uint slot=integrationRecords.Load(input+12u);
    return slot==invalidBody?invalidBody:arena.Load(p.integrationBias+48u)+slot*144u;
}
uint sourceDyActorNumerical(uint input) {
    return arena.Load(p.integrationBias+68u)+integrationRecords.Load(input+12u)*12u;
}
static const bool dyPackedLocalContact=FYZZXYZZY_DY_STAGE==10 || FYZZXYZZY_DY_STAGE==12;
static const bool dyPackedHostContact=FYZZXYZZY_DY_STAGE==11 || FYZZXYZZY_DY_STAGE==13;
static const bool dyDirectPackedContact=dyPackedLocalContact || dyPackedHostContact;
static const bool dyPointContact=FYZZXYZZY_DY_STAGE==12 || FYZZXYZZY_DY_STAGE==13;
static const bool dySinglePatchContact=dyDirectPackedContact || FYZZXYZZY_DY_STAGE==14;
static const bool dyWideInitial=FYZZXYZZY_DY_STAGE==9;
#if FYZZXYZZY_DY_STAGE == 1 || FYZZXYZZY_DY_STAGE == 10 || FYZZXYZZY_DY_STAGE == 11 || FYZZXYZZY_DY_STAGE == 14
#define FYZZXYZZY_DY_MULTIPOINT_NORMAL 1
#else
#define FYZZXYZZY_DY_MULTIPOINT_NORMAL 0
#endif
#if FYZZXYZZY_DY_STAGE == 1 || FYZZXYZZY_DY_STAGE == 10 || FYZZXYZZY_DY_STAGE == 11 || FYZZXYZZY_DY_STAGE == 12 || FYZZXYZZY_DY_STAGE == 13 || FYZZXYZZY_DY_STAGE == 14
#define FYZZXYZZY_DY_TWO_ANCHOR_LOCAL 1
#else
#define FYZZXYZZY_DY_TWO_ANCHOR_LOCAL 0
#endif
static const uint dyPrivateNormalCapacity=FYZZXYZZY_DY_MULTIPOINT_NORMAL?4u:1u;
bool sourceDyDeviceAdmission() {
    return !dyPackedHostContact &&
        (dyPackedLocalContact || (p.launchControl&0x08000000u)!=0u);
}
static const uint sourceDyPcmResidentHistory=0x01000000u;
static const uint sourceDyPcmProbeHistory=0x00400000u;
static const uint sourceDyPcmHistoryOwnedReport=0x400u;
static const uint sourceDyPcmHistoryRetainedReport=0x800u;
// The two header words encode anchor count, broken state and solve epoch.
static const uint sourceDyHistoryCountMask=3u;
static const uint sourceDyHistoryBroken=4u;
uint sourceDyHistoryBankAddress(uint edge,uint epoch) {
    return arena.Load(p.integrationBias-12u)+edge*160u+(epoch&1u)*80u;
}
uint sourceDyHistoryAddress(uint edge) {
    return sourceDyHistoryBankAddress(edge,arena.Load(p.integrationBias-28u));
}
uint sourceDyPreviousHistoryAddress(uint edge) {
    return sourceDyHistoryBankAddress(edge,arena.Load(p.integrationBias-20u));
}
uint2 sourceDyHistoryState(uint count) {
    const uint2 epoch=arena.Load2(p.integrationBias-28u);
    return uint2((epoch.y<<3u)|count,epoch.x);
}
uint2 sourceDyCompletedHistoryEpoch() {
    return arena.Load2(p.integrationBias-20u);
}
uint sourceDyJointTable() {
    return arena.Load(p.integrationBias-4u);
}
bool sourceDyCanonicalJoints() {
    return arena.Load(p.integrationBias+92u)!=0u;
}
uint sourceDyJointSource(uint index,uint table) {
    return index<p.rowCount?table+index*(sourceDyCanonicalJoints()?4u:24u):invalidBody;
}
uint sourceDyJointRowAddress(uint record) {
    const uint row=jointSources.Load(record+(sourceDyCanonicalJoints()?0u:12u));
    return row==invalidBody?invalidBody:(p.distanceBias&~1u)+row*52u;
}
uint sourceDyCanonicalJointGeometry(uint slot) {
    const uint base=arena.Load(p.integrationBias-8u);
    if(slot>=(sourceDyJointTable()-base)/160u)return invalidBody;
    const uint source=base+slot*160u;
    return jointSources.Load(source+144u)==slot && jointSources.Load(source+148u)!=0u
        ?source:invalidBody;
}
uint sourceDyJointCount(uint kind) {
    return kind==0u?1u:kind==2u?3u:kind==1u?6u:kind<=4u?5u:0u;
}
uint sourceDyJointFlags(uint4 desc,uint record) {
    [branch]
    if(sourceDyCanonicalJoints())
        return desc.w|(desc.y!=invalidBody?0x100u:0u)|(desc.z!=invalidBody?0x200u:0u);
    return jointSources.Load(record+8u);
}
bool sourceDyJointExtentValid(uint index,uint count) {
    if(index>=p.rowCount || count==0u)return false;
    if((p.distanceBias&1u)!=0u)return count<=6u;
    return count<=p.rowCount-index;
}
struct SourceDyWorldInertia {
    float3 c0,c1,c2;
};
struct SourceDySymmetricInertia {
    float3 diagonal,offDiagonal;
};
SourceDyWorldInertia sourceDyExpandInertia(SourceDySymmetricInertia tensor) {
    SourceDyWorldInertia result;
    result.c0=float3(tensor.diagonal.x,tensor.offDiagonal.xy);
    result.c1=float3(tensor.offDiagonal.x,tensor.diagonal.y,tensor.offDiagonal.z);
    result.c2=float3(tensor.offDiagonal.yz,tensor.diagonal.z);
    return result;
}
struct SourceDyPreparedBody {
    SourceDySymmetricInertia inertia;
    float3 linearVelocity,angular;
};
struct SourceDyLaneBodies {
    uint2 ordinals;
    SourceDyPreparedBody first,second;
    bool enabled;
};
SourceDyWorldInertia sourceDyReadWorldInertia(uint ordinal,SourceDyLaneBodies owned) {
    if(owned.enabled) {
        if(ordinal==owned.ordinals.x)return sourceDyExpandInertia(owned.first.inertia);
        if(ordinal!=invalidBody && ordinal==owned.ordinals.y)
            return sourceDyExpandInertia(owned.second.inertia);
        SourceDyWorldInertia invalid;
        const float nan=asfloat(0x7fc00000u);
        invalid.c0=nan;invalid.c1=nan;invalid.c2=nan;
        return invalid;
    }
    const uint storage=arena.Load(p.integrationBias+40u);
    // Generated tensors store their six independent components.
    if((storage&1u)!=0u) {
        const uint address=(storage&~1u)+ordinal*24u;
        SourceDySymmetricInertia tensor;
        tensor.diagonal=asfloat(arena.Load3(address));
        tensor.offDiagonal=asfloat(arena.Load3(address+12u));
        return sourceDyExpandInertia(tensor);
    }
    const uint address=storage+ordinal*36u;
    SourceDyWorldInertia result;
    result.c0=asfloat(arena.Load3(address));
    result.c1=asfloat(arena.Load3(address+12u));
    result.c2=asfloat(arena.Load3(address+24u));
    return result;
}
bool sourceDyLocalBodies() {
    return dyDirectPackedContact || (p.bodyBias&1u)!=0u;
}
bool sourceDyLocalBodyPreparation() {
    return dyPackedLocalContact || (p.bodyBias&3u)==3u;
}
uint sourceDyResidentMassBits(uint ordinal) {
    const uint input=sourceDyIntegrationRecord(ordinal);
    const uint local=sourceDyIntegrationLocal(input);
    [branch]
    if(local==invalidBody)return 0u;
    return scActorLocals.Load(local+28u);
}
float sourceDyBodyMass(uint ordinal) {
    if(sourceDyLocalBodies())return asfloat(sourceDyResidentMassBits(ordinal));
    return asfloat(arena.Load(p.bodyBias+ordinal*52u+48u));
}
static const uint sourceDyPcmExtentValid = 1u<<30u;
static const uint sourceDyPcmExtentShift = 16u;
static const uint sourceDyPcmCompacted = 1u<<28u;
static const float maxImpulse = 3.4028234663852886e+38;

// Source PxReal dot3 evaluates three rounded products followed by two
// ordered sums. Preserve that arithmetic at the iterative PGS boundary.
float sourceDyDot3(float3 a,float3 b) {
    precise float x=a.x*b.x;
    precise float y=a.y*b.y;
    precise float z=a.z*b.z;
    precise float xy=x+y;
    precise float result=xy+z;
    return result;
}

float loadScalar(uint byteOffset) {
    return asfloat(arena.Load(byteOffset));
}
uint sourceDyBodyOrdinal(uint index) {
    const uint address=p.ordinalBias+index*4u;
    if(!sourceDyDeviceAdmission())
        return arena.Load(address);
    const uint source=scIslandWork.Load(address);
    const uint scratch=arena.Load(p.integrationBias+28u);
    const uint remap=arena.Load(scratch+48u);
    return remap!=0u && source!=invalidBody
        ?scIslandWork.Load(p.ordinalBias+remap+source*4u):source;
}
uint sourceDyResponseToken(uint scratch,uint colors,uint index) {
    if(sourceDyDeviceAdmission()) {
        const uint offset=arena.Load(scratch+20u);
        const uint token=scIslandWork.Load(p.ordinalBias+offset+index*4u);
        if(!dyPackedLocalContact && (token&0xc0000000u)==0x80000000u) {
            const uint remap=arena.Load(scratch+52u);
            if(remap!=0u) {
                const uint ordinal=token&0x3fffffffu;
                const uint count=arena.Load(scratch+56u);
                const uint row=ordinal<count
                    ?scIslandWork.Load(p.ordinalBias+remap+ordinal*4u)
                    :invalidBody;
                return 0x80000000u|(row&0x3fffffffu);
            }
        }
        return token;
    }
    return arena.Load(colors+index*4u);
}
uint sourceDyResponseExtent(uint scratch,uint index) {
    if(!sourceDyDeviceAdmission())return 0u;
    const uint offset=arena.Load(scratch+28u);
    return scIslandWork.Load(p.ordinalBias+offset+index*4u);
}
uint3 sourceDyContactPrefix(uint scratch,uint response) {
    const uint offset=arena.Load(scratch+44u);
    return scIslandWork.Load3(p.ordinalBias+offset+response*12u);
}
uint sourceDyPatchReportStride() {
    return arena.Load(p.integrationBias+72u)&255u;
}
uint sourceDyPatchReportAddress(uint patch) {
    return p.writebackBias+p.resultPatchOffset+patch*sourceDyPatchReportStride();
}
uint sourceDyPatchReportSlot(uint patch,uint edge) {
    if((arena.Load(p.integrationBias+72u)&0x80000000u)==0u)return patch;
    return edge!=invalidBody?edge:p.prepCount+patch-arena.Load(p.prepBias+32u);
}
bool sourceDyDeviceAnchorPublication() {
    return sourceDyPatchReportStride()==12u;
}
uint sourceDyAnchorPublicationBegin(uint patchIndex,uint sourceBegin) {
    return sourceDyDeviceAnchorPublication()
        ?arena.Load(sourceDyPatchReportAddress(patchIndex)+8u):sourceBegin;
}
uint sourceDyPoseResultAddress(uint ordinal) {
    return sourceDyPatchReportAddress(arena.Load(p.integrationBias+104u))+ordinal*32u;
}
uint sourceDyTaskLoad(uint address) {
    return sourceDyDeviceAdmission()
        ?scIslandWork.Load(address):arena.Load(address);
}
uint2 sourceDyTaskLoad2(uint address) {
    return sourceDyDeviceAdmission()
        ?scIslandWork.Load2(address):arena.Load2(address);
}
uint4 sourceDyTaskLoad4(uint address) {
    return sourceDyDeviceAdmission()
        ?scIslandWork.Load4(address):arena.Load4(address);
}
void sourceDyTaskStore(uint address,uint value) {
    if(sourceDyDeviceAdmission())
        scIslandWork.Store(address,value);
    else arena.Store(address,value);
}
void sourceDyTaskErrorOr(uint address,uint value) {
    if(sourceDyDeviceAdmission())
        scIslandWork.InterlockedOr(address,value);
    else arena.InterlockedOr(address,value);
}
uint4 sourceDyNumericalDescriptor(uint index) {
    uint4 desc=arena.Load4(p.descriptorBias+index*16u);
    desc.w&=255u;
    return desc;
}

struct SourceDySolverPair {
    float3 va,vb,aa,ab;
    float ma,mb;
    uint jointAddress;
};

void sourceDyLoadEndpoint(uint ordinal,uint2 retained,SourceDySolverPair prior,
                          out float3 linearDelta,out float3 angular) {
    linearDelta=0.0f;
    angular=0.0f;
    if(ordinal==invalidBody)return;
    if(ordinal==retained.y) {
        linearDelta=prior.vb;
        angular=prior.ab;
    } else if(ordinal==retained.x) {
        linearDelta=prior.va;
        angular=prior.aa;
    } else if(!sourceDyLocalBodies()) {
        const uint address=p.bodyBias+ordinal*52u;
        linearDelta=asfloat(arena.Load3(address));
        angular=asfloat(arena.Load3(address+12u));
    }
}

// Nonresponding endpoints are read-only, including shared kinematics.
bool sourceDyLoadSolverPair(uint4 desc,uint errorAddress,bool response,
                            uint2 retained,SourceDySolverPair prior,
                            out SourceDySolverPair state) {
    state=(SourceDySolverPair)0;
    const bool joint=FYZZXYZZY_DY_STAGE==6 || FYZZXYZZY_DY_STAGE==15 ||
        (FYZZXYZZY_DY_STAGE!=7 && !dySinglePatchContact && desc.w!=0u);
    if((desc.y!=invalidBody && desc.y>=p.bodyCount) ||
       (desc.z!=invalidBody && desc.z>=p.bodyCount) ||
       (joint && !sourceDyJointExtentValid(desc.x,desc.w)) ||
       (!joint && desc.x>=p.manifoldCount)) {
        sourceDyTaskErrorOr(errorAddress,joint?1u:32u);
        return false;
    }
    if(!response)return true;
    sourceDyLoadEndpoint(desc.y,retained,prior,state.va,state.aa);
    sourceDyLoadEndpoint(desc.z,retained,prior,state.vb,state.ab);
    if(joint) {
        uint first=p.distanceBias+desc.x*64u;
        if((p.distanceBias&1u)!=0u) {
            const uint record=sourceDyJointSource(desc.x,sourceDyJointTable());
            if(record==invalidBody) {
                sourceDyTaskErrorOr(errorAddress,1u);
                return false;
            }
            first=sourceDyJointRowAddress(record);
            const uint flags=sourceDyJointFlags(desc,record);
            [branch]
            if((flags&0x100u)!=0u) {
                if(desc.y>=p.bodyCount) {
                    sourceDyTaskErrorOr(errorAddress,1u);
                    return false;
                }
                state.ma=desc.y==retained.x?prior.ma:
                    desc.y==retained.y?prior.mb:sourceDyBodyMass(desc.y);
            }
            [branch]
            if((flags&0x200u)!=0u) {
                if(desc.z>=p.bodyCount) {
                    sourceDyTaskErrorOr(errorAddress,1u);
                    return false;
                }
                state.mb=desc.z==retained.x?prior.ma:
                    desc.z==retained.y?prior.mb:sourceDyBodyMass(desc.z);
            }
        }else {
            state.ma=loadScalar(first+36u);
            state.mb=loadScalar(first+40u);
        }
        state.jointAddress=first;
    } else {
        if(desc.y!=invalidBody)state.ma=sourceDyBodyMass(desc.y);
        if(desc.z!=invalidBody)state.mb=sourceDyBodyMass(desc.z);
    }
    return true;
}

bool sourceDyLoadSolverPair(uint4 desc,uint errorAddress,bool response,
                            out SourceDySolverPair state) {
    return sourceDyLoadSolverPair(desc,errorAddress,response,
        uint2(invalidBody,invalidBody),(SourceDySolverPair)0,state);
}

void sourceDyStoreMotionPair(uint4 desc,SourceDySolverPair state) {
    if(desc.y!=invalidBody && state.ma>0.0f) {
        const uint ao=p.bodyBias+desc.y*52u;
        arena.Store3(ao+24u,asuint(state.va));
        arena.Store3(ao+36u,asuint(state.aa));
    }
    if(desc.z!=invalidBody && state.mb>0.0f) {
        const uint bo=p.bodyBias+desc.z*52u;
        arena.Store3(bo+24u,asuint(state.vb));
        arena.Store3(bo+36u,asuint(state.ab));
    }
}

// Ordered biased-phase writers own the motion snapshot when bodies
// start with zero deltas. Untouched endpoints retain their initialization.
void sourceDyStoreSolverPair(uint4 desc,SourceDySolverPair state,bool captureMotion) {
    if(desc.y!=invalidBody && state.ma>0.0f) {
        const uint ao=p.bodyBias+desc.y*52u;
        arena.Store3(ao,asuint(state.va));
        arena.Store3(ao+12u,asuint(state.aa));
    }
    if(desc.z!=invalidBody && state.mb>0.0f) {
        const uint bo=p.bodyBias+desc.z*52u;
        arena.Store3(bo,asuint(state.vb));
        arena.Store3(bo+12u,asuint(state.ab));
    }
    if(captureMotion)sourceDyStoreMotionPair(desc,state);
}

struct SourceDyJointRow {
    float3 axis,ja,jb;
    float multiplier;
};

static const uint dyNativeJointRows=6u;
struct SourceDyJointImpulses {
    float4 low;
    float2 high;
};
struct SourceDyPreparedJoint {
    SourceDyJointRow rows[dyNativeJointRows];
    uint2 coefficients[dyNativeJointRows];
    SourceDyJointImpulses impulses;
    bool local;
};

uint sourceDyJointRowBytes() {
    return (p.distanceBias&1u)!=0u?52u:64u;
}

SourceDyJointRow sourceDyLoadJointRow(uint offset,uint stride) {
    SourceDyJointRow row;
    row.axis=asfloat(arena.Load3(offset));
    row.ja=asfloat(arena.Load3(offset+12u));
    row.jb=asfloat(arena.Load3(offset+24u));
    row.multiplier=loadScalar(offset+stride-8u);
    return row;
}

bool sourceDySolveJointRow(SourceDyJointRow row,uint coefficient,
                          uint errorAddress,inout SourceDySolverPair local,
                          inout float previous) {
    precise float normalDelta=
        sourceDyDot3(row.axis,local.va-local.vb)+
        sourceDyDot3(row.ja,local.aa)-sourceDyDot3(row.jb,local.ab);
    if((coefficient&0x7f800000u)==0x7f800000u) {
        sourceDyTaskErrorOr(errorAddress,2u);
        return false;
    }
    precise float velocityTerm=normalDelta*row.multiplier;
    precise float force=previous+velocityTerm;
    precise float candidate=force+asfloat(coefficient);
    if(!isfinite(candidate) || !isfinite(normalDelta) ||
       !isfinite(previous)) {
        sourceDyTaskErrorOr(errorAddress,2u);
        return false;
    }
    precise float next=clamp(candidate,-maxImpulse,maxImpulse);
    precise float impulse=next-previous;
    precise float3 va=local.va+row.axis*(impulse*local.ma);
    precise float3 vb=local.vb-row.axis*(impulse*local.mb);
    precise float3 aa=local.aa+row.ja*impulse;
    precise float3 ab=local.ab-row.jb*impulse;
    if(!isfinite(next) || !all(isfinite(va)) || !all(isfinite(vb)) ||
       !all(isfinite(aa)) || !all(isfinite(ab))) {
        sourceDyTaskErrorOr(errorAddress,2u);
        return false;
    }
    local.va=va;
    local.vb=vb;
    local.aa=aa;
    local.ab=ab;
    previous=next;
    return true;
}

// Only responding endpoints carry joint deltas into the next descriptor pass.
void sourceDyCommitJointPair(uint4 desc,SourceDySolverPair local,
                             inout SourceDySolverPair state) {
    if(desc.y!=invalidBody && local.ma>0.0f) {
        state.va=local.va;
        state.aa=local.aa;
    }
    if(desc.z!=invalidBody && local.mb>0.0f) {
        state.vb=local.vb;
        state.ab=local.ab;
    }
}

// Exclusive compact constraints retain mutable impulses within a fixed
// scalar budget; larger constraints stream their numerical rows.
static const uint dyLocalImpulseCapacity=4u;

float4 sourceDyLoadImpulses(uint base,uint stride,uint count) {
    float4 impulses=0.0f;
    if(count>0u)impulses.x=loadScalar(base);
    if(count>1u)impulses.y=loadScalar(base+stride);
    if(count>2u)impulses.z=loadScalar(base+2u*stride);
    if(count>3u)impulses.w=loadScalar(base+3u*stride);
    return impulses;
}

float sourceDyCachedImpulse(float4 impulses,uint row) {
    return row<2u?(row==0u?impulses.x:impulses.y):
                   (row==2u?impulses.z:impulses.w);
}

void sourceDySetCachedImpulse(inout float4 impulses,uint row,float value) {
    if(row==0u)impulses.x=value;
    else if(row==1u)impulses.y=value;
    else if(row==2u)impulses.z=value;
    else impulses.w=value;
}

float sourceDyReadJointImpulse(SourceDyJointImpulses impulses,uint row) {
    return row<4u?sourceDyCachedImpulse(impulses.low,row):
        (row==4u?impulses.high.x:impulses.high.y);
}

void sourceDyWriteJointImpulse(inout SourceDyJointImpulses impulses,uint row,float value) {
    if(row<4u)sourceDySetCachedImpulse(impulses.low,row,value);
    else if(row==4u)impulses.high.x=value;
    else impulses.high.y=value;
}

bool solveJointRows(uint4 desc,uint errorAddress,bool biased,
                    inout SourceDySolverPair state,
                    uint localCount,inout float4 impulses,
                    bool localJoint,SourceDyPreparedJoint prepared,
                    inout SourceDyJointImpulses jointImpulses) {
    SourceDySolverPair local=state;
    const uint first=state.jointAddress;
    if(localJoint?desc.w>dyNativeJointRows:first==invalidBody) {
        sourceDyTaskErrorOr(errorAddress,1u);
        return false;
    }
    const bool initialGenerated=dyWideInitial && sourceDyJointTable()!=0u;
    const uint stride=sourceDyJointRowBytes();
    [loop]
    for(uint row=0u;row<desc.w;++row) {
        const uint offset=first+row*stride;
        SourceDyJointRow data;
        uint coefficient;
        float previous;
        if(localJoint) {
            data=prepared.rows[row];
            coefficient=biased?prepared.coefficients[row].x:prepared.coefficients[row].y;
            previous=sourceDyReadJointImpulse(jointImpulses,row);
        }else {
            data=sourceDyLoadJointRow(offset,stride);
            coefficient=arena.Load(offset+stride-(biased?16u:12u));
            previous=initialGenerated?0.0f:
                localCount!=0u?sourceDyCachedImpulse(impulses,row):loadScalar(offset+stride-4u);
        }
        if(!sourceDySolveJointRow(data,coefficient,errorAddress,local,previous))
            return false;
        if(localJoint)sourceDyWriteJointImpulse(jointImpulses,row,previous);
        else if(localCount!=0u)sourceDySetCachedImpulse(impulses,row,previous);
        else arena.Store(offset+stride-4u,asuint(previous));
    }
    sourceDyCommitJointPair(desc,local,state);
    return true;
}

bool solveJointRows(uint4 desc,uint errorAddress,bool biased,
                    inout SourceDySolverPair state) {
    float4 unused=0.0f;
    SourceDyPreparedJoint unusedJoint=(SourceDyPreparedJoint)0;
    SourceDyJointImpulses unusedImpulses=(SourceDyJointImpulses)0;
    return solveJointRows(desc,errorAddress,biased,state,0u,unused,false,unusedJoint,unusedImpulses);
}

// Native Dy reconstructs the mass frame from resident actor motion.
// Standalone inputs retain their cached-shape or explicit pose source.
bool sourceDyResolvePose(uint input,uint flags,uint local,uint pose,
                         float3 localCenter,float4 massAxes,bool actorFrame,
                         out float3 position,out float4 quaternion) {
    if((flags&128u)!=0u) {
        const float3 actorPosition=asfloat(scActorLocals.Load3(local+116u));
        const float4 actorAxes=asfloat(scActorLocals.Load4(local+128u));
        position=actorPosition+sourceRigidRotate(actorAxes,localCenter);
        quaternion=sourceRigidMultiply(actorAxes,massAxes);
        if(!all(isfinite(position)) || !all(isfinite(quaternion)))return false;
        if(actorFrame)quaternion=actorAxes;
        return true;
    }else if(pose==invalidBody) {
        const uint4 views=arena.Load4(p.integrationBias);
        const uint element=actorNumerical.Load(sourceDyActorNumerical(input)+4u);
        if(element>=views.w)return false;
        const uint geo=views.z+element*64u;
        const uint kind=scGeometry.Load(geo+28u);
        if(kind>3u)return false;
        const float3 shapeLocal=asfloat(scGeometry.Load3(geo+16u));
        const float4 shapeLocalAxes=asfloat(scGeometry.Load4(geo+32u));
        const uint shape=views.x+element*32u;
        const float4 shapeAxes=asfloat(scTransforms.Load4(shape));
        const float3 shapeCenter=asfloat(scTransforms.Load3(shape+16u));
        const float4 actorAxes=sourceRigidMultiply(
            shapeAxes,float4(-shapeLocalAxes.xyz,shapeLocalAxes.w));
        const float3 actorPosition=shapeCenter-
            sourceRigidRotate(actorAxes,shapeLocal);
        quaternion=sourceRigidMultiply(actorAxes,massAxes);
        position=actorPosition+sourceRigidRotate(actorAxes,localCenter);
    }else {
        const uint address=arena.Load(p.integrationBias+60u)+pose;
        position=asfloat(arena.Load3(address));
        quaternion=asfloat(arena.Load4(address+12u));
    }
    if(!all(isfinite(position)) || !all(isfinite(quaternion)))return false;
    if(actorFrame)
        quaternion=sourceRigidMultiply(quaternion,float4(-massAxes.xyz,massAxes.w));
    return true;
}
bool sourceDyMassPose(uint input,uint flags,uint local,
                      out float3 position,out float4 quaternion) {
    const uint pose=integrationRecords.Load(input+8u);
    float3 center=0.0f;
    float4 axes=0.0f;
    if((flags&128u)!=0u || pose==invalidBody) {
        center=asfloat(scActorLocals.Load3(local));
        axes=asfloat(scActorLocals.Load4(local+12u));
    }
    return sourceDyResolvePose(input,flags,local,pose,center,axes,false,position,quaternion);
}
bool sourceDyMassPose(uint input,out float3 position,out float4 quaternion) {
    return sourceDyMassPose(input,integrationRecords.Load(input+4u),sourceDyIntegrationLocal(input),
                            position,quaternion);
}

// Source-authored velocities update the previous GPU result only when
// an FP32 component has actually changed. Dy preintegration consumes
// this exact input and commits its prepared velocities in the actor pool.
void sourceDyAuthoredVelocity(uint input,uint flags,uint local,
                              out float3 linearVelocity,out float3 angular) {
    const uint changed=(flags>>8u)&63u;
    [branch]
    if(changed==63u) {
        const uint source=arena.Load(p.integrationBias+52u)+integrationRecords.Load(input+16u);
        linearVelocity=asfloat(arena.Load3(source));
        angular=asfloat(arena.Load3(source+12u));
        return;
    }
    [branch]
    if(local==invalidBody) {
        linearVelocity=asfloat(0x7fc00000u);
        angular=linearVelocity;
        return;
    }
    linearVelocity=asfloat(scActorLocals.Load3(local+64u));
    angular=asfloat(scActorLocals.Load3(local+76u));
    if(changed==0u)return;
    const uint source=arena.Load(p.integrationBias+52u)+integrationRecords.Load(input+16u);
    [unroll]
    for(uint axis=0u;axis<3u;++axis) {
        const uint linearBit=1u<<axis;
        const uint angularBit=8u<<axis;
        if((changed&linearBit)!=0u)
            linearVelocity[axis]=asfloat(arena.Load(
                source+countbits(changed&(linearBit-1u))*4u));
        if((changed&angularBit)!=0u)
            angular[axis]=asfloat(arena.Load(
                source+countbits(changed&(angularBit-1u))*4u));
    }
}
void sourceDyPreparedVelocity(uint ordinal,uint input,uint flags,uint local,
                               SourceDyLaneBodies owned,
                               out float3 linearVelocity,out float3 angular) {
    if(owned.enabled) {
        if(ordinal==owned.ordinals.x) {
            linearVelocity=owned.first.linearVelocity;
            angular=owned.first.angular;
        }else if(ordinal==owned.ordinals.y && ordinal!=invalidBody) {
            linearVelocity=owned.second.linearVelocity;
            angular=owned.second.angular;
        }else {
            linearVelocity=asfloat(0x7fc00000u);
            angular=linearVelocity;
        }
        return;
    }
    if((flags&32u)!=0u) {
        linearVelocity=asfloat(scActorLocals.Load3(local+64u));
        angular=asfloat(scActorLocals.Load3(local+76u));
    }else sourceDyAuthoredVelocity(input,flags,local,linearVelocity,angular);
}
void sourceDyPreparedVelocity(uint ordinal,SourceDyLaneBodies owned,
                               out float3 linearVelocity,out float3 angular) {
    uint input=0u,flags=0u,local=invalidBody;
    [branch]
    if(!owned.enabled) {
        if(ordinal>=p.bodyCount) {
            linearVelocity=asfloat(0x7fc00000u);
            angular=linearVelocity;
            return;
        }
        input=sourceDyIntegrationRecord(ordinal);
        flags=integrationRecords.Load(input+4u);
        local=sourceDyIntegrationLocal(input);
    }
    sourceDyPreparedVelocity(ordinal,input,flags,local,owned,
                             linearVelocity,angular);
}
// Sparse per-step velocity and acceleration modifiers retain their
// original Sc ordering: velocity delta, then acceleration * dt.
float3 sourceDyMotionMod(uint source,uint mask,uint stream) {
    const uint firstBit=1u<<(stream*3u);
    const uint triplet=(mask>>(stream*3u))&7u;
    if(triplet==0u)return 0.0f;
    if(triplet==7u)
        return asfloat(arena.Load3(source+countbits(mask&(firstBit-1u))*4u));
    float3 result=0.0f;
    [unroll]
    for(uint axis=0u;axis<3u;++axis) {
        const uint bit=firstBit<<axis;
        if((mask&bit)!=0u)
            result[axis]=asfloat(arena.Load(
                source+countbits(mask&(bit-1u))*4u));
    }
    return result;
}
// DyRigidBodyToSolverBody::copyToSolverBodyData /
// bodyCoreComputeUnconstrainedVelocity. Every awake rigid is prepared once
// before contact/joint PGS; free flight performs it immediately before
// integrateCore. No host solver-state shadow participates.
bool sourceDyBuildPreparedVelocity(uint input,uint inputFlags,uint local,
                                   float dt,uint locks,
                                   bool hasInverseInertia,float3 inverseInertia,
                                   out float3 velocityLinear,out float3 angular) {
    velocityLinear=0.0f;angular=0.0f;
    if(local==invalidBody)return false;
    const uint flags=scActorLocals.Load(local+60u);
    float3 rawLinear=0.0f,rawAngular=0.0f;
    // Dormant sources start from the sleep contract, not stale velocity.
    if((inputFlags&sourceDyWakeIntegrationFlag)==0u)
        sourceDyAuthoredVelocity(input,inputFlags,local,rawLinear,rawAngular);
    const uint mask=(inputFlags>>16u)&4095u;
    float3 linearDelta=0.0f,linearAcceleration=0.0f;
    float3 angularDelta=0.0f,angularAcceleration=0.0f;
    if(mask!=0u) {
        const uint source=arena.Load(p.integrationBias+56u)+integrationRecords.Load(input+20u);
        linearDelta=sourceDyMotionMod(source,mask,0u);
        linearAcceleration=sourceDyMotionMod(source,mask,1u);
        angularDelta=sourceDyMotionMod(source,mask,2u);
        angularAcceleration=sourceDyMotionMod(source,mask,3u);
    }
    precise float3 preparedLinear=rawLinear+linearDelta+linearAcceleration*dt;
    preparedLinear.y+=(flags&1u)!=0u?-9.81f*dt:0.0f;
    const float4 dampingAndLimits=asfloat(scActorLocals.Load4(local+32u));
    preparedLinear*=max(1.0f-dampingAndLimits.x*dt,0.0f);
    precise float3 preparedAngular=rawAngular+angularDelta+angularAcceleration*dt;
    if(!all(isfinite(preparedAngular)))return false;
    preparedAngular*=max(1.0f-dampingAndLimits.y*dt,0.0f);
    precise float linearSpeed=preparedLinear.x*preparedLinear.x+preparedLinear.y*preparedLinear.y+preparedLinear.z*preparedLinear.z;
    const float maxLinearSq=dampingAndLimits.z;
    if(linearSpeed>maxLinearSq)
        preparedLinear*=sqrt(maxLinearSq/linearSpeed);
    precise float angularSpeed=
        preparedAngular.x*preparedAngular.x+preparedAngular.y*preparedAngular.y+preparedAngular.z*preparedAngular.z;
    const float maxAngularSq=dampingAndLimits.w;
    if(angularSpeed>maxAngularSq)
        preparedAngular*=sqrt(maxAngularSq/angularSpeed);
    if((flags&2u)!=0u) {
        float3 pose;
        float4 q;
        if(!sourceDyMassPose(input,inputFlags,local,pose,q))return false;
        if(!hasInverseInertia)
            inverseInertia=asfloat(scActorLocals.Load3(local+48u));
        const float3 inertia=float3(
            inverseInertia.x>0.0f?1.0f/inverseInertia.x:0.0f,
            inverseInertia.y>0.0f?1.0f/inverseInertia.y:0.0f,
            inverseInertia.z>0.0f?1.0f/inverseInertia.z:0.0f);
        const float3 localAngular=sourceRigidRotate(float4(-q.xyz,q.w),preparedAngular);
        const float3 original=inertia*localAngular;
        const float3 torque=cross(localAngular,original);
        float3 next=original-torque*dt;
        const float oldMagnitude=sqrt(sourceDyDot3(original,original));
        const float newMagnitude=sqrt(sourceDyDot3(next,next));
        next*=newMagnitude>0.0f?oldMagnitude/newMagnitude:0.0f;
        const float3 delta=sourceRigidRotate(
            q,inverseInertia*next-localAngular);
        preparedAngular+=delta;
    }
    if(locks&8u)preparedAngular.x=0.0f;
    if(locks&16u)preparedAngular.y=0.0f;
    if(locks&32u)preparedAngular.z=0.0f;
    if(!all(isfinite(preparedLinear)) || !all(isfinite(preparedAngular)))return false;
    velocityLinear=preparedLinear;
    angular=preparedAngular;
    return true;
}
bool sourceDyPreIntegrateBody(uint input,uint flags,uint local,
                              bool hasInverseInertia,float3 inverseInertia) {
    if((flags&32u)==0u)return true;
    float3 linearVelocity,angular;
    if(!sourceDyBuildPreparedVelocity(input,flags,local,
        sourceDyIntegrationSeconds(input),actorNumerical.Load(sourceDyActorNumerical(input))&63u,
        hasInverseInertia,inverseInertia,linearVelocity,angular))return false;
    scActorLocals.Store3(local+64u,asuint(linearVelocity));
    scActorLocals.Store3(local+76u,asuint(angular));
    return true;
}
void sourceDyInvalidatePreparedVelocity(uint local) {
    if(local==invalidBody)return;
    const uint3 invalid=uint3(0x7fc00000u,0x7fc00000u,0x7fc00000u);
    scActorLocals.Store3(local+64u,invalid);
    scActorLocals.Store3(local+76u,invalid);
}

// DySleep::updateWakeCounter consumes position-phase motion after
// integrateCore has produced the actor quaternion. IslandSim remains
// the owner of actual deactivation and reactivation.
bool sourceDyPrepareSleep(uint input,uint flags,uint local,float dt,
                          float3 motionLinear,float3 motionAngular,
                          float4 actorOrientation,
                          out float3 linearAcc,out float3 angularAcc,
                          out float wakeCounter) {
    // Only a device-admitted dormant body reaches sleepCheck.
    if((flags&sourceDyWakeIntegrationFlag)!=0u) {
        wakeCounter=0.4f;
        linearAcc=0.0f;
        angularAcc=0.0f;
    }else {
        const float4 sleep=asfloat(scActorLocals.Load4(local+88u));
        wakeCounter=sleep.x;
        linearAcc=sleep.yzw;
        angularAcc=asfloat(scActorLocals.Load3(local+104u));
    }
    if(wakeCounter<0.2f || wakeCounter<dt) {
        const float4 inverseOrientation=
            float4(-actorOrientation.xyz,actorOrientation.w);
        const float3 localAngular=
            sourceRigidRotate(inverseOrientation,motionAngular);
        linearAcc+=motionLinear;
        angularAcc+=localAngular;
        if(!all(isfinite(linearAcc)) || !all(isfinite(angularAcc)))
            return false;
        const float3 inverseInertia=asfloat(scActorLocals.Load3(local+48u));
        const float3 inertia=float3(
            inverseInertia.x>0.0f?1.0f/inverseInertia.x:1.0f,
            inverseInertia.y>0.0f?1.0f/inverseInertia.y:1.0f,
            inverseInertia.z>0.0f?1.0f/inverseInertia.z:1.0f);
        const float inverseMass=asfloat(scActorLocals.Load(local+28u));
        precise float angularEnergy=(
            angularAcc.x*angularAcc.x*inertia.x+
            angularAcc.y*angularAcc.y*inertia.y+
            angularAcc.z*angularAcc.z*inertia.z)*inverseMass;
        precise float accumulatedLinear=
            linearAcc.x*linearAcc.x+
            linearAcc.y*linearAcc.y+
            linearAcc.z*linearAcc.z;
        const float normalizedEnergy=0.5f*(angularEnergy+accumulatedLinear);
        const float cluster=1.0f+float(actorNumerical.Load(sourceDyActorNumerical(input)+8u));
        const float threshold=cluster*0.005f;
        if(normalizedEnergy>=threshold) {
            linearAcc=0.0f;
            angularAcc=0.0f;
            const float factor=threshold==0.0f
                ?2.0f:min(normalizedEnergy/threshold,2.0f);
            wakeCounter=factor*0.5f*0.4f+dt*(cluster-1.0f);
        }else
            wakeCounter=max(wakeCounter-dt,0.0f);
    }else wakeCounter=max(wakeCounter-dt,0.0f);
    if(wakeCounter==0.0f) {
        linearAcc=0.0f;
        angularAcc=0.0f;
    }
    return all(isfinite(linearAcc)) && all(isfinite(angularAcc)) &&
           isfinite(wakeCounter) && wakeCounter>=0.0f;
}

uint sourceDyPrepAddress(uint index) {
    return arena.Load(p.prepBias+40u)+index*20u;
}

static const uint sourceDyGuManagerBit=0x80000000u;
uint sourceDyPcmEdge(uint pair) {
    const uint source=contactPreps.Load(pair+12u);
    return source<sourceDyGuManagerBit?source:invalidBody;
}
uint sourceDyPrepMaterial(uint pair) {
    return arena.Load(p.prepBias+44u)+contactPreps.Load(pair+8u)*28u;
}
uint sourceDyGuBase() {
    return p.prepBias+arena.Load(p.prepBias+16u);
}
uint sourceDyFrictionMapAddress() {
    const uint offset=sourceDyDeviceAdmission() && p.prepCount!=0u
        ?arena.Load(p.prepBias+28u):0u;
    return offset!=0u?p.prepBias+offset:p.patchBias+p.patchCount*32u;
}
bool sourceDyAuthorGuPatches(uint first,uint count,uint errorAddress) {
    const uint pcmCount=arena.Load(p.prepBias+32u);
    if(first<pcmCount || first>p.patchCount || count>p.patchCount-first) {
        sourceDyTaskErrorOr(errorAddress,65536u);
        return false;
    }
    const uint managers=p.prepBias+arena.Load(p.prepBias+20u);
    const uint explicitBytes=arena.Load(managers)!=0u?0u:pcmCount*24u;
    const uint base=p.prepBias+arena.Load(p.prepBias+24u)+explicitBytes;
    const uint mapped=arena.Load(p.prepBias+28u)!=0u?0x02000000u:0u;
    for(uint i=first;i<first+count;++i) {
        const uint dst=p.patchBias+i*32u;
        const uint src=base+(i-pcmCount)*32u;
        uint4 head=arena.Load4(src);
        head.w|=mapped;
        arena.Store4(dst,head);
        arena.Store4(dst+16u,arena.Load4(src+16u));
    }
    return true;
}
uint sourceDyContactPublicationCount() {
    return (p.resultFrictionOffset-p.resultContactOffset)/4u;
}
static const uint sourceDyLocalNormalRow=0xfffffffeu;
uint sourceDyContactLogicalCount() {
    return sourceDyContactPublicationCount();
}
bool sourceDyNormalStorageValid(uint begin,uint count) {
    return begin==sourceDyLocalNormalRow
        ?count<=4u
        :begin<=p.contactCount && count<=p.contactCount-begin;
}
#include "physx_source_dy_contact_pgs_native.hlsli"

// Sc assigns each response its exact numerical contact window.
bool sourceDyRelocateContact(uint4 desc,uint scratch,uint responseIndex,
                             uint errorAddress,bool exclusive) {
    if((desc.w&255u)!=0u)return true;
    if(desc.x>=p.manifoldCount) {
        sourceDyTaskErrorOr(errorAddress,65536u);
        return false;
    }
    const uint manager=p.manifoldBias+desc.x*24u;
    const uint patchFirst=arena.Load(manager);
    const uint patchCount=arena.Load(manager+4u);
    if(patchCount==0u)return true;
    const uint prepIndex=arena.Load(manager+16u);
    if(prepIndex>=p.prepCount ||
       patchFirst>p.patchCount ||
       patchCount>p.patchCount-patchFirst ||
       (dySinglePatchContact && patchCount!=1u)) {
        sourceDyTaskErrorOr(errorAddress,65536u);
        return false;
    }
    const uint ownerEdge=sourceDyPcmEdge(sourceDyPrepAddress(prepIndex));
    const bool pcm=ownerEdge!=invalidBody;
    const uint reportSlot=sourceDyPatchReportSlot(patchFirst,ownerEdge);
    const uint source=arena.Load(manager+20u);
    const uint exact=arena.Load(manager+12u);
    const uint publicationCount=sourceDyContactPublicationCount();
    if(source>publicationCount || exact>publicationCount-source ||
       (pcm && patchCount!=1u)) {
        sourceDyTaskErrorOr(errorAddress,65536u);
        return false;
    }
    const uint extent=sourceDyResponseExtent(scratch,responseIndex);
    const uint3 prefix=sourceDyContactPrefix(scratch,responseIndex);
    if(prefix.y>publicationCount || exact>publicationCount-prefix.y) {
        sourceDyTaskErrorOr(errorAddress,65536u);
        return false;
    }
    // Publication is compact even when the normal rows are register-owned.
    arena.Store(sourceDyPatchReportAddress(reportSlot)+4u,prefix.y);
    if((extent&0x40000000u)!=0u) {
        if(!exclusive || exact==0u || exact>4u || (!pcm && exact!=1u) ||
           patchCount!=1u ||
           arena.Load(p.patchBias+patchFirst*32u+4u)!=exact) {
            sourceDyTaskErrorOr(errorAddress,65536u);
            return false;
        }
        arena.Store(manager+8u,sourceDyLocalNormalRow);
        return true;
    }
    const uint firstRow=prefix.x;
    if(firstRow>p.contactCount || exact>p.contactCount-firstRow) {
        sourceDyTaskErrorOr(errorAddress,65536u);
        return false;
    }
    arena.Store(manager+8u,firstRow);
    if(pcm) {
        arena.Store(p.patchBias+patchFirst*32u+24u,
                    0x80000000u|firstRow);
        if(firstRow!=source) {
            uint previous;
            arena.InterlockedOr(
                sourceDyPatchReportAddress(reportSlot),
                sourceDyPcmCompacted,previous);
        }
    }else {
        for(uint patch=patchFirst;patch<patchFirst+patchCount;++patch) {
            const uint po=p.patchBias+patch*32u;
            const uint order=arena.Load(po+24u);
            const uint points=arena.Load(po+4u);
            if((order&0x80000000u)!=0u ||
               order>p.orderCount ||
               points>p.orderCount-order) {
                sourceDyTaskErrorOr(errorAddress,65536u);
                return false;
            }
            for(uint j=0u;j<points;++j) {
                const uint address=p.orderBias+(order+j)*4u;
                const uint old=arena.Load(address);
                if(old<source || old-source>=exact) {
                    sourceDyTaskErrorOr(errorAddress,65536u);
                    return false;
                }
                arena.Store(address,firstRow+(old-source));
            }
        }
    }
    return true;
}

// Sc owns task membership. One workgroup colors independent source
// constraints concurrently while preserving per-body greedy precedence.
// Static reservations follow the source descriptor encounter order.
groupshared uint dyNeeded,dyAssigned,dyWave,dyProgress,dyHighest;
groupshared uint dyNextWave,dySerial;
groupshared uint dyReuseColors,dyRetainedPartitionEnd;
groupshared uint dySingletonPartitions,dyPreparationError;
groupshared uint dyInactiveMotionCount;
groupshared uint dyPartitionTileCount,dyPartitionTileBase;
groupshared uint dyPackedTaskCount,dyPackedTileCount,dyCompactTaskCount;
groupshared uint dyHubA,dyHubB,dyHubMask,dyOwnedCandidates;
groupshared uint dyCapacityScan[128];

// The resident source token has one authoritative decoding rule for
// colored and scalar tasks.
bool sourceDyExpandDescriptor(uint token,uint extent,uint responseIndex,
                              uint sourceCount,uint sourceTable,
                              uint errorAddress,out uint4 desc) {
    const uint kind=token>>30u;
    const uint index=token&0x3fffffffu;
    if(kind==3u && FYZZXYZZY_DY_STAGE!=6) {
        const uint seedOffset=sourceDyDeviceAdmission() && p.prepCount!=0u
            ?arena.Load(p.prepBias+20u):0u;
        const uint seeds=p.prepBias+seedOffset;
        const uint candidateCount=seedOffset!=0u?arena.Load(seeds+8u):p.manifoldCount;
        const uint admissionWord=sourceDyDeviceAdmission() && p.prepCount!=0u
            ?arena.Load(p.prepBias+60u):0u;
        const bool edgeToken=(admissionWord&2u)!=0u;
        uint4 identity=uint4(invalidBody,invalidBody,invalidBody,invalidBody);
        uint admission=0u;
        if(admissionWord!=0u) {
            const uint scratch=arena.Load(p.integrationBias+28u);
            const uint orderOffset=arena.Load(scratch+40u);
            const uint base=admissionWord&~3u;
            if(orderOffset==0u || responseIndex>=arena.Load(p.integrationBias+20u)) {
                sourceDyTaskErrorOr(errorAddress,65536u);
                return false;
            }
            const uint edge=scIslandWork.Load(p.taskBias+orderOffset+responseIndex*4u);
            if(base>=p.taskBias || edge>=(p.taskBias-base)/24u) {
                sourceDyTaskErrorOr(errorAddress,65536u);
                return false;
            }
            admission=base+edge*24u;
            identity=scIslandWork.Load4(admission);
            if((edgeToken?identity.y:identity.x)!=index) {
                sourceDyTaskErrorOr(errorAddress,65536u);
                return false;
            }
        }
        // Explicit and legacy dense numerical tables retain encounter order.
        const uint candidate=edgeToken?identity.x:index;
        if(candidate>=candidateCount) {
            sourceDyTaskErrorOr(errorAddress,1048576u);
            return false;
        }
        uint managerIndex=candidate;
        uint manager=p.manifoldBias+managerIndex*24u;
        if(seedOffset!=0u) {
            uint2 gu=arena.Load2(seeds);
            const bool mapless=(gu.x&0x80000000u)!=0u;
            gu.x&=0x7fffffffu;
            const uint edgeCount=arena.Load(seeds+12u);
            const uint mapCount=mapless?0u:edgeCount!=0u?edgeCount:candidateCount;
            const uint mapIndex=edgeCount!=0u?(edgeToken?index:identity.y):candidate;
            if(edgeCount!=0u && (admission==0u || mapIndex>=edgeCount)) {
                sourceDyTaskErrorOr(errorAddress,65536u);
                return false;
            }
            const bool deviceSlots=(arena.Load(p.integrationBias+72u)&0x80000000u)!=0u;
            const bool devicePcm=deviceSlots && (extent&0x20000000u)!=0u;
            uint slot;
            if(deviceSlots) {
                if(!mapless || identity.y>=p.prepCount) {
                    sourceDyTaskErrorOr(errorAddress,65536u);
                    return false;
                }
                if(devicePcm)slot=sourceDyContactPrefix(
                    arena.Load(p.integrationBias+28u),responseIndex).z;
                else {
                    const uint source=contactPreps.Load(sourceDyPrepAddress(identity.y)+12u);
                    const uint suffix=source&~sourceDyGuManagerBit;
                    if(source==invalidBody || source<sourceDyGuManagerBit || suffix>=gu.y) {
                        sourceDyTaskErrorOr(errorAddress,65536u);
                        return false;
                    }
                    slot=gu.x+suffix;
                }
            }else slot=mapless?candidate:arena.Load(seeds+16u+mapIndex*4u);
            const uint scheduleIndex=slot&0x7fffffffu;
            const uint prepIndex=(admissionWord&1u)!=0u?identity.y:scheduleIndex;
            // PCM working slots follow admitted responses, not reservation order.
            managerIndex=scheduleIndex;
            if(slot==invalidBody || prepIndex>=p.prepCount ||
               managerIndex>=p.manifoldCount) {
                sourceDyTaskErrorOr(errorAddress,65536u);
                return false;
            }
            manager=p.manifoldBias+managerIndex*24u;
            const uint edge=sourceDyPcmEdge(sourceDyPrepAddress(prepIndex));
            if(devicePcm && edge!=prepIndex) {
                sourceDyTaskErrorOr(errorAddress,65536u);
                return false;
            }
            if(edge==invalidBody) {
                if((slot&0x80000000u)!=0u || scheduleIndex<gu.x ||
                   scheduleIndex-gu.x>=gu.y) {
                    sourceDyTaskErrorOr(errorAddress,65536u);
                    return false;
                }
                const uint source=seeds+16u+mapCount*4u+(scheduleIndex-gu.x)*24u;
                const uint4 head=arena.Load4(source);
                const uint2 tail=arena.Load2(source+16u);
                if(head.y==0u || tail.x!=scheduleIndex) {
                    sourceDyTaskErrorOr(errorAddress,65536u);
                    return false;
                }
                arena.Store4(manager,head);
                arena.Store2(manager+16u,uint2(prepIndex,tail.y));
                if(!sourceDyAuthorGuPatches(head.x,head.y,errorAddress))return false;
            }else {
                // Working patch ordinals are independent of persistent seed slots.
                uint patch=scheduleIndex,begin=0u;
                if(gu.x==0u) {
                    if(prepIndex>=gu.y) {
                        sourceDyTaskErrorOr(errorAddress,65536u);
                        return false;
                    }
                    const uint explicitManager=seeds+16u+mapCount*4u+prepIndex*24u;
                    const uint2 identity=arena.Load2(explicitManager);
                    const uint2 address=arena.Load2(explicitManager+16u);
                    if(identity.y!=1u || address.x!=prepIndex) {
                        sourceDyTaskErrorOr(errorAddress,65536u);
                        return false;
                    }
                    patch=identity.x;
                    begin=address.y;
                }
                if(patch>=p.patchCount || patch>=arena.Load(p.prepBias+32u)) {
                    sourceDyTaskErrorOr(errorAddress,65536u);
                    return false;
                }
                uint4 head;
                uint retained;
                uint rowOffset=0u;
                [branch]
                if(gu.x!=0u) {
                    const uint seed=arena.Load(p.prepBias+56u)+edge*20u;
                    head=pcmPatchSeeds.Load4(seed);
                    retained=pcmPatchSeeds.Load(seed+16u);
                }else {
                    const uint seed=p.prepBias+arena.Load(p.prepBias+24u)+patch*24u;
                    rowOffset=arena.Load(seed);
                    head=arena.Load4(seed+4u);
                    retained=arena.Load(seed+20u);
                }
                const uint capacity=head.x&255u,anchors=head.x>>8u;
                const uint publicationCount=sourceDyContactPublicationCount();
                if(capacity==0u || capacity>4u || anchors>2u ||
                   begin>publicationCount || capacity>publicationCount-begin) {
                    sourceDyTaskErrorOr(errorAddress,65536u);
                    return false;
                }
                const uint mapped=arena.Load(p.prepBias+28u)!=0u?0x02000000u:0u;
                const uint dst=p.patchBias+patch*32u;
                arena.Store4(dst,uint4(rowOffset,
                    capacity,anchors,head.y|mapped));
                arena.Store4(dst+16u,uint4(head.z,head.w,0u,retained));
                arena.Store4(manager,uint4(patch,1u,invalidBody,0u));
                arena.Store2(manager+16u,uint2(prepIndex,begin));
            }
        }
        if(arena.Load(manager+4u)==0u) {
            desc=uint4(managerIndex,arena.Load(manager),
                       arena.Load(manager+8u),arena.Load(manager+16u));
        }else {
            const uint prepIndex=arena.Load(manager+16u);
            if(prepIndex>=p.prepCount) {
                sourceDyTaskErrorOr(errorAddress,1048576u);
                return false;
            }
            const uint prep=sourceDyPrepAddress(prepIndex);
            uint2 refs=contactPreps.Load2(prep);
            if(any(refs==invalidBody)) {
                sourceDyTaskErrorOr(errorAddress,1048576u);
                return false;
            }
            const bool pendingA=refs.x==0xfffffffdu;
            const bool pendingB=refs.y==0xfffffffdu;
            if(pendingA || pendingB) {
                if(admission==0u) {
                    sourceDyTaskErrorOr(errorAddress,1048576u);
                    return false;
                }
                const uint kind=scIslandWork.Load(admission+20u);
                const uint2 endpoints=(kind&4u)!=0u?identity.wz:identity.zw;
                if((pendingA && endpoints.x>=p.bodyCount) ||
                   (pendingB && endpoints.y>=p.bodyCount)) {
                    sourceDyTaskErrorOr(errorAddress,1048576u);
                    return false;
                }
                // Unresolved endpoints are the only operands that name numerical rows.
                const uint aFlags=sourceDyIntegrationFlags(pendingA?endpoints.x:0u);
                const uint bFlags=sourceDyIntegrationFlags(pendingB?endpoints.y:0u);
                if((pendingA && (aFlags&1u)==0u) ||
                   (pendingB && (bFlags&1u)==0u)) {
                    sourceDyTaskErrorOr(errorAddress,1048576u);
                    return false;
                }
                if(pendingA)refs.x=(endpoints.x<<2u)|1u;
                if(pendingB)refs.y=(endpoints.y<<2u)|1u;
            }
            const uint edge=sourceDyPcmEdge(prep);
            if(edge!=invalidBody) {
                // Numerical patch slots and persistent Sc witnesses have independent addresses.
                if(edge>=arena.Load(p.prepBias+36u)) {
                    sourceDyTaskErrorOr(errorAddress,65536u);
                    return false;
                }
                const uint source=p.pcmBias+edge*84u;
                const uint packed=pcmContacts.Load(source+4u);
                const uint emitted=(packed>>10u)&7u;
                const uint sourceBegin=arena.Load(manager+20u);
                const uint numericalBegin=arena.Load(manager+8u);
                const uint admitted=arena.Load(manager+12u);
                const uint patchIndex=arena.Load(manager);
                const bool singlePatch=arena.Load(manager+4u)==1u &&
                    patchIndex<p.patchCount;
                if(!singlePatch) {
                    sourceDyTaskErrorOr(errorAddress,65536u);
                    return false;
                }
                const uint patch=p.patchBias+patchIndex*32u;
                const uint capacity=arena.Load(patch+4u);
                const uint publicationCount=sourceDyContactPublicationCount();
                if(pcmContacts.Load(source)!=edge ||
                   ((packed>>3u)&7u)!=0u ||
                   (sourceDyDeviceAdmission() &&
                    (extent&0x80000000u)==0u) ||
                   ((extent&0x80000000u)!=0u && (extent&7u)!=emitted) ||
                   emitted>capacity || emitted>4u ||
                   sourceBegin>publicationCount ||
                   capacity>publicationCount-sourceBegin ||
                   (sourceDyDeviceAdmission() &&
                    numericalBegin!=invalidBody && numericalBegin!=sourceBegin) ||
                   (admitted!=0u && admitted!=emitted)) {
                    sourceDyTaskErrorOr(errorAddress,65536u);
                    return false;
                }
                // The preparation record retains its stable patch identity.
                if(numericalBegin==invalidBody)
                    arena.Store(manager+8u,sourceBegin);
                if(admitted==0u) {
                    arena.Store(manager+12u,emitted);
                    arena.Store(patch+4u,emitted);
                }
                arena.Store(patch+24u,0x80000000u|sourceBegin);
                arena.Store(sourceDyPatchReportAddress(sourceDyPatchReportSlot(patchIndex,edge)),
                            sourceDyPcmExtentValid|(emitted<<sourceDyPcmExtentShift));
            } else if(sourceDyDeviceAdmission()) {
                const uint first=arena.Load(manager);
                const uint count=arena.Load(manager+4u);
                const uint contacts=arena.Load(manager+12u);
                if((extent&0x80000000u)==0u ||
                   (extent&255u)!=contacts ||
                   first>p.patchCount || count>p.patchCount-first) {
                    sourceDyTaskErrorOr(errorAddress,65536u);
                    return false;
                }
                for(uint i=0u;i<count;++i)
                    arena.Store(sourceDyPatchReportAddress(
                        sourceDyPatchReportSlot(first+i,invalidBody)),0u);
            }
            const uint refA=refs.x;
            const uint refB=refs.y;
            const bool dynamicA=(refA&3u)==1u;
            const bool dynamicB=(refB&3u)==1u;
            const uint ordinalA=dynamicA?(refA>>2u):
                (refA&3u)==3u?invalidBody:
                arena.Load(p.prepBias+refA+76u);
            const uint ordinalB=dynamicB?(refB>>2u):
                (refB&3u)==3u?invalidBody:
                arena.Load(p.prepBias+refB+76u);

            desc=uint4(managerIndex,ordinalA,ordinalB,
                       (dynamicA?0x100u:0u)|
                       (dynamicB?0x200u:0u));
        }
    }else if(kind==2u && FYZZXYZZY_DY_STAGE!=1 && !dySinglePatchContact) {
        if(index>=p.rowCount) {
            sourceDyTaskErrorOr(errorAddress,1048576u);
            return false;
        }
        const uint table=sourceDyJointTable();
        if(table==0u) {
            sourceDyTaskErrorOr(errorAddress,1048576u);
            return false;
        }
        const uint admission=arena.Load(p.integrationBias+92u);
        if(admission!=0u) {
            // The graph owns endpoint projection and stable constraint identity.
            const uint4 identity=scIslandWork.Load4(admission+index*24u);
            const uint source=sourceDyCanonicalJointGeometry(identity.y);
            if(identity.x!=index || source==invalidBody) {
                sourceDyTaskErrorOr(errorAddress,1048576u);
                return false;
            }
            const uint count=sourceDyJointCount(jointSources.Load(source+140u));
            if(count==0u) {
                sourceDyTaskErrorOr(errorAddress,1048576u);
                return false;
            }
            desc=uint4(index,identity.zw,count|
                (identity.z!=invalidBody?0x100u:0u)|(identity.w!=invalidBody?0x200u:0u));
        }else desc=uint4(index,jointSources.Load3(table+index*24u));
    }else if(kind==0u && FYZZXYZZY_DY_STAGE!=1 && !dySinglePatchContact) {
        if(token>=sourceCount) {
            sourceDyTaskErrorOr(errorAddress,1048576u);
            return false;
        }
        desc=arena.Load4(sourceTable+4u+token*16u);
    }else {
        sourceDyTaskErrorOr(errorAddress,1048576u);
        return false;
    }
    return true;
}

bool sourceDyResidentColor() {
    return (p.launchControl&0x0c00000fu)==0x0c000008u;
}
uint sourceDyRetainedTask(uint taskId) {
    const uint taskCapacity=arena.Load(p.integrationBias+24u);
    return p.resultTaskOffset+taskCapacity*4u+taskId*20u;
}
uint sourceDyWideTaskHeader(uint scratch) {
    return p.writebackBias+arena.Load(scratch+36u)+8u;
}
uint sourceDyWideTaskList() {
    return p.resultTaskOffset+arena.Load(p.integrationBias+24u)*24u;
}
// The low 31 bits retain the prior task count for independent color
// validation. Only the high bit rejects reuse of the shared tile pool.
static const uint dyScheduleRebuildBit=0x80000000u;
void sourceDyRejectScheduleReuse(uint scratch) {
    uint unused;
    arena.InterlockedOr(scratch+32u,dyScheduleRebuildBit,unused);
}
void sourceDyRecordWideTask(uint scratch,uint task,uint errorAddress) {
    const uint header=sourceDyWideTaskHeader(scratch);
    uint index;
    arena.InterlockedAdd(header,1u,index);
    if(index>=arena.Load(header+4u)) {
        sourceDyTaskErrorOr(errorAddress,0x02000000u);
        sourceDyRejectScheduleReuse(scratch);
        return;
    }
    arena.Store(sourceDyWideTaskList()+index*4u,task);
}
void sourceDyInitializeColorState(uint4 desc,uint bodyState,uint colors,uint i) {
    const bool da=(desc.w&0x100u)!=0u;
    const bool db=(desc.w&0x200u)!=0u;
    // Constraint endpoints are authoritative even when a solver
    // task omits a body from its integration writeback ordinal list.
    uint unused;
    if(da) {
        const uint state=bodyState+desc.y*12u;
        arena.InterlockedExchange(state,0u,unused);
        arena.InterlockedExchange(state+4u,0u,unused);
    }
    if(db) {
        const uint state=bodyState+desc.z*12u;
        arena.InterlockedExchange(state,0u,unused);
        arena.InterlockedExchange(state+4u,0u,unused);
    }
    arena.Store(colors+i*4u,0xffffffffu);
}
// Narrow scatter slots temporarily hold source ordinals. Final
// descriptors are in active-lane order, with run metadata at the head.
static const uint dyOwnedWidth=8u;
static const uint dyOwnedMask=255u;
static const uint dyOwnedLengthMax=0x3fffu;
static const uint dyOwnedScatter=0x80000000u;

uint sourceDyOwnedEndpoint(uint bodyState,uint ordinal,uint stamp) {
    const uint word=arena.Load(bodyState+ordinal*12u+4u);
    return (word&~7u)==stamp?word&7u:invalidBody;
}

bool sourceDyExtendOwnedColor(uint raw,uint indices[dyOwnedWidth],
                              uint width,uint bodyState,uint stamp,
                              out uint permutation,out uint active) {
    permutation=0u;
    active=0u;
    uint assigned=0u;
    for(uint j=0u;j<width;++j) {
        const uint4 desc=arena.Load4(raw+indices[j]*16u);
        uint a=invalidBody,b=invalidBody;
        if((desc.w&0x100u)!=0u)
            a=sourceDyOwnedEndpoint(bodyState,desc.y,stamp);
        if((desc.w&0x200u)!=0u)
            b=sourceDyOwnedEndpoint(bodyState,desc.z,stamp);
        if(a!=invalidBody && b!=invalidBody && a!=b)return false;
        const uint owner=a!=invalidBody?a:b;
        if(owner==invalidBody)continue;
        if((active&(1u<<owner))!=0u)return false;
        active|=1u<<owner;
        assigned|=1u<<j;
        permutation|=j<<(3u*owner);
    }
    for(uint j=0u;j<width;++j) {
        if((assigned&(1u<<j))!=0u)continue;
        const uint owner=uint(firstbitlow(~active));
        active|=1u<<owner;
        permutation|=j<<(3u*owner);
    }
    return true;
}

void sourceDyCommitOwnedColor(uint begin,uint raw,uint colors,
                              uint indices[dyOwnedWidth],uint bodyState,
                              uint stamp,uint permutation,uint active,
                              bool retained) {
    uint rank=0u;
    for(uint remaining=active;remaining!=0u;remaining&=remaining-1u) {
        const uint owner=uint(firstbitlow(remaining));
        const uint j=(permutation>>(3u*owner))&7u;
        const uint source=indices[j];
        uint4 desc=arena.Load4(raw+source*16u);
        if((desc.w&0x100u)!=0u)
            arena.Store(bodyState+desc.y*12u+4u,stamp|owner);
        if((desc.w&0x200u)!=0u)
            arena.Store(bodyState+desc.z*12u+4u,stamp|owner);
        if(rank==0u)desc.w|=active<<10u;
        arena.Store4(p.descriptorBias+(begin+rank)*16u,desc);
        if(retained)arena.Store(colors+source*4u,begin+rank);
        ++rank;
    }
}

void sourceDyFinishOwnedRun(uint begin,uint length) {
    if(length<2u)return;
    const uint slot=p.descriptorBias+begin*16u+12u;
    arena.Store(slot,arena.Load(slot)|(length<<18u));
}

void sourceDyBuildOwnedRuns(uint first,uint partitionFirst,uint partitionEnd,
                            uint bodyState,uint raw,uint colors,bool retained) {
    uint begin=first,runBegin=first,runStart=partitionFirst;
    bool running=false;
    for(uint color=partitionFirst;color<partitionEnd;++color) {
        const uint slot=p.partitionBias+color*4u;
        const uint encoded=arena.Load(slot);
        const bool narrow=(encoded&dyOwnedScatter)!=0u;
        const uint end=encoded&~dyOwnedScatter;
        const uint width=end-begin;
        if(!narrow) {
            if(running)sourceDyFinishOwnedRun(runBegin,color-runStart);
            running=false;
            begin=end;
            continue;
        }
        arena.Store(slot,end);
        uint indices[dyOwnedWidth];
        for(uint j=0u;j<width;++j)
            indices[j]=arena.Load(p.descriptorBias+(begin+j)*16u);
        uint stamp=0x80000000u|((runStart-partitionFirst)<<3u);
        uint permutation=0u,active=0u;
        bool extends=false;
        if(running && color-runStart<dyOwnedLengthMax)
            extends=sourceDyExtendOwnedColor(raw,indices,width,bodyState,
                                             stamp,permutation,active);
        if(!extends) {
            if(running)sourceDyFinishOwnedRun(runBegin,color-runStart);
            running=false;
            if(width>=2u && color+1u<partitionEnd &&
               (arena.Load(p.partitionBias+(color+1u)*4u)&dyOwnedScatter)!=0u) {
                runBegin=begin;runStart=color;running=true;
                stamp=0x80000000u|((color-partitionFirst)<<3u);
                active=(1u<<width)-1u;
                permutation=0u;
                for(uint owner=0u;owner<width;++owner)
                    permutation|=owner<<(3u*owner);
            }
        }
        if(running)
            sourceDyCommitOwnedColor(begin,raw,colors,indices,bodyState,
                                     stamp,permutation,active,retained);
        else {
            for(uint j=0u;j<width;++j) {
                const uint source=indices[j];
                arena.Store4(p.descriptorBias+(begin+j)*16u,
                             arena.Load4(raw+source*16u));
                if(retained)arena.Store(colors+source*4u,begin+j);
            }
        }
        begin=end;
    }
    if(running)
        sourceDyFinishOwnedRun(runBegin,partitionEnd-runStart);
}

void sourceDyPartitionTask(uint taskId,uint scratch,uint errorAddress,
                           uint lane) {
    const uint4 views=arena.Load4(scratch);
    const bool sourceDescriptors=views.x==24u || views.x==64u;
    const uint descriptorCapacity=arena.Load(p.integrationBias+20u);
    const uint colors=scratch+views.y;
    const uint bodyState=scratch+views.w;
    const uint raw=sourceDyResidentColor()
        ?colors+descriptorCapacity*4u:sourceDescriptors
            ?bodyState-descriptorCapacity*16u:scratch+views.x;
    const uint task=p.taskBias+taskId*36u;
    const uint4 ranges=sourceDyTaskLoad4(task);
    const uint first=ranges.x,last=ranges.y;
    const uint partitionFirst=ranges.z,partitionCapacity=ranges.w;
    if(lane==0u &&
       (last<first || last>descriptorCapacity ||
        partitionCapacity<partitionFirst ||
        partitionCapacity-partitionFirst!=last-first ||
        partitionCapacity>p.partitionCount))
        sourceDyTaskErrorOr(errorAddress,1048576u);
    AllMemoryBarrierWithGroupSync();
    if(sourceDyTaskLoad(errorAddress)!=0u)return;
    if(views.x==64u && arena.Load(scratch+48u)!=0u) {
        const uint2 bodyRange=sourceDyTaskLoad2(task+16u);
        if(lane==0u &&
           (bodyRange.x>bodyRange.y || bodyRange.y>p.bodyCount))
            sourceDyTaskErrorOr(errorAddress,8u);
        for(uint i=bodyRange.x+lane;
            i<bodyRange.y && i<p.bodyCount;i+=128u)
            if(sourceDyBodyOrdinal(i)>=p.bodyCount)
                sourceDyTaskErrorOr(errorAddress,8u);
        AllMemoryBarrierWithGroupSync();
        if(sourceDyTaskLoad(errorAddress)!=0u)return;
    }
    const uint count=last-first;
    const bool residentColor=sourceDyResidentColor();
    if(lane==0u) {
        dyReuseColors=0u;
        dyRetainedPartitionEnd=0u;
        if(residentColor) {
            const uint header=p.taskBias-arena.Load(scratch+24u);
            uint previousCount;
            arena.InterlockedOr(scratch+32u,0u,previousCount);
            previousCount&=~dyScheduleRebuildBit;
            if(previousCount==scIslandWork.Load(header+4u) &&
               taskId<previousCount && partitionFirst==first) {
                const uint record=sourceDyRetainedTask(taskId);
                const uint4 old=arena.Load4(record);
                const uint2 bodyRange=sourceDyTaskLoad2(task+16u);
                const uint end=arena.Load(record+16u);
                if(all(old==uint4(first,last,bodyRange)) &&
                   end>=partitionFirst && end<=partitionCapacity &&
                   (count==0u || end>partitionFirst)) {
                    dyReuseColors=1u;
                    dyRetainedPartitionEnd=end;
                }
            }
        }
        dyNeeded=0u;dyAssigned=0u;dyWave=0u;dyHighest=0u;
        dyNextWave=0u;dySerial=0u;
    }
    AllMemoryBarrierWithGroupSync();
    // The native Sc path transfers only encounter-order manager/joint
    // identities. Expand source descriptors from the existing resident
    // contact prep and joint-row records before partition coloring.
    const uint sourceTable=scratch+views.x+
        (views.x==64u?0u:descriptorCapacity*4u);
    const uint sourceCount=sourceDescriptors?arena.Load(sourceTable):0u;
    const bool compareEndpoints=dyReuseColors!=0u;
    if(residentColor)GroupMemoryBarrierWithGroupSync();
    const bool deviceAdmission=sourceDyDeviceAdmission();
    uint needed=0u;
    for(uint i=first+lane;i<last;i+=128u) {
        uint4 desc;
        uint retainedDestination=invalidBody;
        if(sourceDescriptors) {
            const uint token=sourceDyResponseToken(scratch,colors,i);
            if(!sourceDyExpandDescriptor(
                    token,sourceDyResponseExtent(scratch,i),i,
                    sourceCount,sourceTable,errorAddress,desc))
                continue;
            if(compareEndpoints) {
                const uint4 prior=arena.Load4(raw+i*16u);
                const uint destination=arena.Load(colors+i*4u);
                if(any(prior.yz!=desc.yz) || ((prior.w^desc.w)&0x300u)!=0u ||
                   destination<first || destination>=last) {
                    uint unused;
                    InterlockedAnd(dyReuseColors,0u,unused);
                } else if(any(prior!=desc)) {
                    retainedDestination=destination;
                }
                if(any(prior!=desc))arena.Store4(raw+i*16u,desc);
            } else {
                arena.Store4(raw+i*16u,desc);
            }
        }else desc=arena.Load4(raw+i*16u);
        const bool da=(desc.w&0x100u)!=0u;
        const bool db=(desc.w&0x200u)!=0u;
        if((desc.w&~0x3ffu)!=0u || (!da && !db) ||
           (da && desc.y>=p.bodyCount) ||
           (db && desc.z>=p.bodyCount)) {
            sourceDyTaskErrorOr(errorAddress,1048576u);
            continue;
        }
        const uint rowCount=desc.w&255u;
        if(rowCount!=0u) {
            if(!sourceDyJointExtentValid(desc.x,rowCount)) {
                sourceDyTaskErrorOr(errorAddress,1u);
                continue;
            }
            bool invalidCoefficient=false;
            const uint jointTable=sourceDyJointTable();
            if(jointTable!=0u && !sourceDyCanonicalJoints()) {
                const uint source=sourceDyJointSource(desc.x,jointTable);
                if(source==invalidBody) {
                    sourceDyTaskErrorOr(errorAddress,1048576u);
                    continue;
                }
                const uint flags=jointSources.Load(source+8u);
                if((flags&255u)!=rowCount) {
                    sourceDyTaskErrorOr(errorAddress,1048576u);
                    continue;
                }
            }
            for(uint row=0u;jointTable==0u && row<rowCount;++row) {
                const uint address=p.distanceBias+(desc.x+row)*64u;
                const uint biased=arena.Load(address+48u);
                const uint unbiased=arena.Load(address+52u);
                if((biased&0x7f800000u)==0x7f800000u ||
                   (unbiased&0x7f800000u)==0x7f800000u) {
                    invalidCoefficient=true;
                    break;
                }
            }
            if(invalidCoefficient) {
                sourceDyTaskErrorOr(errorAddress,2u);
                continue;
            }
        }
        if(deviceAdmission &&
           !sourceDyRelocateContact(desc,scratch,i,errorAddress,
               last-first==1u &&
               sourceDyTaskLoad(task+20u)>sourceDyTaskLoad(task+16u) &&
               sourceDyTaskLoad(task+20u)-sourceDyTaskLoad(task+16u)<=2u))
            continue;
        // Unchanged descriptors retain their numerical slots. Changed
        // topology triggers a complete recolor of the task.
        if(retainedDestination!=invalidBody) {
            const uint destination=p.descriptorBias+retainedDestination*16u;
            const uint execution=arena.Load(destination+12u)&~0x3ffu;
            arena.Store4(destination,uint4(desc.xyz,desc.w|execution));
        }
        if(!compareEndpoints && count>1u) {
            sourceDyInitializeColorState(desc,bodyState,colors,i);
            needed+=uint(da && db);
        }
    }
    if(needed!=0u)InterlockedAdd(dyNeeded,needed);
    AllMemoryBarrierWithGroupSync();
    if(sourceDyTaskLoad(errorAddress)!=0u)return;
    if(dyReuseColors!=0u) {
        if(lane==0u)sourceDyTaskStore(task+12u,dyRetainedPartitionEnd);
        return;
    }
    if(residentColor && lane==0u)sourceDyRejectScheduleReuse(scratch);
    if(count==1u) {
        // A single constraint owns its entire partition and requires
        // no conflict-mask coloring or cross-lane prefix scan.
        if(lane==0u) {
            const uint4 desc=arena.Load4(raw+first*16u);
            arena.Store4(p.descriptorBias+first*16u,desc);
            arena.Store(p.partitionBias+partitionFirst*4u,last);
            arena.Store(colors+first*4u,residentColor?first:0u);
            sourceDyTaskStore(task+12u,partitionFirst+1u);
        }
        return;
    }

    // Only a rejected retained schedule still needs an initialization pass.
    if(compareEndpoints) {
        uint needed=0u;
        for(uint i=first+lane;i<last;i+=128u) {
            const uint4 desc=arena.Load4(raw+i*16u);
            sourceDyInitializeColorState(desc,bodyState,colors,i);
            needed+=uint((desc.w&0x300u)==0x300u);
        }
        if(needed!=0u)InterlockedAdd(dyNeeded,needed);
        AllMemoryBarrierWithGroupSync();
    }

    // A hub's dynamic/dynamic color is its encounter rank.
    bool mixedHub=false;
    if(dyNeeded>=32u) {
        if(lane==0u) {
            dyHubA=0xffffffffu;
            dyHubB=0xffffffffu;
            dyHubMask=3u;
            for(uint i=first;i<last;++i) {
                const uint4 desc=arena.Load4(raw+i*16u);
                if((desc.w&0x300u)==0x300u) {
                    dyHubA=desc.y;
                    dyHubB=desc.z;
                    break;
                }
            }
        }
        AllMemoryBarrierWithGroupSync();
        // Contiguous lane ranges admit one encounter-order prefix per
        // lane, independent of the native subgroup width.
        const uint chunk=(count+127u)/128u;
        const uint begin=first+min(count,lane*chunk);
        const uint end=begin+min(chunk,last-begin);
        uint common=3u,dynamicCount=0u;
        for(uint i=begin;i<end && common!=0u;++i) {
            const uint4 desc=arena.Load4(raw+i*16u);
            if((desc.w&0x300u)!=0x300u)continue;
            ++dynamicCount;
            if(desc.y!=dyHubA && desc.z!=dyHubA)common&=~1u;
            if(desc.y!=dyHubB && desc.z!=dyHubB)common&=~2u;
        }
        dyCapacityScan[lane]=dynamicCount;
        InterlockedAnd(dyHubMask,common);
        AllMemoryBarrierWithGroupSync();
        if(dyHubMask!=0u) {
            if(dyNeeded==count) {
                // All edges conflict at the common endpoint. Encounter
                // order already gives the final singleton partitions.
                for(uint i=first+lane;i<last;i+=128u) {
                    const uint4 desc=arena.Load4(raw+i*16u);
                    arena.Store4(p.descriptorBias+i*16u,desc);
                    arena.Store(p.partitionBias+(partitionFirst+i-first)*4u,i+1u);
                    if(residentColor)arena.Store(colors+i*4u,i);
                }
                if(lane==0u)
                    sourceDyTaskStore(task+12u,partitionCapacity);
                return;
            } else {
                mixedHub=true;
                // Prefix dynamic ranks; the complement is the static
                // encounter rank. Partition slots hold the static list
                // until reservations have been assigned.
                [unroll]
                for(uint step=1u;step<128u;step<<=1u) {
                    const uint prior=lane>=step?dyCapacityScan[lane-step]:0u;
                    GroupMemoryBarrierWithGroupSync();
                    dyCapacityScan[lane]+=prior;
                    GroupMemoryBarrierWithGroupSync();
                }
                uint color=dyCapacityScan[lane]-dynamicCount;
                uint staticRank=begin-first-color;
                const uint hub=(dyHubMask&1u)!=0u?dyHubA:dyHubB;
                for(uint i=begin;i<end;++i) {
                    const uint4 desc=arena.Load4(raw+i*16u);
                    if((desc.w&0x300u)!=0x300u) {
                        arena.Store(p.partitionBias+(partitionFirst+staticRank)*4u,i);
                        ++staticRank;
                        continue;
                    }
                    arena.Store(colors+i*4u,color);
                    const uint spoke=desc.y==hub?desc.z:desc.y;
                    if(spoke!=hub) {
                        uint unused;
                        arena.InterlockedMax(bodyState+spoke*12u+4u,
                                              color+1u,unused);
                    }
                    ++color;
                }
                if(lane==0u) {
                    arena.Store(bodyState+hub*12u+4u,dyNeeded);
                    dyHighest=dyNeeded;
                    dyAssigned=dyNeeded;
                }
            }
        }
    }
    AllMemoryBarrierWithGroupSync();
    while(dyAssigned<dyNeeded) {
        // Rollover retires the old masks during priority initialization.
        const bool resetMask=dyNextWave!=0u;
        if(lane==0u)dyProgress=0u;
        // A source-index priority preserves greedy partition ordering.
        for(uint i=first+lane;i<last;i+=128u) {
            if(arena.Load(colors+i*4u)!=0xffffffffu)continue;
            const uint4 desc=arena.Load4(raw+i*16u);
            if((desc.w&0x300u)!=0x300u)continue;
            uint unused;
            arena.InterlockedExchange(bodyState+desc.y*12u+8u,
                                       0xffffffffu,unused);
            arena.InterlockedExchange(bodyState+desc.z*12u+8u,
                                       0xffffffffu,unused);
            if(resetMask) {
                arena.InterlockedExchange(bodyState+desc.y*12u,0u,unused);
                arena.InterlockedExchange(bodyState+desc.z*12u,0u,unused);
            }
        }
        AllMemoryBarrierWithGroupSync();
        for(uint i=first+lane;i<last;i+=128u) {
            if(arena.Load(colors+i*4u)!=0xffffffffu)continue;
            const uint4 desc=arena.Load4(raw+i*16u);
            if((desc.w&0x300u)!=0x300u)continue;
            const uint a=bodyState+desc.y*12u;
            const uint b=bodyState+desc.z*12u;
            if((arena.Load(a)|arena.Load(b))==0xffffffffu)continue;
            const uint priority=i;
            uint unused;
            arena.InterlockedMin(a+8u,priority,unused);
            arena.InterlockedMin(b+8u,priority,unused);
        }
        AllMemoryBarrierWithGroupSync();
        uint progress=0u,highest=0u;
        for(uint i=first+lane;i<last;i+=128u) {
            if(arena.Load(colors+i*4u)!=0xffffffffu)continue;
            const uint4 desc=arena.Load4(raw+i*16u);
            if((desc.w&0x300u)!=0x300u)continue;
            const uint a=bodyState+desc.y*12u;
            const uint b=bodyState+desc.z*12u;
            const uint priority=i;
            if(arena.Load(a+8u)!=priority ||
               arena.Load(b+8u)!=priority)continue;
            const uint maskA=arena.Load(a),maskB=arena.Load(b);
            const uint available=~(maskA|maskB);
            if(available==0u)continue;
            const uint bit=firstbitlow(available);
            const uint value=dyWave+bit;
            if(value>=count) {
                sourceDyTaskErrorOr(errorAddress,1048576u);
                continue;
            }
            const uint mask=1u<<bit;
            // Both priorities name this edge; no other winner owns
            // either endpoint during this round.
            arena.Store(a,maskA|mask);
            arena.Store(b,maskB|mask);
            arena.Store(a+4u,max(arena.Load(a+4u),value+1u));
            arena.Store(b+4u,max(arena.Load(b+4u),value+1u));
            arena.Store(colors+i*4u,value);
            highest=max(highest,value+1u);
            ++progress;
        }
        if(progress!=0u) {
            InterlockedMax(dyHighest,highest);
            InterlockedAdd(dyProgress,progress);
        }
        AllMemoryBarrierWithGroupSync();
        if(lane==0u) {
            if(dyProgress==0u) {
                dyWave+=32u;
                dyNextWave=1u;
            } else {
                dyNextWave=0u;
                dyAssigned+=dyProgress;
                // A source-ordered chain exposes little independent
                // work. Continue its exact greedy prefix in one lane
                // instead of imposing a barrier for every next edge.
                if(dyNeeded>=256u && dyProgress*16u<dyNeeded)
                    dySerial=1u;
            }
            if(dyWave>=count && dyAssigned<dyNeeded)
                sourceDyTaskErrorOr(errorAddress,1048576u);
        }
        AllMemoryBarrierWithGroupSync();
        if(sourceDyTaskLoad(errorAddress)!=0u)return;
        if(dySerial!=0u)break;
    }
    if(dySerial!=0u) {
        if(lane==0u) {
            while(dyAssigned<dyNeeded) {
                for(uint i=first;i<last;++i) {
                    if(arena.Load(colors+i*4u)!=0xffffffffu)continue;
                    const uint4 desc=arena.Load4(raw+i*16u);
                    if((desc.w&0x300u)!=0x300u)continue;
                    const uint a=bodyState+desc.y*12u;
                    const uint b=bodyState+desc.z*12u;
                    const uint available=~(arena.Load(a)|arena.Load(b));
                    if(available==0u)continue;
                    const uint bit=firstbitlow(available);
                    const uint value=dyWave+bit;
                    if(value>=count) {
                        sourceDyTaskErrorOr(errorAddress,1048576u);
                        break;
                    }
                    const uint mask=1u<<bit;
                    arena.Store(a,arena.Load(a)|mask);
                    arena.Store(b,arena.Load(b)|mask);
                    arena.Store(a+4u,max(arena.Load(a+4u),value+1u));
                    arena.Store(b+4u,max(arena.Load(b+4u),value+1u));
                    arena.Store(colors+i*4u,value);
                    dyHighest=max(dyHighest,value+1u);
                    ++dyAssigned;
                }
                if(sourceDyTaskLoad(errorAddress)!=0u)break;
                if(dyAssigned==dyNeeded)break;
                dyWave+=32u;
                if(dyWave>=count) {
                    sourceDyTaskErrorOr(errorAddress,1048576u);
                    break;
                }
                for(uint i=first;i<last;++i) {
                    if(arena.Load(colors+i*4u)!=0xffffffffu)continue;
                    const uint4 desc=arena.Load4(raw+i*16u);
                    if((desc.w&0x300u)!=0x300u)continue;
                    arena.Store(bodyState+desc.y*12u,0u);
                    arena.Store(bodyState+desc.z*12u,0u);
                }
            }
        }
        AllMemoryBarrierWithGroupSync();
        if(sourceDyTaskLoad(errorAddress)!=0u)return;
    }
    if(dyNeeded!=count) {
        const uint staticCount=count-dyNeeded;
        const uint scanCount=mixedHub?staticCount:count;
        const bool parallelReservations=staticCount>=128u;
        if(lane==0u)dyProgress=0u;
        // The dynamic masks are dead; count static reservations per body
        // without disturbing its highest dynamic color.
        for(uint j=lane;j<scanCount;j+=128u) {
            const uint i=mixedHub?arena.Load(p.partitionBias+(partitionFirst+j)*4u):first+j;
            if(arena.Load(colors+i*4u)!=invalidBody)continue;
            const uint4 desc=arena.Load4(raw+i*16u);
            const uint body=(desc.w&0x100u)!=0u?desc.y:desc.z;
            const uint state=bodyState+body*12u;
            uint unused;
            arena.InterlockedExchange(state+8u,0u,unused);
            if(parallelReservations && dyNeeded!=0u)
                arena.InterlockedExchange(state,0u,unused);
        }
        AllMemoryBarrierWithGroupSync();
        if(parallelReservations) {
            uint repeated=0u;
            for(uint j=lane;j<scanCount;j+=128u) {
                const uint i=mixedHub?arena.Load(p.partitionBias+(partitionFirst+j)*4u):first+j;
                if(arena.Load(colors+i*4u)!=invalidBody)continue;
                const uint4 desc=arena.Load4(raw+i*16u);
                const uint body=(desc.w&0x100u)!=0u?desc.y:desc.z;
                uint prior;
                arena.InterlockedAdd(bodyState+body*12u,1u,prior);
                repeated+=uint(prior==1u);
            }
            if(repeated!=0u)InterlockedAdd(dyProgress,repeated);
            AllMemoryBarrierWithGroupSync();
            uint highest=0u;
            for(uint j=lane;j<scanCount;j+=128u) {
                const uint i=mixedHub?arena.Load(p.partitionBias+(partitionFirst+j)*4u):first+j;
                if(arena.Load(colors+i*4u)!=invalidBody)continue;
                const uint4 desc=arena.Load4(raw+i*16u);
                const uint body=(desc.w&0x100u)!=0u?desc.y:desc.z;
                const uint state=bodyState+body*12u;
                if(arena.Load(state)!=1u)continue;
                const uint value=arena.Load(state+4u);
                if(value>=count) {
                    sourceDyTaskErrorOr(errorAddress,1048576u);
                    continue;
                }
                arena.Store(colors+i*4u,value);
                highest=max(highest,value+1u);
            }
            if(highest!=0u)InterlockedMax(dyHighest,highest);
            AllMemoryBarrierWithGroupSync();
            if(sourceDyTaskLoad(errorAddress)!=0u)return;
        }
        if(!parallelReservations || dyProgress!=0u) {
            if(lane==0u) {
                uint highest=dyHighest;
                // Repeated endpoints reserve colors in encounter order.
                for(uint j=0u;j<scanCount;++j) {
                    const uint i=mixedHub?arena.Load(p.partitionBias+(partitionFirst+j)*4u):first+j;
                    if(arena.Load(colors+i*4u)!=invalidBody)continue;
                    const uint4 desc=arena.Load4(raw+i*16u);
                    const uint state=bodyState+
                        (((desc.w&0x100u)!=0u)?desc.y:desc.z)*12u;
                    const uint rank=arena.Load(state+8u);
                    const uint value=arena.Load(state+4u)+rank;
                    if(value>=count) {
                        sourceDyTaskErrorOr(errorAddress,1048576u);
                        break;
                    }
                    arena.Store(state+8u,rank+1u);
                    arena.Store(colors+i*4u,value);
                    highest=max(highest,value+1u);
                }
                dyHighest=highest;
            }
            AllMemoryBarrierWithGroupSync();
            if(sourceDyTaskLoad(errorAddress)!=0u)return;
        }
    }
    if(dyHighest==1u) {
        // A single color is already conflict-free in encounter order.
        for(uint i=first+lane;i<last;i+=128u) {
            const uint4 desc=arena.Load4(raw+i*16u);
            arena.Store4(p.descriptorBias+i*16u,desc);
            if(residentColor)arena.Store(colors+i*4u,i);
        }
        if(lane==0u) {
            arena.Store(p.partitionBias+partitionFirst*4u,last);
            sourceDyTaskStore(task+12u,partitionFirst+1u);
        }
        return;
    }
    // Only the admitted colors have histogram entries.
    if(dyHighest>partitionCapacity-partitionFirst) {
        if(lane==0u)sourceDyTaskErrorOr(errorAddress,1048576u);
        return;
    }
    for(uint i=lane;i<dyHighest;i+=128u)
        arena.Store(p.partitionBias+(partitionFirst+i)*4u,0u);
    AllMemoryBarrierWithGroupSync();
    for(uint i=first+lane;i<last;i+=128u) {
        const uint color=arena.Load(colors+i*4u);
        if(color>=dyHighest) {
            sourceDyTaskErrorOr(errorAddress,1048576u);
            continue;
        }
        const uint target=p.partitionBias+(partitionFirst+color)*4u;
        uint unused;
        arena.InterlockedAdd(target,1u,unused);
    }
    AllMemoryBarrierWithGroupSync();
    if(sourceDyTaskLoad(errorAddress)!=0u)return;
    if(lane==0u) {
        uint end=first;
        bool narrowSequence=false;
        dyOwnedCandidates=0u;
        // Convert counts into scatter starts in the same partition slots.
        for(uint i=partitionFirst;i<partitionFirst+dyHighest;++i) {
            const uint address=p.partitionBias+i*4u;
            const uint n=arena.Load(address);
            if(n==0u || n>dyOwnedWidth)narrowSequence=false;
            else if(!narrowSequence && n>=2u &&
                    i+1u<partitionFirst+dyHighest) {
                const uint nextWidth=arena.Load(address+4u);
                narrowSequence=nextWidth!=0u && nextWidth<=dyOwnedWidth;
            }
            if(narrowSequence)dyOwnedCandidates=1u;
            arena.Store(address,end|(narrowSequence?dyOwnedScatter:0u));
            end+=n;
        }
        if(end!=last)
            sourceDyTaskErrorOr(errorAddress,1048576u);
        else
            sourceDyTaskStore(task+12u,partitionFirst+dyHighest);
    }
    AllMemoryBarrierWithGroupSync();
    if(sourceDyTaskLoad(errorAddress)!=0u)return;
    // Each scatter counter finishes at its partition's exact end.
    // Descriptors within a color own distinct responding bodies.
    for(uint i=first+lane;i<last;i+=128u) {
        const uint target=p.partitionBias+
            (partitionFirst+arena.Load(colors+i*4u))*4u;
        uint offset;
        arena.InterlockedAdd(target,1u,offset);
        const bool narrow=(offset&dyOwnedScatter)!=0u;
        offset&=~dyOwnedScatter;
        if(narrow)
            arena.Store(p.descriptorBias+offset*16u,i);
        else {
            arena.Store4(p.descriptorBias+offset*16u,arena.Load4(raw+i*16u));
            if(residentColor)arena.Store(colors+i*4u,offset);
        }
    }
    if(dyOwnedCandidates!=0u) {
        AllMemoryBarrierWithGroupSync();
        if(lane==0u)
            sourceDyBuildOwnedRuns(first,partitionFirst,
                                   partitionFirst+dyHighest,bodyState,
                                   raw,colors,residentColor);
    }
}

// Sc admits immutable joint local frames and static authored poses.
// Rigid endpoints read the same BodyId-resident actor state as PCM contact
// preparation. Dy constructs every 1D Jacobian before source-order PGS.
bool sourceDyJointEndpoint(uint ordinal,bool responding,uint immovableLocal,
                           uint authoredFrame,uint authoredCenter,
                           out float3 actorPosition,out float4 actorAxes,
                           out float3 massCenter,out float mass) {
    actorPosition=0.0f;actorAxes=0.0f;massCenter=0.0f;mass=0.0f;
    uint local=immovableLocal;
    bool residentPose=local!=invalidBody;
    [branch]
    if(ordinal!=invalidBody) {
        if(ordinal>=p.bodyCount)return false;
        const uint input=sourceDyIntegrationRecord(ordinal);
        residentPose=(integrationRecords.Load(input+4u)&128u)!=0u;
        [branch]
        if(responding || residentPose) {
            local=sourceDyIntegrationLocal(input);
            if(local==invalidBody)return false;
            if(responding) {
                mass=asfloat(scActorLocals.Load(local+28u));
                if(!(mass>0.0f) || !isfinite(mass))return false;
            }
        }
    }else if(responding)return false;
    if(residentPose) {
        actorPosition=asfloat(scActorLocals.Load3(local+116u));
        actorAxes=asfloat(scActorLocals.Load4(local+128u));
        const float3 localCenter=asfloat(scActorLocals.Load3(local));
        massCenter=actorPosition+sourceRigidRotate(actorAxes,localCenter);
        return all(isfinite(actorPosition)) && all(isfinite(actorAxes)) &&
               all(isfinite(massCenter));
    }
    actorPosition=asfloat(jointSources.Load3(authoredFrame));
    actorAxes=asfloat(jointSources.Load4(authoredFrame+12u));
    massCenter=asfloat(jointSources.Load3(authoredCenter));
    return all(isfinite(actorPosition)) && all(isfinite(actorAxes)) &&
           all(isfinite(massCenter));
}
SourceDyWorldInertia sourceDyJointInertia(uint ordinal,float mass,SourceDyLaneBodies owned) {
    [branch]
    if(mass>0.0f && ordinal!=invalidBody)
        return sourceDyReadWorldInertia(ordinal,owned);
    return (SourceDyWorldInertia)0;
}
float3 sourceDyApplyJointInertia(SourceDyWorldInertia inertia,float3 angular) {
    return inertia.c0*angular.x+inertia.c1*angular.y+inertia.c2*angular.z;
}
float sourceDyComponent3(float3 v,uint component) {
    return component==0u?v.x:component==1u?v.y:v.z;
}
bool sourceDyPrepareJointGeometry(uint4 desc,uint record,uint endError,
                                  bool retainSingle,SourceDyLaneBodies owned,
                                  inout SourceDyPreparedJoint prepared) {
    uint first=sourceDyJointRowAddress(record);
    const uint admission=arena.Load(p.integrationBias+92u);
    uint source;
    if(admission!=0u) {
        source=sourceDyCanonicalJointGeometry(scIslandWork.Load(admission+desc.x*24u+4u));
        if(source==invalidBody) {
            sourceDyTaskErrorOr(endError,8192u);
            return false;
        }
    }else {
        const uint slot=jointSources.Load(record+16u);
        source=arena.Load(p.integrationBias-8u)+slot*160u;
        if(jointSources.Load(source+144u)!=slot ||
           jointSources.Load(source+148u)!=jointSources.Load(record+20u)) {
            sourceDyTaskErrorOr(endError,8192u);
            return false;
        }
    }
    const uint kind=jointSources.Load(source+140u);
    const uint count=sourceDyJointCount(kind);
    if(count==0u || desc.w!=count) {
        sourceDyTaskErrorOr(endError,8192u);
        return false;
    }
    // Only materialized joints claim arena rows. The relative offset remains
    // valid for the lifetime of the canonical admission table.
    if(!retainSingle && first==invalidBody) {
        const uint capacity=arena.Load(p.integrationBias+88u);
        if(capacity==0u) {
            sourceDyTaskErrorOr(endError,8192u);
            return false;
        }
        uint row;
        jointSources.InterlockedAdd(sourceDyJointTable()+p.rowCount*4u,count,row);
        if(row>capacity || count>capacity-row) {
            sourceDyTaskErrorOr(endError,8192u);
            return false;
        }
        jointSources.Store(record,row);
        first=(p.distanceBias&~1u)+row*52u;
    }
    const float3 localA=asfloat(jointSources.Load3(source));
    const float4 localQA=asfloat(jointSources.Load4(source+12u));
    const float3 localB=asfloat(jointSources.Load3(source+28u));
    const float4 localQB=asfloat(jointSources.Load4(source+40u));
    const uint flags=sourceDyJointFlags(desc,record);
    uint2 immovable=uint2(invalidBody,invalidBody);
    if(admission!=0u && (flags&0x300u)!=0x300u) {
        const uint2 slots=jointSources.Load2(source+152u);
        const uint base=arena.Load(p.integrationBias+48u);
        if(desc.y==invalidBody && slots.x!=invalidBody)immovable.x=base+slots.x*144u;
        if(desc.z==invalidBody && slots.y!=invalidBody)immovable.y=base+slots.y*144u;
    }
    float3 pA,pB,cA,cB;
    float4 qA,qB;
    float mass0,mass1;
    if(!sourceDyJointEndpoint(desc.y,(flags&0x100u)!=0u,immovable.x,
                              source+56u,source+112u,pA,qA,cA,mass0) ||
       !sourceDyJointEndpoint(desc.z,(flags&0x200u)!=0u,immovable.y,
                              source+84u,source+124u,pB,qB,cB,mass1)) {
        sourceDyTaskErrorOr(endError,8192u);
        return false;
    }
     const float3 wA=pA+sourceRigidRotate(qA,localA);
    const float3 wB=pB+sourceRigidRotate(qB,localB);
    const float3 rA=wA-cA,rB=wB-cB;
    const float4 qa=sourceRigidMultiply(qA,localQA);
    const float4 qbRaw=sourceRigidMultiply(qB,localQB);
    const float4 qb=dot(qa,qbRaw)<0.0f?-qbRaw:qbRaw;
    const float3 localError=sourceRigidRotate(float4(-qa.xyz,qa.w),wA-wB);
    const float4 errorQ=sourceRigidMultiply(float4(-qa.xyz,qa.w),qb);
    const float3 va=qa.xyz,vb=qb.xyz;
    const float d=qa.w*qb.w-sourceDyDot3(va,vb);
    const float overlap=qa.w*qb.w+sourceDyDot3(va,vb);
    const float3 c=qa.w*vb+qb.w*va;
    const uint dtOrdinal=mass0>0.0f?desc.y:desc.z;
    [branch]
    if(dtOrdinal>=p.bodyCount) {
        sourceDyTaskErrorOr(endError,8192u);
        return false;
    }
    float3 vA=0.0f,vB=0.0f,omegaA=0.0f,omegaB=0.0f;
    [branch]
    if(desc.y!=invalidBody)sourceDyPreparedVelocity(desc.y,owned,vA,omegaA);
    else if(immovable.x!=invalidBody) {
        vA=asfloat(scActorLocals.Load3(immovable.x+64u));
        omegaA=asfloat(scActorLocals.Load3(immovable.x+76u));
    }
    [branch]
    if(desc.z!=invalidBody)sourceDyPreparedVelocity(desc.z,owned,vB,omegaB);
    else if(immovable.y!=invalidBody) {
        vB=asfloat(scActorLocals.Load3(immovable.y+64u));
        omegaB=asfloat(scActorLocals.Load3(immovable.y+76u));
    }
    const float dt=sourceDyIntegrationSeconds(sourceDyIntegrationRecord(dtOrdinal));
    if(!(dt>0.0f) || !isfinite(dt)) {
        sourceDyTaskErrorOr(endError,8192u);
        return false;
    }
    const float invDt=1.0f/dt;
    // Only rows preceding the final row participate in later projections.
    float3 angularA[dyNativeJointRows-1u],angularB[dyNativeJointRows-1u];
    float projectedError[dyNativeJointRows-1u];
    const float requiredDistance=asfloat(jointSources.Load(source+136u));
    const SourceDyWorldInertia inertiaA=sourceDyJointInertia(desc.y,mass0,owned);
    const SourceDyWorldInertia inertiaB=sourceDyJointInertia(desc.z,mass1,owned);
    [loop]
    for(uint i=0u;i<count;++i) {
        float3 axis=0.0f,angA=0.0f,angB=0.0f;
        float error=0.0f;
        if(kind==0u) {
            precise float3 offset=((cA+rA)-cB)-rB;
            const float norm=sqrt(sourceDyDot3(offset,offset));
            if(!isfinite(norm)) {
                sourceDyTaskErrorOr(endError,8192u);
                return false;
            }
            // Preserve the transverse correction separately from the
            // dominant component when forming the positional residual.
            const float3 a=abs(offset);
            const float major=max(a.x,max(a.y,a.z));
            precise float transverse=a.x>=a.y && a.x>=a.z?a.y*a.y+a.z*a.z:
                a.y>=a.z?a.x*a.x+a.z*a.z:a.x*a.x+a.y*a.y;
            precise float correction=major>0.0f?transverse/(norm+major):0.0f;
            precise float distance=major+correction;
            precise float residual=(major-requiredDistance)+correction;
            axis=distance<1.192092896e-07f
                ?float3(1.0f,0.0f,0.0f):offset/distance;
            angA=cross(rA,axis);
            angB=cross(rB,axis);
            error=residual;
        }else {
            const uint component=i+(kind==4u?1u:0u)+
                (kind==3u && i>=3u?1u:0u);
            error=component<3u?sourceDyComponent3(localError,component):
                -sourceDyComponent3(errorQ.xyz,component-3u);
            if(component<3u) {
                const float3 basis=float3(component==0u?1.0f:0.0f,
                    component==1u?1.0f:0.0f,component==2u?1.0f:0.0f);
                axis=sourceRigidRotate(qa,basis);
                const float3 arm=kind==4u?wB-cA:rA;
                angA=cross(arm,axis);
                angB=cross(rB,axis);
            }else {
                const uint k=component-3u;
                const float3 v=k==0u?float3(d,c.z,-c.y):
                    k==1u?float3(-c.z,d,c.x):float3(c.y,-c.x,d);
                angA=0.5f*(va*sourceDyComponent3(vb,k)+vb*sourceDyComponent3(va,k)+v);
                if(overlap==0.0f) {
                    const float3 basis=float3(k==0u?1.0f:0.0f,
                        k==1u?1.0f:0.0f,k==2u?1.0f:0.0f);
                    angA+=basis*1.1920928955078125e-7f;
                }
                angB=angA;
            }
        }
        float3 ja=sourceDyApplyJointInertia(inertiaA,angA);
        float3 jb=sourceDyApplyJointInertia(inertiaB,angB);
        [loop]
        for(uint j=0u;j<i;++j) {
            const SourceDyJointRow previous=prepared.rows[j];
            const float factor=((mass0+mass1)*sourceDyDot3(axis,previous.axis)+
                sourceDyDot3(ja,previous.ja)+sourceDyDot3(jb,previous.jb))*
                -previous.multiplier;
            axis-=previous.axis*factor;
            angA-=angularA[j]*factor;
            angB-=angularB[j]*factor;
            ja-=previous.ja*factor;
            jb-=previous.jb*factor;
            // Geometry and its error must share the same source projection.
            error-=projectedError[j]*factor;
        }
        const float response=(mass0+mass1)*sourceDyDot3(axis,axis)+
            sourceDyDot3(ja,ja)+sourceDyDot3(jb,jb);
        if(!(response>0.0f) || !isfinite(response)) {
            sourceDyTaskErrorOr(endError,8192u);
            return false;
        }
        if(i+1u<count) {
            projectedError[i]=error;
            angularA[i]=angA;angularB[i]=angB;
        }
        const float velocity=sourceDyDot3(axis,vA-vB)+
            sourceDyDot3(angA,omegaA)-sourceDyDot3(angB,omegaB);
        const float multiplier=-(1.0f/response);
        const float constant=multiplier*(error*invDt+velocity);
        const float unbiased=multiplier*velocity;
        if(!all(isfinite(axis)) || !all(isfinite(ja)) ||
           !all(isfinite(jb)) || !isfinite(constant) ||
           !isfinite(unbiased)) {
            sourceDyTaskErrorOr(endError,8192u);
            return false;
        }
        // Projection consumes the same Jacobians and response as PGS.
        prepared.rows[i].axis=axis;
        prepared.rows[i].ja=ja;
        prepared.rows[i].jb=jb;
        prepared.rows[i].multiplier=multiplier;
        if(retainSingle) {
            prepared.coefficients[i]=uint2(asuint(constant),asuint(unbiased));
            sourceDyWriteJointImpulse(prepared.impulses,i,0.0f);
            prepared.local=true;
        }else {
            const uint row=first+i*52u;
            arena.Store3(row,asuint(axis));
            arena.Store3(row+12u,asuint(ja));
            arena.Store3(row+24u,asuint(jb));
            arena.Store3(row+36u,asuint(float3(constant,unbiased,multiplier)));
            if(!dyWideInitial)arena.Store(row+48u,0u);
        }
    }
    return true;
}

// Host-geometry rows are retained for standalone conformance. Native Sc
// joint rows instead use the source-authored frame payload above.
void prepareJointRows(uint4 desc,uint lane,uint lanes,uint endError,
                      bool retainSingle,SourceDyLaneBodies owned,
                      inout SourceDyPreparedJoint prepared) {
    if(!sourceDyJointExtentValid(desc.x,desc.w) ||
       (desc.y!=invalidBody && desc.y>=p.bodyCount) ||
       (desc.z!=invalidBody && desc.z>=p.bodyCount)) {
        sourceDyTaskErrorOr(endError,4096u);
        return;
    }
    const uint massRow=p.distanceBias+desc.x*64u;
    const uint jointTable=sourceDyJointTable();
    if(jointTable!=0u) {
        if(lane==0u) {
            const uint record=sourceDyJointSource(desc.x,jointTable);
            if(record==invalidBody)
                sourceDyTaskErrorOr(endError,8192u);
            else
                sourceDyPrepareJointGeometry(desc,record,endError,retainSingle,owned,prepared);
        }
        return;
    }
    const float inverseMassA=asfloat(arena.Load(massRow+36u));
    const float inverseMassB=asfloat(arena.Load(massRow+40u));
    float3 va=0.0f,vb=0.0f,wa=0.0f,wb=0.0f;
    if(desc.y!=invalidBody)sourceDyPreparedVelocity(desc.y,owned,va,wa);
    if(desc.z!=invalidBody)sourceDyPreparedVelocity(desc.z,owned,vb,wb);
    const SourceDyWorldInertia inertiaA=sourceDyJointInertia(desc.y,inverseMassA,owned);
    const SourceDyWorldInertia inertiaB=sourceDyJointInertia(desc.z,inverseMassB,owned);
    for(uint i=lane;i<desc.w;i+=lanes) {
        const uint row=p.distanceBias+(desc.x+i)*64u;
        if(arena.Load(row+44u)!=1u)continue;
        const float3 axis=asfloat(arena.Load3(row));
        const float3 angularA=asfloat(arena.Load3(row+12u));
        const float3 angularB=asfloat(arena.Load3(row+24u));
        const float3 ja=sourceDyApplyJointInertia(inertiaA,angularA);
        const float3 jb=sourceDyApplyJointInertia(inertiaB,angularB);
        precise float speed=sourceDyDot3(axis,va-vb)+
            sourceDyDot3(angularA,wa)-sourceDyDot3(angularB,wb);
        const float multiplier=asfloat(arena.Load(row+56u));
        const float errorRate=asfloat(arena.Load(row+48u));
        const float constant=multiplier*(errorRate+speed);
        const float unbiased=multiplier*speed;
        if(!isfinite(constant) || !isfinite(unbiased) ||
           !all(isfinite(ja)) || !all(isfinite(jb))) {
            sourceDyTaskErrorOr(endError,8192u);
            continue;
        }
        if(retainSingle && desc.w==1u) {
            prepared.rows[0].axis=axis;
            prepared.rows[0].ja=ja;
            prepared.rows[0].jb=jb;
            prepared.rows[0].multiplier=multiplier;
            prepared.coefficients[0]=uint2(asuint(constant),asuint(unbiased));
            prepared.impulses.low.x=loadScalar(row+60u);
            prepared.local=true;
        }else {
            arena.Store3(row+12u,asuint(ja));
            arena.Store3(row+24u,asuint(jb));
            arena.Store(row+48u,asuint(constant));
            arena.Store(row+52u,asuint(unbiased));
            arena.Store(row+44u,0u);
        }
    }
}

// PCM determines active numerical rows even for Sc-packed Dy tasks.
// The existing device-admitted descriptor path applies the same extent.
void admitPcmContactExtents(uint begin,uint end,uint lane,uint endError) {
    for(uint i=begin+lane;i<end;i+=128u) {
        const uint4 desc=sourceDyNumericalDescriptor(i);
        if(desc.w!=0u || desc.x>=p.manifoldCount)continue;
        const uint manager=p.manifoldBias+desc.x*24u;
        if(arena.Load(manager+4u)==0u)continue;
        const uint prepIndex=arena.Load(manager+16u);
        if(prepIndex>=p.prepCount) {
            sourceDyTaskErrorOr(endError,65536u);
            continue;
        }
        if(sourceDyPcmEdge(sourceDyPrepAddress(prepIndex))==invalidBody)
            continue;
        uint4 resolved;
        sourceDyExpandDescriptor(0xc0000000u|desc.x,0u,invalidBody,0u,0u,
                                 endError,resolved);
    }
}

void prepareContactConstraint(uint4 desc,uint lane,uint lanes,uint endError,
                              bool retainSingle,SourceDyLaneBodies owned,
                              out SourceDyPreparedNormal normal,
                              out SourceDyPreparedFriction friction) {
    normal=(SourceDyPreparedNormal)0;
    friction=(SourceDyPreparedFriction)0;
    if(desc.x>=p.manifoldCount) {
        sourceDyTaskErrorOr(endError,0x00200000u);
        return;
    }
    uint mo=p.manifoldBias+desc.x*24u;
    uint4 manager=arena.Load4(mo);
    if(manager.y==0u)return;
    const uint normalBegin=manager.z;
    if(!sourceDyDeviceAdmission() || normalBegin==sourceDyLocalNormalRow)
        manager.z=arena.Load(mo+20u);
    const uint logicalCount=sourceDyContactLogicalCount();
    uint pairIndex=arena.Load(mo+16u);
    if(pairIndex>=p.prepCount ||
       manager.x>p.patchCount ||
       manager.y>p.patchCount-manager.x ||
       (dySinglePatchContact && manager.y!=1u) ||
       (dyPointContact && (manager.w>1u ||
        (manager.w!=0u && normalBegin!=sourceDyLocalNormalRow))) ||
       manager.z>logicalCount ||
       manager.w>logicalCount-manager.z ||
       !sourceDyNormalStorageValid(normalBegin,manager.w) ||
       (normalBegin==sourceDyLocalNormalRow && !retainSingle)) {
        sourceDyTaskErrorOr(endError,0x00400000u);
        return;
    }
    const uint pair=sourceDyPrepAddress(pairIndex);
    // The expanded descriptor owns transient solver ordinals.
    uint2 refs=contactPreps.Load2(pair);
    if(refs.x==0xfffffffdu)refs.x=(desc.y<<2u)|1u;
    if(refs.y==0xfffffffdu)refs.y=(desc.z<<2u)|1u;
    SourceDyContactFrame frame=(SourceDyContactFrame)0;
    bool ready=false;
    uint poseMask=0u;
    uint covered=0u;
#if FYZZXYZZY_DY_STAGE == 10 || FYZZXYZZY_DY_STAGE == 11 || FYZZXYZZY_DY_STAGE == 12 || FYZZXYZZY_DY_STAGE == 13 || FYZZXYZZY_DY_STAGE == 14
    {
        const uint patchIndex=manager.x;
#else
    for(uint patchIndex=manager.x;patchIndex<manager.x+manager.y;
        ++patchIndex) {
#endif
        const uint po=p.patchBias+patchIndex*32u;
        const uint count=arena.Load(po+4u);
        const uint order=arena.Load(po+24u);
        if(covered>manager.w || count>manager.w-covered ||
           !sourceDyContactOrderValid(order,count)) {
            sourceDyTaskErrorOr(endError,0x00800000u);
            return;
        }
        uint4 patch=0u;
        uint frictionBase=0u;
        bool hasFriction=false;
        if((patchIndex-manager.x)%lanes==lane) {
            patch=arena.Load4(po);
            if(patch.z>2u || (!sourceDyDeviceAnchorPublication() &&
               (patch.x>p.frictionCount || patch.z*2u>p.frictionCount-patch.x)))
                sourceDyTaskErrorOr(endError,16384u);
            else
                hasFriction=sourceDyAdmitFrictionPatch(patchIndex,pairIndex,refs,order,
                    endError,retainSingle && normalBegin==sourceDyLocalNormalRow,
                    patch,frictionBase,frame,poseMask);
        }
        if(lane<count || hasFriction) {
            if(!sourceDyEnsureContactFrame(pair,refs,manager.w,endError,owned,
                                           frame,ready,poseMask))return;
        }
        if(lane<count) {
#if FYZZXYZZY_DY_STAGE == 12 || FYZZXYZZY_DY_STAGE == 13
            {
                const uint c=0u;
#else
            for(uint c=lane;c<count;c+=lanes) {
#endif
                const uint index=sourceDyContactOrderPoint(order,c);
                const bool retainNormal=dyPointContact || (retainSingle &&
                    (dySinglePatchContact || manager.y==1u) &&
                    ((normalBegin==sourceDyLocalNormalRow && count<=dyPrivateNormalCapacity) ||
                     (manager.w==1u && count==1u)));
                prepareContactRow(index,manager.z,manager.w,normalBegin,
                                  frame,endError,retainNormal,c,normal);
            }
        }
        if(hasFriction)
            prepareFrictionPatch(patchIndex,pair,patch,order,frictionBase,
                                 manager.z,manager.w,endError,frame,friction);
        covered+=count;
    }
    if(covered!=manager.w)
        sourceDyTaskErrorOr(endError,0x04000000u);
}

void prepareConstraint(uint4 desc,uint lane,uint lanes,uint endError,
                       bool retainSingle,out SourceDyPreparedJoint prepared,
                       out SourceDyPreparedNormal normal,
                       out SourceDyPreparedFriction friction) {
    prepared=(SourceDyPreparedJoint)0;
    if(desc.w!=0u) {
        normal=(SourceDyPreparedNormal)0;
        friction=(SourceDyPreparedFriction)0;
        prepareJointRows(desc,lane,lanes,endError,retainSingle,(SourceDyLaneBodies)0,prepared);
    }else
        prepareContactConstraint(desc,lane,lanes,endError,retainSingle,(SourceDyLaneBodies)0,normal,friction);
}

void prepareConstraints(uint begin,uint end,uint lane,uint endError) {
    for(uint i=begin+(lane>>2u);i<end;i+=32u) {
        SourceDyPreparedJoint unused;
        SourceDyPreparedNormal unusedNormal;
        SourceDyPreparedFriction unusedFriction;
        prepareConstraint(sourceDyNumericalDescriptor(i),lane&3u,4u,
                          endError,false,unused,unusedNormal,unusedFriction);
    }
}

bool sourceDySolveDescriptor(uint4 desc,uint errorAddress,bool biased,
                             bool friction,bool finalPass,uint2 retained,
                             SourceDySolverPair prior,
                             out SourceDySolverPair state) {
    state=(SourceDySolverPair)0;
    const bool joint=desc.w!=0u;
    SourceDyContactSpan span;
    if(!joint) {
        if(!sourceDyLoadContactSpan(desc,errorAddress,span))return false;
        if(span.manager.y==0u)return true;
    }
    if(!sourceDyLoadSolverPair(desc,errorAddress,true,retained,prior,state))
        return false;
    if(joint)return solveJointRows(desc,errorAddress,biased,state);
    return solveContactRows(desc,span,errorAddress,biased,friction,finalPass,state);
}

void sourceDyRetainSolvedPair(uint4 desc,SourceDySolverPair state,bool snapshot,
                              inout uint2 retained,inout SourceDySolverPair prior) {
    uint2 next=uint2(state.ma>0.0f?desc.y:invalidBody,
                     state.mb>0.0f?desc.z:invalidBody);
    uint2 evicted=retained;
    if(any(next==retained.x))evicted.x=invalidBody;
    if(any(next==retained.y))evicted.y=invalidBody;
    // A nonresponding slot does not consume the lane's endpoint cache.
    if(all(next==invalidBody))return;
    if(any(next==invalidBody)) {
        const bool keepA=evicted.x!=invalidBody;
        const uint keep=keepA?evicted.x:evicted.y;
        if(keep!=invalidBody) {
            if(next.x==invalidBody) {
                next.x=keep;
                state.va=keepA?prior.va:prior.vb;
                state.aa=keepA?prior.aa:prior.ab;
                state.ma=keepA?prior.ma:prior.mb;
            }else {
                next.y=keep;
                state.vb=keepA?prior.va:prior.vb;
                state.ab=keepA?prior.aa:prior.ab;
                state.mb=keepA?prior.ma:prior.mb;
            }
            if(keepA)evicted.x=invalidBody;
            else evicted.y=invalidBody;
        }
    }
    sourceDyStoreSolverPair(uint4(0u,evicted,0u),prior,snapshot);
    retained=next;
    prior=state;
}

// Fixed owners retain endpoints across colors and iterations. Other
// lanes publish their independent descriptors directly at the color boundary.
void solveNumericalRun(uint begin,uint length,uint lane,uint laneBit,
                       bool retainEndpoints,uint2 iters,
                       uint2 iterations,uint endError,bool captureMotion) {
    const uint total=iters.x+max(iters.y,1u);
    uint2 retained=uint2(invalidBody,invalidBody);
    SourceDySolverPair prior=(SourceDySolverPair)0;
    for(uint iteration=iterations.x;iteration<iterations.y;++iteration) {
        const bool biased=iteration<iters.x;
        const bool finalPass=iteration+1u==total;
        const bool friction=!biased || iters.x-iteration<=3u;
        const bool snapshot=captureMotion && iteration+1u==iters.x;
        uint first=begin;
        for(uint color=retainEndpoints?0u:lane;color<length;
            color+=retainEndpoints?1u:128u) {
            uint index=begin+color;
            if(retainEndpoints && laneBit!=0u) {
                index=first;
                const uint head=arena.Load(p.descriptorBias+index*16u+12u);
                const uint active=(head>>10u)&dyOwnedMask;
                first=index+countbits(active);
                if((active&laneBit)==0u)continue;
                index+=countbits(active&(laneBit-1u));
            }
            const uint4 desc=sourceDyNumericalDescriptor(index);
#if FYZZXYZZY_DY_STAGE == 9
            // The first iteration's numerical lane owns row preparation.
            SourceDyPreparedJoint unusedJoint;
            SourceDyPreparedNormal unusedNormal;
            SourceDyPreparedFriction unusedFriction;
            prepareConstraint(desc,0u,1u,endError,false,
                              unusedJoint,unusedNormal,unusedFriction);
            if(sourceDyTaskLoad(endError)!=0u)return;
#endif
            SourceDySolverPair state;
            const bool solved=sourceDySolveDescriptor(desc,endError,biased,
                friction,finalPass,retained,prior,state);
            if(retainEndpoints) {
                if(!solved) {
                    sourceDyStoreSolverPair(uint4(0u,retained,0u),prior,snapshot);
                    return;
                }
                sourceDyRetainSolvedPair(desc,state,snapshot,retained,prior);
            }else if(solved)
                sourceDyStoreSolverPair(desc,state,snapshot);
        }
        if(retainEndpoints && snapshot)
            sourceDyStoreMotionPair(uint4(0u,retained,0u),prior);
    }
    if(retainEndpoints)
        sourceDyStoreSolverPair(uint4(0u,retained,0u),prior,false);
}

void saveMotion(uint index,uint endError) {
    const uint ordinal=sourceDyBodyOrdinal(index);
    if(ordinal>=p.bodyCount) {
        sourceDyTaskErrorOr(endError,8u);
        return;
    }
    const uint base=p.bodyBias+ordinal*52u;
    arena.Store3(base+24u,arena.Load3(base));
    arena.Store3(base+36u,arena.Load3(base+12u));
}

struct SourceDyBodyDeltas {
    float3 velocityLinear,angular,motionLinear,motionAngular;
};

SourceDyBodyDeltas sourceDyLoadBodyDeltas(uint ordinal) {
    const uint from=p.bodyBias+ordinal*52u;
    SourceDyBodyDeltas deltas;
    deltas.velocityLinear=asfloat(arena.Load3(from));
    deltas.angular=asfloat(arena.Load3(from+12u));
    deltas.motionLinear=asfloat(arena.Load3(from+24u));
    deltas.motionAngular=asfloat(arena.Load3(from+36u));
    return deltas;
}

static const uint sourceDyCompactResultFlag=0x20000000u;
uint sourceDyResultOrdinal(uint input,uint flags,uint ordinal) {
    return (flags&sourceDyCompactResultFlag)!=0u &&
        arena.Load(p.integrationBias+100u)==0u?integrationRecords.Load(input+8u):ordinal;
}

void sourceDyRejectMotion(uint ordinal) {
    const uint report=arena.Load(p.integrationBias+96u);
    if(report!=0u)
        arena.InterlockedMin(p.writebackBias+report+8u,ordinal);
}

void sourceDyPublishDeactivation(uint report,uint ordinal) {
    uint event;
    arena.InterlockedAdd(report+4u,1u,event);
    const uint capacity=arena.Load(report+12u);
    if(event<capacity)
        arena.Store(report-(capacity-event)*4u,ordinal);
    else
        arena.InterlockedMin(report+8u,ordinal);
}

// Both lane-owned and shared solver state use the same integration operation.
bool integrateBodyState(uint ordinal,bool freeSource,SourceDyBodyDeltas deltas,
                        SourceDyLaneBodies owned) {
    float3 linearDelta=deltas.motionLinear;
    float3 angularState=deltas.motionAngular;
    const uint input=sourceDyIntegrationRecord(ordinal);
    const uint inputFlags=integrationRecords.Load(input+4u);
    const bool compactResult=(inputFlags&sourceDyCompactResultFlag)!=0u;
    if(compactResult && (inputFlags&1u)==0u)return true;
    const uint resultOrdinal=sourceDyResultOrdinal(input,inputFlags,ordinal);
    [branch]
    if(ordinal<p.bodyCount && !freeSource && (inputFlags&8u)==0u) {
        const uint to=p.writebackBias+p.resultBodyOffset+
            resultOrdinal*((inputFlags&64u)!=0u?52u:48u);
        // Standalone Dy returns the caller's original four deltas.
        arena.Store4(to,asuint(float4(deltas.velocityLinear,deltas.angular.x)));
        arena.Store4(to+16u,asuint(float4(deltas.angular.yz,deltas.motionLinear.xy)));
        arena.Store4(to+32u,asuint(float4(deltas.motionLinear.z,deltas.motionAngular)));
    }
    // Position integration consumes the saved position-iteration state.
    if((inputFlags&1u)==0u)return true;
    const uint destination=sourceDyPoseResultAddress(resultOrdinal);
    // An independent sleep-ready source has no component that can veto sleep.
    if(ordinal>=p.bodyCount && (inputFlags&0x8000u)!=0u) {
        arena.Store(destination+28u,2u);
        const uint report=p.writebackBias+arena.Load(p.integrationBias+96u);
        arena.InterlockedAdd(report,0xffffffffu);
        sourceDyPublishDeactivation(report,ordinal);
        return true;
    }
    arena.Store(destination+28u,0u);
    const uint local=sourceDyIntegrationLocal(input);
    const uint locks=actorNumerical.Load(sourceDyActorNumerical(input))&63u;
    const float dt=sourceDyIntegrationSeconds(input);
    float3 baseLinear,baseAngular;
    if(freeSource && (inputFlags&32u)!=0u) {
        if(!sourceDyBuildPreparedVelocity(input,inputFlags,local,dt,locks,
                                          false,0.0f,baseLinear,baseAngular)) {
            sourceDyInvalidatePreparedVelocity(local);
            return false;
        }
        // Standalone integration publishes prepared rather than final velocities.
        if((inputFlags&8u)==0u) {
            scActorLocals.Store3(local+64u,asuint(baseLinear));
            scActorLocals.Store3(local+76u,asuint(baseAngular));
        }
    }else {
        sourceDyPreparedVelocity(ordinal,input,inputFlags,local,owned,baseLinear,baseAngular);
    }
    if(!all(isfinite(baseLinear)) || !all(isfinite(baseAngular)))return false;
    const float3 localCenter=asfloat(scActorLocals.Load3(local));
    const float4 massLocalAxes=asfloat(scActorLocals.Load4(local+12u));
    float3 position;
    float4 quaternion;
    // Integrate actor orientation about the mass-frame origin.
    if(!sourceDyResolvePose(input,inputFlags,local,integrationRecords.Load(input+8u),
        localCenter,massLocalAxes,true,position,quaternion))return false;
    float3 motionLinear=baseLinear+linearDelta;
    if(locks&1u)motionLinear.x=0.0f;
    if(locks&2u)motionLinear.y=0.0f;
    if(locks&4u)motionLinear.z=0.0f;
    if(locks&8u)angularState.x=0.0f;
    if(locks&16u)angularState.y=0.0f;
    if(locks&32u)angularState.z=0.0f;
    float3 inertiaX=0.0f,inertiaY=0.0f,inertiaZ=0.0f;
    if(ordinal<p.bodyCount && !freeSource) {
        const SourceDyWorldInertia inertia=sourceDyReadWorldInertia(ordinal,owned);
        inertiaX=inertia.c0;
        inertiaY=inertia.c1;
        inertiaZ=inertia.c2;
    }
    const float3 angular=baseAngular+float3(
        sourceDyDot3(inertiaX,angularState),
        sourceDyDot3(inertiaY,angularState),
        sourceDyDot3(inertiaZ,angularState));
    float3 finalLinear=motionLinear;
    float3 finalAngular=baseAngular;
    if(ordinal<p.bodyCount && (inputFlags&8u)!=0u && !freeSource) {
        const uint to=p.writebackBias+p.resultBodyOffset+
            resultOrdinal*((inputFlags&64u)!=0u?52u:48u);
        finalLinear=baseLinear+deltas.velocityLinear;
        if(locks&1u)finalLinear.x=0.0f;
        if(locks&2u)finalLinear.y=0.0f;
        if(locks&4u)finalLinear.z=0.0f;
        float3 finalState=deltas.angular;
        if(locks&8u)finalState.x=0.0f;
        if(locks&16u)finalState.y=0.0f;
        if(locks&32u)finalState.z=0.0f;
        finalAngular=baseAngular+float3(
            sourceDyDot3(inertiaX,finalState),
            sourceDyDot3(inertiaY,finalState),
            sourceDyDot3(inertiaZ,finalState));
        arena.Store3(to,asuint(finalLinear));
        arena.Store3(to+12u,asuint(finalAngular));
        if((inputFlags&64u)==0u) {
            arena.Store3(to+24u,asuint(motionLinear));
            arena.Store3(to+36u,asuint(angular));
        }
    }
    if(freeSource && (inputFlags&64u)!=0u) {
        const uint to=p.writebackBias+p.resultBodyOffset+resultOrdinal*52u;
        arena.Store3(to,asuint(finalLinear));
        arena.Store3(to+12u,asuint(finalAngular));
    }
    // The axis lock was applied in solver space before the world
    // inverse-inertia transform; the resulting motion is not masked
    // again by DyBodyCoreIntegrator::integrateCore.
    precise float3 motionAngular=angular;
    precise float3 nextPosition=position+motionLinear*dt;
    precise float4 nextQuaternion=quaternion;
    precise float w=sourceDyDot3(motionAngular,motionAngular);
    if(w!=0.0f) {
        w=sqrt(w);
        if(w>1.0e7f) {
            motionAngular*=1.0e7f/w;
            w=1.0e7f;
        }
        const float angle=dt*w*0.5f;
        precise float3 omega=motionAngular*(sin(angle)/w);
        const float4 dq=float4(
            quaternion.w*omega.x+omega.y*quaternion.z-omega.z*quaternion.y,
            quaternion.w*omega.y+omega.z*quaternion.x-omega.x*quaternion.z,
            quaternion.w*omega.z+omega.x*quaternion.y-omega.y*quaternion.x,
            -(omega.x*quaternion.x)-omega.y*quaternion.y-
                omega.z*quaternion.z);
        nextQuaternion=dq+quaternion*cos(angle);
        // Source integrate_quaternion rounds each square and sum in order.
        precise float qx=nextQuaternion.x*nextQuaternion.x;
        precise float qy=nextQuaternion.y*nextQuaternion.y;
        precise float qz=nextQuaternion.z*nextQuaternion.z;
        precise float qw=nextQuaternion.w*nextQuaternion.w;
        precise float length=sqrt(((qx+qy)+qz)+qw);
        if(!(length>0.0f) || !isfinite(length))return false;
        nextQuaternion/=length;
    }
    // The integrated actor rotation orients every attached shape.
    nextPosition-=sourceRigidRotate(nextQuaternion,localCenter);
    if(!all(isfinite(nextPosition)) || !all(isfinite(nextQuaternion)))return false;
    float3 sleepLinear=0.0f,sleepAngular=0.0f;
    float wakeCounter=0.0f;
    if((inputFlags&64u)!=0u &&
       !sourceDyPrepareSleep(input,inputFlags,local,dt,motionLinear,angular,
                             nextQuaternion,sleepLinear,sleepAngular,
                             wakeCounter))return false;
    if((inputFlags&64u)!=0u) {
        const uint result=p.writebackBias+p.resultBodyOffset+resultOrdinal*52u;
        arena.Store3(result+24u,asuint(sleepLinear));
        arena.Store3(result+36u,asuint(sleepAngular));
        arena.Store(result+48u,asuint(wakeCounter));
    }
    if((inputFlags&8u)!=0u) {
        scActorLocals.Store3(local+64u,asuint(finalLinear));
        scActorLocals.Store3(local+76u,asuint(finalAngular));
        if((inputFlags&64u)!=0u) {
            scActorLocals.Store(local+88u,asuint(wakeCounter));
            scActorLocals.Store3(local+92u,asuint(sleepLinear));
            scActorLocals.Store3(local+104u,asuint(sleepAngular));
        }
    }
    arena.Store3(destination,asuint(nextPosition));
    arena.Store4(destination+12u,asuint(nextQuaternion));
    const uint properties=sourceDyActorNumerical(input);
    uint element=actorNumerical.Load(properties+4u);
    const uint shapeCount=actorNumerical.Load(properties)>>6u;
    const uint4 views=arena.Load4(p.integrationBias);
    for(uint shape=0u;shape<shapeCount;++shape) {
        if(element>=views.w)return false;
        const uint geometryIndex=views.z+element*64u;
        const float3 halfExtents=asfloat(scGeometry.Load3(geometryIndex));
        const float3 localPosition=asfloat(scGeometry.Load3(geometryIndex+16u));
        const uint kind=scGeometry.Load(geometryIndex+28u);
        const float4 localQuaternion=asfloat(scGeometry.Load4(geometryIndex+32u));
        const float3 center=nextPosition+sourceRigidRotate(nextQuaternion,localPosition);
        const float4 shapeQuaternion=sourceRigidMultiply(
            nextQuaternion,localQuaternion);
#ifdef FYZZXYZZY_CONVEX
        float3 lower,upper;
        if(kind==2u) {
            const uint vertexBias=p.reservedOutput;
            const uint first=scGeometry.Load(geometryIndex+52u);
            const uint vertexCount=scGeometry.Load(geometryIndex+56u);
            if(vertexCount<4u || first>0xffffffffu/12u ||
               vertexCount>(0xffffffffu/12u)-first)return false;
            lower=float3(3.402823466e38f,3.402823466e38f,3.402823466e38f);
            upper=-lower;
            for(uint j=0u;j<vertexCount;++j) {
                const float3 vertex=asfloat(scHullVertices.Load3(
                    vertexBias+(first+j)*12u));
                const float3 vertexWorld=center+
                    sourceRigidRotate(shapeQuaternion,vertex);
                lower=min(lower,vertexWorld);
                upper=max(upper,vertexWorld);
            }
        }else {
            const float3 worldExtents=kind==1u?halfExtents:kind==3u?
                sourceCapsuleHalfBounds(shapeQuaternion,halfExtents.y,
                    asfloat(scGeometry.Load(geometryIndex+60u))):
                sourceBoxHalfBounds(shapeQuaternion,halfExtents);
            lower=center-worldExtents;
            upper=center+worldExtents;
        }
        if(kind>3u || !all(isfinite(lower)) || !all(isfinite(upper)) ||
           !all(isfinite(shapeQuaternion)))return false;
#else
        const float3 worldExtents=kind==1u?halfExtents:kind==3u?
            sourceCapsuleHalfBounds(shapeQuaternion,halfExtents.y,
                asfloat(scGeometry.Load(geometryIndex+60u))):
            sourceBoxHalfBounds(shapeQuaternion,halfExtents);
        const float3 lower=center-worldExtents;
        const float3 upper=center+worldExtents;
        if((kind!=0u && kind!=1u && kind!=3u) ||
           !all(isfinite(lower)) || !all(isfinite(upper)) ||
           !all(isfinite(shapeQuaternion)))return false;
#endif
        const uint cache=views.x+element*32u;
        scTransforms.Store4(cache,asuint(shapeQuaternion));
        scTransforms.Store3(cache+16u,asuint(center));
        scTransforms.Store(cache+28u,0u);
        const uint bound=views.y+element*24u;
        scBounds.Store3(bound,asuint(lower));
        scBounds.Store3(bound+12u,asuint(upper));
        element=scGeometry.Load(geometryIndex+48u);
    }
    if(shapeCount==0u || element==0xffffffffu) {
        if((inputFlags&128u)!=0u) {
            scActorLocals.Store3(local+116u,asuint(nextPosition));
            scActorLocals.Store4(local+128u,asuint(nextQuaternion));
        }
        arena.Store(destination+28u,1u);
        return true;
    }
    return false;
}

void integrateBody(uint ordinal,bool freeSource) {
    SourceDyBodyDeltas deltas=(SourceDyBodyDeltas)0;
    if(ordinal<p.bodyCount && !freeSource)
        deltas=sourceDyLoadBodyDeltas(ordinal);
    if(!integrateBodyState(ordinal,freeSource,deltas,(SourceDyLaneBodies)0))
        sourceDyRejectMotion(ordinal);
}

static const uint fusedTask=0u, prepareTile=1u;
static const uint partitionTile=3u, motionTile=4u, integrationTile=5u;
static const uint publishErrors=6u, freeBodyTile=7u, colorTile=8u;
static const uint initializeBodiesTile=9u, buildPartitionTiles=10u;
static const uint publishAndFreeBodies=11u, compactIntegration=12u, compactPreparation=13u;

// Native Sc resolves inverse mass through the persistent actor-local
// pool. Standalone Dy callers retain their explicit inverse-mass stream.
// CmUtils::transformInertiaTensor(sqrt(invI), massPose.q) is prepared
// directly from native Dy's resident actor mass frame for contact-only islands.
// Source joint-island rows continue consuming their CPU-prepared tensor.
// Preserve the ordered PxQuat and PxQuat::rotate products used by
// CmUtils::transformInertiaTensor at the iterative contact boundary.
float4 sourceDyMassOrientationOrdered(float4 a,float4 b) {
    precise float x=((a.w*b.x+b.w*a.x)+a.y*b.z)-a.z*b.y;
    precise float y=((a.w*b.y+b.w*a.y)+a.z*b.x)-a.x*b.z;
    precise float z=((a.w*b.z+b.w*a.z)+a.x*b.y)-a.y*b.x;
    precise float w=((a.w*b.w-a.x*b.x)-a.y*b.y)-a.z*b.z;
    return float4(x,y,z,w);
}
float3 sourceDyRotateOrdered(float4 q,float3 v) {
    precise float cx=q.y*v.z-q.z*v.y;
    precise float cy=q.z*v.x-q.x*v.z;
    precise float cz=q.x*v.y-q.y*v.x;
    precise float tx=cx*2.0f,ty=cy*2.0f,tz=cz*2.0f;
    precise float dx=q.y*tz-q.z*ty;
    precise float dy=q.z*tx-q.x*tz;
    precise float dz=q.x*ty-q.y*tx;
    precise float x=(v.x+q.w*tx)+dx;
    precise float y=(v.y+q.w*ty)+dy;
    precise float z=(v.z+q.w*tz)+dz;
    return float3(x,y,z);
}
bool sourceDyBuildWorldInertia(uint local,float3 inverseI,
                               out SourceDySymmetricInertia result) {
    result=(SourceDySymmetricInertia)0;
    if(local==invalidBody)return false;
    if(!all(isfinite(inverseI)) || any(inverseI<0.0f))return false;
    const float3 lengths=sqrt(inverseI);
    const float4 actorAxes=asfloat(scActorLocals.Load4(local+128u));
    const float4 massAxes=asfloat(scActorLocals.Load4(local+12u));
    const float4 q=sourceDyMassOrientationOrdered(actorAxes,massAxes);
    if(!all(isfinite(q)))return false;
    if(q.x==0.0f && q.y==0.0f && q.z==0.0f && q.w==1.0f) {
        result.diagonal=lengths;
        result.offDiagonal=0.0f;
    }else {
        const float3 rx=sourceDyRotateOrdered(q,float3(1.0f,0.0f,0.0f));
        const float3 ry=sourceDyRotateOrdered(q,float3(0.0f,1.0f,0.0f));
        const float3 rz=sourceDyRotateOrdered(q,float3(0.0f,0.0f,1.0f));
        precise float xx=(lengths.x*rx.x*rx.x+lengths.y*ry.x*ry.x)+lengths.z*rz.x*rz.x;
        precise float yy=(lengths.x*rx.y*rx.y+lengths.y*ry.y*ry.y)+lengths.z*rz.y*rz.y;
        precise float zz=(lengths.x*rx.z*rx.z+lengths.y*ry.z*ry.z)+lengths.z*rz.z*rz.z;
        precise float xy=(lengths.x*rx.x*rx.y+lengths.y*ry.x*ry.y)+lengths.z*rz.x*rz.y;
        precise float xz=(lengths.x*rx.x*rx.z+lengths.y*ry.x*ry.z)+lengths.z*rz.x*rz.z;
        precise float yz=(lengths.x*rx.y*rx.z+lengths.y*ry.y*ry.z)+lengths.z*rz.y*rz.z;
        result.diagonal=float3(xx,yy,zz);
        result.offDiagonal=float3(xy,xz,yz);
    }
    return all(isfinite(result.diagonal)) && all(isfinite(result.offDiagonal));
}

bool sourceDyPrepareWorldInertia(uint ordinal,uint flags,uint local,float3 inverseI) {
    if((flags&0x4000u)==0u && (flags&1u)!=0u)return true;
    SourceDySymmetricInertia tensor=(SourceDySymmetricInertia)0;
    if((flags&0x4000u)!=0u && !sourceDyBuildWorldInertia(local,inverseI,tensor))
        return false;
    const uint storage=arena.Load(p.integrationBias+40u);
    if((storage&1u)!=0u) {
        const uint address=(storage&~1u)+ordinal*24u;
        arena.Store3(address,asuint(tensor.diagonal));
        arena.Store3(address+12u,asuint(tensor.offDiagonal));
    }else {
        const SourceDyWorldInertia result=sourceDyExpandInertia(tensor);
        const uint address=storage+ordinal*36u;
        arena.Store3(address,asuint(result.c0));
        arena.Store3(address+12u,asuint(result.c1));
        arena.Store3(address+24u,asuint(result.c2));
    }
    return true;
}

bool sourceDyPrepareLaneBody(uint ordinal,out SourceDyPreparedBody result) {
    result=(SourceDyPreparedBody)0;
    const uint input=sourceDyIntegrationRecord(ordinal);
    const uint flags=integrationRecords.Load(input+4u);
    if((flags&0x4009u)!=0x4009u)return false;
    const uint local=sourceDyIntegrationLocal(input);
    if(local==invalidBody)return false;
    const float3 inverseI=asfloat(scActorLocals.Load3(local+48u));
    if((flags&32u)!=0u) {
        if(!sourceDyBuildPreparedVelocity(input,flags,local,
            sourceDyIntegrationSeconds(input),actorNumerical.Load(sourceDyActorNumerical(input))&63u,true,inverseI,
            result.linearVelocity,result.angular))return false;
    }else {
        sourceDyAuthoredVelocity(input,flags,local,result.linearVelocity,result.angular);
    }
    return sourceDyBuildWorldInertia(local,inverseI,result.inertia);
}

void sourceDyPrepareSolverBody(uint ordinal,uint source) {
    const uint input=sourceDyIntegrationRecord(ordinal);
    const uint flags=integrationRecords.Load(input+4u);
    const uint local=sourceDyIntegrationLocal(input);
    if(!sourceDyLocalBodies()) {
        const uint target=p.bodyBias+ordinal*52u;
        const uint4 zero=uint4(0u,0u,0u,0u);
        arena.Store4(target,zero);
        arena.Store4(target+16u,zero);
        arena.Store4(target+32u,zero);
        const uint massBits=source==invalidBody
            ?(local==invalidBody?0u:scActorLocals.Load(local+28u))
            :arena.Load(source+ordinal*4u);
        arena.Store(target+48u,massBits);
    }
    const bool generated=(flags&0x4000u)!=0u && local!=invalidBody;
    const float3 inverseI=generated?asfloat(scActorLocals.Load3(local+48u)):0.0f;
    if(!sourceDyPreIntegrateBody(input,flags,local,generated,inverseI) ||
       !sourceDyPrepareWorldInertia(ordinal,flags,local,inverseI))
        sourceDyInvalidatePreparedVelocity(local);
}

void publishResidentTaskError(uint task,uint error) {
    if(error!=0u) {
        const uint scratch=arena.Load(p.integrationBias+28u);
        const uint report=p.writebackBias+arena.Load(scratch+36u);
        arena.InterlockedOr(report,error);
        arena.InterlockedMin(report+4u,task);
    }
}
void publishTaskError(uint task,uint error) {
    if(sourceDyDeviceAdmission())
        publishResidentTaskError(task,error);
    else
        arena.Store(p.writebackBias+p.resultTaskOffset+task*4u,error);
}

// The numerical owner retains its biased-phase snapshot and responding deltas.
void sourceDyAdvanceExclusiveIteration(uint4 desc,uint2 iters,uint iteration,
                                       bool integrateOwned,bool ownedMotion,
                                       inout SourceDySolverPair state,
                                       inout SourceDySolverPair biasedState) {
    if(iteration+1u==iters.x) {
        if(integrateOwned)biasedState=state;
        else if(ownedMotion)sourceDyStoreMotionPair(desc,state);
    }
    if(desc.y==desc.z && desc.y!=invalidBody) {
        if(state.mb>0.0f) {
            state.va=state.vb;
            state.aa=state.ab;
        }else if(state.ma>0.0f) {
            state.vb=state.va;
            state.ab=state.aa;
        }
    }
}

void sourceDySolveExclusiveJoint(uint4 desc,uint2 iters,
                                bool integrateOwned,uint errorAddress,
                                SourceDyPreparedJoint prepared,bool ownedMotion,
                                out SourceDySolverPair state,out SourceDySolverPair biasedState) {
    state=(SourceDySolverPair)0;
    biasedState=(SourceDySolverPair)0;
    if(!sourceDyLoadSolverPair(desc,errorAddress,true,state))return;
    const bool localJoint=desc.w==1u || prepared.local;
    const uint jointOffset=state.jointAddress;
    const uint stride=sourceDyJointRowBytes();
    if(localJoint && !prepared.local) {
        if(jointOffset==invalidBody) {
            sourceDyTaskErrorOr(errorAddress,1u);
            return;
        }
        prepared.rows[0]=sourceDyLoadJointRow(jointOffset,stride);
        prepared.coefficients[0]=arena.Load2(jointOffset+stride-16u);
        prepared.impulses.low.x=loadScalar(jointOffset+stride-4u);
    }
    const uint localCount=!localJoint && desc.w<=dyLocalImpulseCapacity?desc.w:0u;
    float4 impulses=sourceDyLoadImpulses(jointOffset+stride-4u,stride,localCount);
    SourceDyJointImpulses jointImpulses=prepared.impulses;
    const uint total=iters.x+max(iters.y,1u);
    [loop]
    for(uint iteration=0u;iteration<total;++iteration) {
        if(!solveJointRows(desc,errorAddress,iteration<iters.x,state,
                           localCount,impulses,localJoint,prepared,jointImpulses))return;
        sourceDyAdvanceExclusiveIteration(desc,iters,iteration,integrateOwned,
            ownedMotion,state,biasedState);
    }
    if(!integrateOwned)sourceDyStoreSolverPair(desc,state,false);
}

void sourceDySolveExclusiveContact(uint4 desc,uint2 iters,
                                  bool integrateOwned,uint errorAddress,
                                  SourceDyPreparedNormal preparedNormal,
                                  SourceDyPreparedFriction preparedFriction,bool ownedMotion,
                                  out SourceDySolverPair state,out SourceDySolverPair biasedState) {
    SourceDyContactSpan span;
    state=(SourceDySolverPair)0;
    biasedState=(SourceDySolverPair)0;
    if(!sourceDyLoadContactSpan(desc,errorAddress,span) ||
       !sourceDyLoadSolverPair(desc,errorAddress,span.manager.y!=0u,state))return;
    const bool privateRows=span.normalBegin==sourceDyLocalNormalRow;
    const bool localNormal=dyPointContact || ((dySinglePatchContact || span.manager.y==1u) &&
        span.manager.w>0u && span.singlePatch.y==span.manager.w &&
        (privateRows?span.manager.w<=dyPrivateNormalCapacity:span.manager.w==1u));
    SourceDyPreparedNormal normal=preparedNormal;
    float4 normalImpulses=0.0f;
    if(privateRows && span.manager.w!=0u &&
       (!localNormal || normal.count!=span.manager.w ||
        span.manager.w>dyPrivateNormalCapacity)) {
        sourceDyTaskErrorOr(errorAddress,256u);
        return;
    }
    if(!dyPointContact && localNormal && !privateRows) {
        if(normal.count==0u) {
            const uint address=p.contactBias+span.normalBegin*sourceDyNormalRowBytes;
            const SourceDyNormalRow row=sourceDyLoadNormalRow(address,span,span.manager.z);
            sourceDyRetainNormalRow(normal,0u,row);
            normalImpulses.x=row.impulse;
        }
    }
    bool cacheFriction=false;
    float4 impulses=0.0f;
    if(dySinglePatchContact || span.manager.y==1u) {
        const uint anchors=span.singlePatch.z;
        const uint physical=span.singleFrictionBase;
        if(anchors!=0u) {
            cacheFriction=true;
            if(dyPointContact || physical==sourceDyLocalFrictionRow) {
                if(physical!=sourceDyLocalFrictionRow || !preparedFriction.local ||
                   (!FYZZXYZZY_DY_TWO_ANCHOR_LOCAL && anchors>1u)) {
                    sourceDyTaskErrorOr(errorAddress,128u);
                    return;
                }
            }else {
                impulses=sourceDyLoadImpulses(p.frictionBias+physical+
                    sourceDyFrictionBasisBytes+sourceDyFrictionImpulseOffset,
                    sourceDyFrictionPayloadBytes,anchors*2u);
            }
        }
    }
    const uint total=iters.x+max(iters.y,1u);
    [loop]
    for(uint iteration=0u;iteration<total;++iteration) {
        const bool biased=iteration<iters.x;
        const bool friction=!biased || iters.x-iteration<=3u;
        const bool finalPass=iteration+1u==total;
        if(!solveContactRows(desc,span,errorAddress,biased,friction,
                             finalPass,state,localNormal,normal,
                             normalImpulses,cacheFriction,impulses,preparedFriction))return;
        sourceDyAdvanceExclusiveIteration(desc,iters,iteration,integrateOwned,
            ownedMotion,state,biasedState);
    }
    if(!integrateOwned)sourceDyStoreSolverPair(desc,state,false);
}

// The packed task owns its integration ordinals. Responding endpoints
// consume the two retained solver phases without an arena round trip.
void sourceDyIntegrateOwnedBody(uint ordinal,uint4 desc,
                               SourceDySolverPair state,SourceDySolverPair biasedState,
                               SourceDyLaneBodies owned) {
    SourceDyBodyDeltas deltas=(SourceDyBodyDeltas)0;
    if(ordinal==desc.z && state.mb>0.0f) {
        deltas.velocityLinear=state.vb;
        deltas.angular=state.ab;
        deltas.motionLinear=biasedState.vb;
        deltas.motionAngular=biasedState.ab;
    }else if(ordinal==desc.y && state.ma>0.0f) {
        deltas.velocityLinear=state.va;
        deltas.angular=state.aa;
        deltas.motionLinear=biasedState.va;
        deltas.motionAngular=biasedState.aa;
    }else if(!sourceDyLocalBodies()) {
        // An untouched ordinal has identical biased and final deltas.
        const uint from=p.bodyBias+ordinal*52u;
        deltas.velocityLinear=asfloat(arena.Load3(from));
        deltas.angular=asfloat(arena.Load3(from+12u));
        deltas.motionLinear=deltas.velocityLinear;
        deltas.motionAngular=deltas.angular;
    }
    if(!integrateBodyState(ordinal,false,deltas,owned))
        sourceDyRejectMotion(ordinal);
}

bool sourceDyPackedTaskShape(uint4 ranges,uint2 bodies) {
    return ranges.y==ranges.x+1u && ranges.w==ranges.z+1u &&
           bodies.y>bodies.x && bodies.y-bodies.x<=2u;
}

#if FYZZXYZZY_DY_STAGE == 1 || FYZZXYZZY_DY_STAGE == 6 || FYZZXYZZY_DY_STAGE == 10 || FYZZXYZZY_DY_STAGE == 11 || FYZZXYZZY_DY_STAGE == 12 || FYZZXYZZY_DY_STAGE == 13 || FYZZXYZZY_DY_STAGE == 14
static const bool packedJoint=FYZZXYZZY_DY_STAGE==6;

void sourceDySolvePackedTask(uint taskId,bool precolored) {
    const uint task=p.taskBias+taskId*36u;
    const uint4 ranges=sourceDyTaskLoad4(task);
    const uint2 bodies=sourceDyTaskLoad2(task+16u);
    const uint2 iters=sourceDyTaskLoad2(task+24u);
    const uint errorAddress=task+32u;
    const uint4 schedule=arena.Load4(p.integrationBias+16u);
    if(sourceDyTaskLoad(errorAddress)!=0u)return;
    if(!sourceDyPackedTaskShape(ranges,bodies) ||
       ranges.y>schedule.y || ranges.w>p.partitionCount ||
       bodies.y>schedule.x ||
       !iters.x || iters.x>255u || iters.y>255u) {
        sourceDyTaskErrorOr(errorAddress,1048576u);
        publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
        return;
    }
    const uint scratch=schedule.w;
    uint2 ordinals=uint2(sourceDyBodyOrdinal(bodies.x),invalidBody);
    if(bodies.y-bodies.x==2u)
        ordinals.y=sourceDyBodyOrdinal(bodies.x+1u);
    if(ordinals.x>=p.bodyCount ||
       (bodies.y-bodies.x==2u && ordinals.y>=p.bodyCount)) {
        sourceDyTaskErrorOr(errorAddress,8u);
        publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
        return;
    }
    const bool mixed=!dyDirectPackedContact && (p.launchControl&0x40000000u)!=0u;
    uint4 desc;
    if(!dyDirectPackedContact && precolored) {
        desc=arena.Load4(p.descriptorBias+ranges.x*16u);
        if(mixed && ((desc.w&255u)!=0u)!=packedJoint)return;
    }else {
        const uint4 views=arena.Load4(scratch);
        const uint colors=scratch+views.y;
        const uint sourceTable=scratch+views.x+
            (views.x==64u?0u:schedule.y*4u);
        const uint token=sourceDyResponseToken(scratch,colors,ranges.x);
        if(mixed && (token>>30u!=3u)!=packedJoint)return;
        if(!sourceDyExpandDescriptor(
                token,sourceDyResponseExtent(scratch,ranges.x),ranges.x,
                arena.Load(sourceTable),sourceTable,
                                     errorAddress,desc)) {
            publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
            return;
        }
        const bool da=(desc.w&0x100u)!=0u;
        const bool db=(desc.w&0x200u)!=0u;
        if((desc.w&~0x3ffu)!=0u || (!da && !db) ||
           (da && desc.y>=p.bodyCount) ||
           (db && desc.z>=p.bodyCount)) {
            sourceDyTaskErrorOr(errorAddress,1048576u);
            publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
            return;
        }
        if(!packedJoint && sourceDyDeviceAdmission() &&
           !sourceDyRelocateContact(
                desc,scratch,ranges.x,errorAddress,true)) {
            publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
            return;
        }
    }
    // This invocation owns the descriptor and its complete numerical solve.
    desc.w&=255u;
    if((desc.w!=0u)!=packedJoint) {
        sourceDyTaskErrorOr(errorAddress,1048576u);
        publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
        return;
    }
    SourceDyLaneBodies owned=(SourceDyLaneBodies)0;
    if(sourceDyLocalBodyPreparation()) {
        if((desc.y!=invalidBody && !any(ordinals==desc.y)) ||
           (desc.z!=invalidBody && !any(ordinals==desc.z)) ||
           ordinals.x==ordinals.y) {
            sourceDyTaskErrorOr(errorAddress,1048576u);
            publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
            return;
        }
        if(arena.Load(p.integrationBias+40u)==invalidBody) {
            owned.enabled=true;
            owned.ordinals=ordinals;
            bool valid=sourceDyPrepareLaneBody(ordinals.x,owned.first);
            if(ordinals.y!=invalidBody)
                if(!sourceDyPrepareLaneBody(ordinals.y,owned.second))valid=false;
            if(!valid) {
                sourceDyTaskErrorOr(errorAddress,1048576u);
                publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
                return;
            }
        }else {
            [loop]
            for(uint body=0u;body<bodies.y-bodies.x;++body)
                sourceDyPrepareSolverBody(body==0u?ordinals.x:ordinals.y,invalidBody);
        }
    }
    SourceDySolverPair state,biasedState;
#if FYZZXYZZY_DY_STAGE == 6
    SourceDyPreparedJoint prepared=(SourceDyPreparedJoint)0;
    prepareJointRows(desc,0u,1u,errorAddress,true,owned,prepared);
    if(sourceDyTaskLoad(errorAddress)==0u)
        sourceDySolveExclusiveJoint(desc,iters,true,errorAddress,
                                    prepared,false,state,biasedState);
#else
    SourceDyPreparedNormal normal=(SourceDyPreparedNormal)0;
    SourceDyPreparedFriction friction=(SourceDyPreparedFriction)0;
    prepareContactConstraint(desc,0u,1u,errorAddress,true,owned,normal,friction);
    if(sourceDyTaskLoad(errorAddress)==0u)
        sourceDySolveExclusiveContact(desc,iters,true,errorAddress,
                                      normal,friction,false,state,biasedState);
#endif
    if(sourceDyTaskLoad(errorAddress)!=0u) {
        publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
        return;
    }
    // Only responding endpoints outside the integration list require
    // shared delta publication.
    uint4 remaining=desc;
    if(any(ordinals==desc.y))remaining.y=invalidBody;
    if(any(ordinals==desc.z))remaining.z=invalidBody;
    if(sourceDyLocalBodies()) {
        if((remaining.y!=invalidBody && state.ma>0.0f) ||
           (remaining.z!=invalidBody && state.mb>0.0f)) {
            sourceDyTaskErrorOr(errorAddress,1048576u);
            publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
            return;
        }
    }else sourceDyStoreSolverPair(remaining,state,false);
    [loop]
    for(uint body=0u;body<bodies.y-bodies.x;++body)
        sourceDyIntegrateOwnedBody(body==0u?ordinals.x:ordinals.y,desc,state,biasedState,owned);
    publishTaskError(taskId,sourceDyTaskLoad(errorAddress));
}
#endif

// The accurate component root owns the source body's numerical admission.
bool sourceDyRespondingSource(uint ordinal,uint counts,uint header) {
    const uint root=scIslandWork.Load(header+48u+ordinal*4u);
    return root<p.bodyCount &&
        scIslandWork.Load(header+counts+root*24u+20u)!=invalidBody;
}

// A color owns disjoint task intervals. Emit only tiles that contain
// actual descriptors and publish one indirect count per reserved chunk.
void sourceDyBuildPartitionTiles(uint color,uint lane) {
    const uint scratch=arena.Load(p.integrationBias+28u);
    const uint metadata=p.writebackBias+arena.Load(scratch+16u);
    const uint4 reservation=arena.Load4(metadata+(p.contactCount+color)*16u);
    if(lane==0u)dyPartitionTileCount=0u;
    GroupMemoryBarrierWithGroupSync();
    for(uint item=lane;item<p.patchCount;item+=128u) {
        const uint4 bound=arena.Load4(metadata+(p.frictionCount+item)*16u);
        const uint task=bound.x;
        const uint address=p.taskBias+task*36u;
        if(sourceDyTaskLoad(address+32u)!=0u)continue;
        const uint4 ranges=sourceDyTaskLoad4(address);
        if(ranges.w<ranges.z || ranges.w-ranges.z>bound.y) {
            sourceDyTaskErrorOr(address+32u,0x02000000u);
            continue;
        }
        if(color>=ranges.w-ranges.z)continue;
        const uint partition=ranges.z+color;
        const uint first=color==0u?ranges.x:
            arena.Load(p.partitionBias+(partition-1u)*4u);
        const uint last=arena.Load(p.partitionBias+partition*4u);
        if(last<first || last>ranges.y) {
            sourceDyTaskErrorOr(address+32u,0x02000000u);
            continue;
        }
        const uint width=last-first;
        const uint groups=(width>>7u)+uint((width&127u)!=0u);
        if(groups>bound.z) {
            sourceDyTaskErrorOr(address+32u,0x02000000u);
            continue;
        }
        uint offset;
        InterlockedAdd(dyPartitionTileCount,groups,offset);
        if(offset>reservation.y || groups>reservation.y-offset) {
            sourceDyTaskErrorOr(address+32u,0x02000000u);
            continue;
        }
        for(uint tile=0u;tile<groups;++tile) {
            const uint begin=tile*128u;
            arena.Store4(p.rowCount+(reservation.x+offset+tile)*16u,
                uint4(task,begin,begin+min(128u,width-begin),color));
        }
    }
    AllMemoryBarrierWithGroupSync();
    const uint count=dyPartitionTileCount<=reservation.y?dyPartitionTileCount:0u;
    for(uint chunk=lane;chunk<reservation.w;chunk+=128u) {
        const uint begin=chunk*p.partitionCount;
        const uint groups=begin<count?min(p.partitionCount,count-begin):0u;
        retainedSources.Store3((reservation.z+chunk)*16u,uint3(groups,1u,1u));
    }
}

// Only colors spanning multiple workgroups need a global stage.
static const uint dyCrossGroupColorMin=129u;
// Each cross-group color bounds at most three stage ends, including
// neighboring nonempty local runs. Task intervals own disjoint storage.
uint sourceDyResidentStageList(uint scratch,uint first) {
    return scratch+arena.Load(scratch+8u)+(first/dyCrossGroupColorMin)*12u;
}

bool sourceDyResidentTileRange(uint task,uint kind,
        out uint begin,out uint end,out uint step,out uint color) {
    begin=0u;end=0u;step=1u;color=0u;
    const uint address=p.taskBias+task*36u;
    // Color mode is immutable across the count and fill passes.
    // Errors from other color builders cannot remove a reserved tile.
    if(kind<2u && sourceDyTaskLoad(address+32u)!=0u)return false;
    const uint stageCount=arena.Load(p.resultTaskOffset+task*4u);
    if((stageCount!=0u)==(kind==0u))return false;
    const uint4 ranges=sourceDyTaskLoad4(address);
    const uint2 bodies=sourceDyTaskLoad2(address+16u);
    begin=0u;end=1u;step=1u;color=0u;
    if(kind==1u) {
        begin=bodies.x;end=bodies.y;step=128u;
    }else if(kind>=2u) {
        const uint stage=kind-2u;
        if(ranges.w<ranges.z || ranges.y<ranges.x ||
           ranges.y>arena.Load(p.integrationBias+20u) ||
           stageCount>2u*((ranges.y-ranges.x)/dyCrossGroupColorMin)+1u ||
           stageCount>p.frictionCount) {
            sourceDyTaskErrorOr(address+32u,0x02000000u);
            return false;
        }
        if(stage>=stageCount)return false;
        const uint scratch=arena.Load(p.integrationBias+28u);
        const uint list=sourceDyResidentStageList(scratch,ranges.x);
        const uint entry=arena.Load(list+stage*4u);
        const uint firstPartition=stage==0u?ranges.z:
            arena.Load(list+(stage-1u)*4u)&0x7fffffffu;
        const uint endPartition=entry&0x7fffffffu;
        if(firstPartition<ranges.z || endPartition>ranges.w ||
           firstPartition>=endPartition) {
            sourceDyTaskErrorOr(address+32u,0x02000000u);
            return false;
        }
        if((entry&0x80000000u)!=0u) {
            begin=firstPartition;end=endPartition;
            step=end-begin;
            color=0x80000000u;
        }else {
            if(endPartition-firstPartition!=1u) {
                sourceDyTaskErrorOr(address+32u,0x02000000u);
                return false;
            }
            color=firstPartition-ranges.z;
            const uint first=color==0u?ranges.x:
                arena.Load(p.partitionBias+(firstPartition-1u)*4u);
            const uint last=arena.Load(p.partitionBias+firstPartition*4u);
            if(last<first || last>ranges.y ||
               last-first<dyCrossGroupColorMin) {
                sourceDyTaskErrorOr(address+32u,0x02000000u);
                return false;
            }
            end=last-first;step=128u;
        }
    }
    if(end<begin) {
        sourceDyTaskErrorOr(address+32u,0x02000000u);
        return false;
    }
    return true;
}

// A packed tile covers a block of independent one-descriptor tasks.
bool sourceDyResidentPackedTask(uint task) {
    const uint address=p.taskBias+task*36u;
    return sourceDyTaskLoad(address+32u)==0u &&
           arena.Load(p.resultTaskOffset+task*4u)==0u &&
           sourceDyPackedTaskShape(sourceDyTaskLoad4(address),
                                  sourceDyTaskLoad2(address+16u));
}

void sourceDyBuildResidentFusedTiles(uint4 reservation,uint4 packedReservation,
                                    uint taskCount,uint lane) {
    if(lane==0u) {
        dyPartitionTileCount=0u;
        dyPackedTileCount=0u;
        dyCompactTaskCount=0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint compact=0u;
    for(uint first=0u;first<taskCount;first+=128u) {
        if(lane==0u)dyPackedTaskCount=0u;
        GroupMemoryBarrierWithGroupSync();
        const uint task=first+lane;
        if(task<taskCount) {
            uint begin,end,step,color;
            if(sourceDyResidentTileRange(task,0u,begin,end,step,color)) {
                ++compact;
                if(sourceDyResidentPackedTask(task)) {
                    InterlockedAdd(dyPackedTaskCount,1u);
                }else {
                    uint offset;
                    InterlockedAdd(dyPartitionTileCount,1u,offset);
                    if(offset<reservation.y)
                        arena.Store4(p.rowCount+(reservation.x+offset)*16u,
                                    uint4(task,0u,1u,0u));
                    else sourceDyTaskErrorOr(p.taskBias+task*36u+32u,0x02000000u);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if(lane==0u && dyPackedTaskCount!=0u) {
            uint offset;
            InterlockedAdd(dyPackedTileCount,1u,offset);
            if(offset<packedReservation.y)
                arena.Store4(p.rowCount+(packedReservation.x-offset)*16u,
                            uint4(first,first,first+min(128u,taskCount-first),0u));
            else sourceDyTaskErrorOr(p.taskBias+first*36u+32u,0x02000000u);
        }
    }
    if(compact!=0u)InterlockedAdd(dyCompactTaskCount,compact);
    AllMemoryBarrierWithGroupSync();
    // Each emitted tile owns at least one distinct compact task.
    const bool valid=dyPartitionTileCount<=reservation.y &&
        dyPackedTileCount<=packedReservation.y &&
        dyPackedTileCount<=reservation.y-dyPartitionTileCount;
    const uint count=valid?dyPartitionTileCount:0u;
    const uint packedCount=valid?dyPackedTileCount:0u;
    for(uint chunk=lane;chunk<reservation.w;chunk+=128u) {
        const uint begin=chunk*p.partitionCount;
        const uint groups=begin<count?min(p.partitionCount,count-begin):0u;
        retainedSources.Store3((reservation.z+chunk)*16u,uint3(groups,1u,1u));
    }
    for(uint chunk=lane;chunk<packedReservation.w;chunk+=128u) {
        const uint begin=chunk*p.partitionCount;
        const uint groups=begin<packedCount?min(p.partitionCount,packedCount-begin):0u;
        retainedSources.Store3((packedReservation.z+chunk)*16u,uint3(groups,1u,1u));
    }
    if(lane==0u) {
        if(!valid) {
            publishResidentTaskError(0u,0x02000000u);
        }
        const uint wide=taskCount-dyCompactTaskCount;
        retainedSources.Store(reservation.z*16u+12u,wide);
        arena.Store2(p.writebackBias+p.resultContactOffset,uint2(wide,count+packedCount));
    }
}

// Wide colors and narrow runs consume a shared response-bounded tile pool.
void sourceDyBuildResidentTiles(uint kind,uint lane) {
    const uint scratch=arena.Load(p.integrationBias+28u);
    const uint metadata=p.writebackBias+arena.Load(scratch+16u);
    const uint4 reservation=arena.Load4(metadata+(p.contactCount+kind)*16u);
    const uint4 packedReservation=kind==0u
        ?arena.Load4(metadata+(p.contactCount+3u+p.frictionCount)*16u):uint4(0u,0u,0u,0u);
    const uint sourceHeader=p.taskBias-arena.Load(scratch+24u);
    const uint4 header=scIslandWork.Load4(sourceHeader);
    const bool valid=header.x==0u && header.y<=p.patchCount &&
        header.z<=p.bodyCount && header.w<=p.orderCount;
    if(valid && arena.Load(scratch+32u)==header.y) {
        if(lane==0u) {
            if(kind>=2u)
                arena.Store(metadata+(p.contactCount+kind)*16u,
                            retainedSources.Load(reservation.z*16u+12u));
            if(kind==0u) {
                uint count=0u;
                for(uint chunk=0u;chunk<reservation.w;++chunk)
                    count+=retainedSources.Load((reservation.z+chunk)*16u);
                for(uint chunk=0u;chunk<packedReservation.w;++chunk)
                    count+=retainedSources.Load((packedReservation.z+chunk)*16u);
                arena.Store2(p.writebackBias+p.resultContactOffset,
                    uint2(0x80000000u|retainedSources.Load(reservation.z*16u+12u),count));
            }
        }
        return;
    }
    const uint taskCount=valid?header.y:0u;
    if(kind==0u) {
        sourceDyBuildResidentFusedTiles(reservation,packedReservation,taskCount,lane);
        return;
    }
    const uint2 wide=arena.Load2(sourceDyWideTaskHeader(scratch));
    const bool wideValid=valid && wide.x<=wide.y && wide.x<=taskCount;
    if(valid && !wideValid && lane==0u)
        publishResidentTaskError(0u,0x02000000u);
    const uint wideCount=wideValid?wide.x:0u;
    const uint wideList=sourceDyWideTaskList();
    if(lane==0u)dyPartitionTileCount=0u;
    GroupMemoryBarrierWithGroupSync();
    uint laneGroups=0u;
    for(uint item=lane;item<wideCount;item+=128u) {
        const uint task=arena.Load(wideList+item*4u);
        uint begin,end,step,color;
        if(!sourceDyResidentTileRange(task,kind,begin,end,step,color))continue;
        const uint width=end-begin;
        const uint groups=width/step+uint(width%step!=0u);
        if(kind>=2u) {
            laneGroups+=groups;
            continue;
        }
        uint offset;
        InterlockedAdd(dyPartitionTileCount,groups,offset);
        if(offset>reservation.y || groups>reservation.y-offset) {
            sourceDyTaskErrorOr(p.taskBias+task*36u+32u,0x02000000u);
            continue;
        }
        for(uint tile=0u;tile<groups;++tile) {
            const uint first=begin+tile*step;
            arena.Store4(p.rowCount+(reservation.x+offset+tile)*16u,
                uint4(task,first,first+min(step,end-first),color));
        }
    }
    if(kind>=2u) {
        uint laneOffset=0u;
        if(laneGroups!=0u)
            InterlockedAdd(dyPartitionTileCount,laneGroups,laneOffset);
        GroupMemoryBarrierWithGroupSync();
        if(lane==0u) {
            const uint poolAddress=metadata+(p.contactCount+2u+p.frictionCount)*16u;
            const uint2 pool=arena.Load2(poolAddress);
            const uint count=dyPartitionTileCount;
            uint offset=0u;
            arena.InterlockedAdd(poolAddress+8u,count,offset);
            if(count>reservation.y || offset>pool.y || count>pool.y-offset) {
                publishResidentTaskError(0u,0x02000000u);
                dyPartitionTileCount=0u;
                dyPartitionTileBase=0u;
            }else {
                dyPartitionTileBase=p.rowCount+(pool.x+offset)*16u;
                arena.Store(metadata+(p.contactCount+kind)*16u,
                            dyPartitionTileBase);
                retainedSources.Store(reservation.z*16u+12u,
                                      dyPartitionTileBase);
            }
        }
        AllMemoryBarrierWithGroupSync();
        if(dyPartitionTileCount!=0u && laneGroups!=0u)
            for(uint item=lane;item<wideCount;item+=128u) {
                const uint task=arena.Load(wideList+item*4u);
                uint begin,end,step,color;
                if(!sourceDyResidentTileRange(task,kind,begin,end,step,color))continue;
                const uint width=end-begin;
                const uint groups=width/step+uint(width%step!=0u);
                for(uint tile=0u;tile<groups;++tile) {
                    const uint first=begin+tile*step;
                    arena.Store4(dyPartitionTileBase+(laneOffset+tile)*16u,
                        uint4(task,first,first+min(step,end-first),color));
                }
                laneOffset+=groups;
            }
    }
    AllMemoryBarrierWithGroupSync();
    const uint count=dyPartitionTileCount<=reservation.y?dyPartitionTileCount:0u;
    for(uint chunk=lane;chunk<reservation.w;chunk+=128u) {
        const uint begin=chunk*p.partitionCount;
        const uint groups=begin<count?min(p.partitionCount,count-begin):0u;
        retainedSources.Store3((reservation.z+chunk)*16u,uint3(groups,1u,1u));
    }
}

// Other tiles of a wide task may report errors concurrently. All lanes
// must take the same preparation branch around workgroup barriers.
uint preparationError(uint errorAddress,uint lane) {
    if(lane==0u)dyPreparationError=sourceDyTaskLoad(errorAddress);
    GroupMemoryBarrierWithGroupSync();
    return dyPreparationError;
}

#ifndef FYZZXYZZY_DY_STAGE
#error Dy execution stage must be selected at compilation
#endif

static const bool dyIndependent=FYZZXYZZY_DY_STAGE==7 || FYZZXYZZY_DY_STAGE==15;
static const bool dyFused=FYZZXYZZY_DY_STAGE==0 || dyIndependent;
static const bool dyPrepare=FYZZXYZZY_DY_STAGE==8;
static const bool dyAuxiliary=FYZZXYZZY_DY_STAGE==3;

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint3 lane:SV_GroupThreadID) {
#if FYZZXYZZY_DY_STAGE == 1 || FYZZXYZZY_DY_STAGE == 6 || FYZZXYZZY_DY_STAGE == 10 || FYZZXYZZY_DY_STAGE == 11 || FYZZXYZZY_DY_STAGE == 12 || FYZZXYZZY_DY_STAGE == 13 || FYZZXYZZY_DY_STAGE == 14
    uint task=0u;
    bool precolored=false;
    if(sourceDyDeviceAdmission()) {
        const uint4 schedule=arena.Load4(p.integrationBias+16u);
        if(schedule.w==0u || arena.Load(schedule.w)!=64u)return;
        const uint headerAddress=p.taskBias-arena.Load(schedule.w+24u);
        const uint4 header=scIslandWork.Load4(headerAddress);
        if(header.x!=0u || header.y>schedule.z || header.z>schedule.x ||
           header.w>schedule.y)return;
        if(!dyPackedLocalContact && (p.launchControl&0x04000000u)!=0u) {
            const uint4 tile=arena.Load4(p.launchBegin-group.x*16u);
            task=tile.y+lane.x;
            if(tile.y>tile.z || tile.z>header.y || task>=tile.z ||
               !sourceDyResidentPackedTask(task))return;
            precolored=true;
        }else {
            const uint classes=scIslandWork.Load(headerAddress+32u);
            const bool singletonGraph=dyPackedLocalContact || (p.launchControl&0x10000000u)!=0u;
            if((classes&2u)==0u || (singletonGraph && (classes&1u)!=0u))return;
            const bool packedOnly=(header.y>1u || singletonGraph) && (classes&1u)==0u;
            const uint groups=(header.y>>7u)+uint((header.y&127u)!=0u);
            if(groups==0u || p.launchBegin==0u)return;
            const uint rows=1u+(groups-1u)/p.launchBegin;
            const uint columns=1u+(groups-1u)/rows;
            const uint index=group.x+group.y*columns;
            if(index>=groups)return;
            task=index*128u+lane.x;
            if(task>=header.y)return;
            const uint address=p.taskBias+task*36u;
            precolored=!dyPackedLocalContact && !packedOnly;
            if(precolored &&
               (sourceDyTaskLoad(address+32u)!=0u ||
                !sourceDyPackedTaskShape(sourceDyTaskLoad4(address),
                                         sourceDyTaskLoad2(address+16u))))return;
        }
    }else {
        const uint within=group.x*128u+lane.x;
        const uint count=(p.launchControl&0x03fffff0u)>>4u;
        if(within>=count)return;
        task=p.launchBegin+within;
    }
    sourceDySolvePackedTask(task,precolored);
#elif FYZZXYZZY_DY_STAGE == 4
    if((p.launchControl&0x80000000u)==0u)return;
    const uint4 schedule=arena.Load4(p.integrationBias+16u);
    const bool residentWide=(p.launchControl&0x0c000000u)==0x0c000000u;
    uint taskId=p.launchBegin+group.x;
    uint sourceCounts=0u,sourceHeader=0u;
    if(schedule.w!=0u && arena.Load(schedule.w)==64u) {
        sourceHeader=p.taskBias-arena.Load(schedule.w+24u);
        const uint4 header=scIslandWork.Load4(sourceHeader);
        if(header.x!=0u || header.y>schedule.z ||
           header.z>schedule.x || header.w>schedule.y)return;
        if(!residentWide)
            taskId+=group.y*scIslandWork.Load(sourceHeader+16u);
        if(taskId>=header.y)return;
        sourceCounts=arena.Load(schedule.w+60u);
    }else if(taskId>=schedule.z) {
        // Additional host-scheduled color groups own distinct body ranges.
        const uint ordinal=(taskId-schedule.z)*128u+lane.x;
        const uint source=arena.Load(p.integrationBias+36u);
        if(source!=0u && ordinal<p.bodyCount)
            sourceDyPrepareSolverBody(ordinal,source);
        return;
    }
    if(!residentWide && taskId==0u && schedule.z==1u && p.bodyCount<=128u) {
        const uint source=arena.Load(p.integrationBias+36u);
        if(source!=0u) {
            [branch]
            if(lane.x<p.bodyCount) {
                const uint flags=sourceDyIntegrationFlags(lane.x);
                if(sourceCounts==0u || (flags&1u)==0u ||
                   sourceDyRespondingSource(lane.x,sourceCounts,sourceHeader))
                    sourceDyPrepareSolverBody(lane.x,source);
            }
            AllMemoryBarrierWithGroupSync();
        }
    }
    const uint t=p.taskBias+taskId*36u;
    const uint endError=t+32u;
    sourceDyPartitionTask(taskId,schedule.w,endError,lane.x);
    AllMemoryBarrierWithGroupSync();
    if(sourceDyTaskLoad(endError)!=0u) {
        if(lane.x==0u) {
            if(residentWide) {
                sourceDyRejectScheduleReuse(schedule.w);
                arena.Store(p.resultTaskOffset+taskId*4u,0u);
            }
            publishTaskError(taskId,sourceDyTaskLoad(endError));
        }
        return;
    }
    // Each retained color owner publishes its exact partition and stage ranges.
    if(residentWide && lane.x==0u && dyReuseColors!=0u) {
        if(arena.Load(p.resultTaskOffset+taskId*4u)!=0u)
            sourceDyRecordWideTask(schedule.w,taskId,endError);
    }
    if(residentWide && lane.x==0u && dyReuseColors==0u) {
        const uint4 ranges=sourceDyTaskLoad4(t);
        const uint2 bodyRange=sourceDyTaskLoad2(t+16u);
        const uint record=sourceDyRetainedTask(taskId);
        arena.Store4(record,uint4(ranges.xy,bodyRange));
        arena.Store(record+16u,ranges.w);
        uint stageCount=0u;
        if(ranges.y-ranges.x>=512u &&
           bodyRange.y-bodyRange.x>=512u) {
            const uint scratch=schedule.w;
            const uint list=sourceDyResidentStageList(scratch,ranges.x);
            const uint capacity=3u*((ranges.y-ranges.x)/dyCrossGroupColorMin);
            uint first=ranges.x;
            uint runBegin=ranges.z;
            for(uint color=ranges.z;color<ranges.w;++color) {
                const uint last=arena.Load(p.partitionBias+color*4u);
                if(last<first || last>ranges.y) {
                    sourceDyTaskErrorOr(endError,0x02000000u);
                    break;
                }
                if(last-first>=dyCrossGroupColorMin) {
                    const uint needed=1u+uint(color>runBegin);
                    if(stageCount>capacity || needed>capacity-stageCount) {
                        sourceDyTaskErrorOr(endError,0x02000000u);
                        break;
                    }
                    if(color>runBegin)
                        arena.Store(list+4u*stageCount++,color|0x80000000u);
                    arena.Store(list+4u*stageCount++,color+1u);
                    runBegin=color+1u;
                }
                first=last;
            }
            if(first!=ranges.y)
                sourceDyTaskErrorOr(endError,0x02000000u);
            if(stageCount!=0u && runBegin<ranges.w) {
                if(stageCount>=capacity)
                    sourceDyTaskErrorOr(endError,0x02000000u);
                else arena.Store(list+4u*stageCount++,ranges.w|0x80000000u);
            }
            if(sourceDyTaskLoad(endError)!=0u) {
                sourceDyRejectScheduleReuse(scratch);
                publishTaskError(taskId,sourceDyTaskLoad(endError));
                stageCount=0u;
            }
        }
        arena.Store(p.resultTaskOffset+taskId*4u,stageCount);
        if(stageCount!=0u)sourceDyRecordWideTask(schedule.w,taskId,endError);
    }
#elif FYZZXYZZY_DY_STAGE == 5
    if((p.launchControl&0x0c000000u)==0x0c000000u)
        sourceDyBuildResidentTiles(p.launchBegin+group.x,lane.x);
    else
        sourceDyBuildPartitionTiles(p.launchBegin+group.x,lane.x);
#else
    uint phase=dyFused?fusedTask:p.launchControl&15u;
    uint index=p.launchBegin+group.x;
    const bool terminal=dyAuxiliary && phase==publishAndFreeBodies;
    if(terminal) {
        const uint tasks=arena.Load(p.integrationBias+24u);
        const uint errorGroups=tasks/128u+uint((tasks&127u)!=0u);
        if(index<errorGroups)phase=publishErrors;
        else {
            phase=freeBodyTile;
            index-=errorGroups;
        }
    }
    const bool residentWide=phase!=freeBodyTile &&
        (p.launchControl&0x0c000000u)==0x0c000000u;
    const bool devicePartitions=(p.launchControl&0x80000000u)!=0u;
    const bool indirectPartition=phase==partitionTile &&
        (p.launchControl&0x10000000u)!=0u;
    const uint iter=phase==partitionTile || phase==motionTile
        ?(p.launchControl>>4u)&511u:(p.launchControl&0x1fffffffu)>>4u;
    uint admittedTasks=0xffffffffu;
    uint admittedBodies=0xffffffffu;
    bool deviceBodyOrder=false;
    uint admittedDispatchX=0u;
    uint sourceCounts=0u,sourceHeaderBias=0u;
    // A submitted Sc island graph can differ from CPU-predicted counts
    // because contact activation is owned by resident Gu history. Reject
    // the entire numerical epoch before initializing any solver body.
    // The task error report still runs, including compact-only scenes.
    if(devicePartitions) {
        const uint4 schedule=arena.Load4(p.integrationBias+16u);
        const bool publishHeader=dyAuxiliary && phase==publishErrors &&
            index==0u && lane.x==0u && (terminal || sourceDyDeviceAdmission());
        if(schedule.w!=0u && arena.Load(schedule.w)==64u) {
            const uint taskOffset=arena.Load(schedule.w+24u);
            const uint sourceHeader=p.taskBias-taskOffset;
            const uint4 header=scIslandWork.Load4(sourceHeader);
            if(publishHeader)
                arena.Store4(p.writebackBias+p.resultTaskOffset,header);
            const uint classes=scIslandWork.Load(sourceHeader+32u);
            const bool singletonViolation=dyAuxiliary &&
                (p.launchControl&0x40000000u)!=0u && header.y!=0u &&
                ((classes&1u)!=0u || (classes&2u)==0u ||
                 header.y!=header.z || header.y!=header.w);
            if(header.x!=0u || header.y>schedule.z ||
               header.z>schedule.x || header.w>schedule.y || singletonViolation) {
                if(phase==publishErrors) {
                    const uint task=index*128u+lane.x;
                    if(task<schedule.z) {
                        if(terminal)publishResidentTaskError(task,0x01000000u);
                        else publishTaskError(task,0x01000000u);
                    }
                }
                return;
            }
            admittedTasks=header.y;
            admittedBodies=header.z;
            sourceCounts=arena.Load(schedule.w+60u);
            sourceHeaderBias=sourceHeader;
            deviceBodyOrder=arena.Load(schedule.w+56u)==0u;
            admittedDispatchX=scIslandWork.Load(sourceHeader+16u);
        }else if(publishHeader) {
            arena.Store4(p.writebackBias+p.resultTaskOffset,uint4(1u,0u,0u,0u));
        }
    }
    const bool compactIntegrate=dyAuxiliary && phase==compactIntegration;
    const bool compactPrepare=dyPrepare && phase==compactPreparation;
    const bool compactTask=dyFused || compactIntegrate || compactPrepare;
    if(compactTask && !residentWide && admittedTasks!=0xffffffffu)
        index+=group.y*admittedDispatchX;
    if(dyAuxiliary && phase==initializeBodiesTile) {
        // Device Sc has already selected the responding body ordinals.
        // Joint graphs retain their nonresponding kinematic row inputs.
        const uint item=index*128u+lane.x;
        const uint count=deviceBodyOrder?admittedBodies:p.bodyCount;
        if(item<count) {
            const uint ordinal=deviceBodyOrder
                ?sourceDyBodyOrdinal(item):item;
            if(ordinal<p.bodyCount) {
                const uint flags=sourceDyIntegrationFlags(ordinal);
                if(sourceCounts!=0u && (flags&1u)!=0u &&
                   !sourceDyRespondingSource(ordinal,sourceCounts,sourceHeaderBias))
                    return;
                sourceDyPrepareSolverBody(ordinal,arena.Load(p.integrationBias+36u));
            }
        }
        return;
    }
    const bool freeBody=dyAuxiliary && phase==freeBodyTile;
    const bool fused=dyFused;
    uint taskId=0u,endError=0u;
    uint2 bodies;
    uint freePrefix=0u;
    [branch]
    if(freeBody) {
        // Concatenate potentially free candidates and the explicit free suffix.
        // Nonresponding trailing solver rows own no integration work.
        freePrefix=sourceCounts!=0u && admittedBodies!=p.bodyCount?p.prepCount:0u;
        const uint total=arena.Load(p.integrationBias+32u);
        const uint count=freePrefix+total-p.bodyCount;
        const uint begin=index*128u;
        const uint end=min(begin+128u,count);
        if(begin>=end)return;
        bodies=uint2(begin,end);
    } else {
        uint2 iters=uint2(0u,0u),descriptors=uint2(0u,0u);
        uint2 partitions=uint2(0u,1u);
        bool localRun=false;
        {
            const uint4 schedule=arena.Load4(p.integrationBias+16u);
            if(dyAuxiliary && phase==publishErrors) {
                const uint task=index*128u+lane.x;
                if(task<schedule.z) {
                    const uint address=p.taskBias+task*36u+32u;
                    if(terminal)
                        publishResidentTaskError(task,task<admittedTasks
                            ?scIslandWork.Load(address):0u);
                    else
                        publishTaskError(task,task<admittedTasks
                            ?sourceDyTaskLoad(address):0u);
                }
                return;
            }
            const bool residentTile=residentWide;
            if(!residentTile && index>=admittedTasks)return;

            // A frame containing only compact tasks uses direct task indices.
            uint4 tile=uint4(index,0u,0u,0u);
            [branch]
            if(devicePartitions) {
                const uint tileOffset=arena.Load(schedule.w+16u);
                if(residentWide && indirectPartition)
                    tile=arena.Load4(arena.Load(p.launchBegin)+
                                     p.resultTaskOffset+group.x*16u);
                else if(indirectPartition || residentTile)
                    tile=arena.Load4(p.launchBegin+group.x*16u);
                else if(tileOffset!=0u)
                    tile=arena.Load4(p.writebackBias+tileOffset+index*16u);
            } else if(schedule.w!=0u)
                tile=arena.Load4(schedule.w+index*16u);
            const uint t=p.taskBias+tile.x*36u;
            taskId=tile.x;
            endError=t+32u;
            if(compactTask && sourceDyTaskLoad(endError)!=0u)return;
            iters=sourceDyTaskLoad2(t+24u);
            descriptors=tile.yz;
            bodies=tile.yz;
            localRun=residentWide && phase==partitionTile &&
                (tile.w&0x80000000u)!=0u;
            if(localRun) {
                const uint4 ranges=sourceDyTaskLoad4(t);
                partitions=tile.yz;
                if(partitions.x<ranges.z || partitions.y>ranges.w ||
                   partitions.x>=partitions.y) {
                    if(lane.x==0u)sourceDyTaskErrorOr(endError,0x02000000u);
                    return;
                }
                descriptors=uint2(partitions.x==ranges.z?ranges.x:
                    arena.Load(p.partitionBias+(partitions.x-1u)*4u),
                    arena.Load(p.partitionBias+(partitions.y-1u)*4u));
            }else if(devicePartitions && phase==partitionTile) {
                const uint4 ranges=sourceDyTaskLoad4(t);
                if(tile.w>=ranges.w-ranges.z)return;
                const uint partition=ranges.z+tile.w;
                const uint start=tile.w==0u?ranges.x:
                    arena.Load(p.partitionBias+(partition-1u)*4u);
                const uint finish=arena.Load(p.partitionBias+partition*4u);
                descriptors=uint2(min(finish,start+tile.y),
                                  min(finish,start+tile.z));
                if(descriptors.x>=descriptors.y)return;
            }
            if(compactTask) {
                const uint4 ranges=sourceDyTaskLoad4(t);
                descriptors=ranges.xy;
                partitions=ranges.zw;
                bodies=sourceDyTaskLoad2(t+16u);
                if(descriptors.x>descriptors.y || descriptors.y>schedule.y ||
                   partitions.x>partitions.y || partitions.y>p.partitionCount ||
                   bodies.x>bodies.y || bodies.y>schedule.x) {
                    if(lane.x==0u) {
                        sourceDyTaskErrorOr(endError,4u);
                        publishTaskError(tile.x,4u);
                    }
                    return;
                }
            }
            // Device-admitted single-constraint tasks have a packed owner.
            if(compactTask && !residentWide && devicePartitions &&
               sourceDyDeviceAdmission() &&
               sourceDyPackedTaskShape(sourceDyTaskLoad4(t),bodies))return;
        }
        if(dyAuxiliary && phase==motionTile) {
            if(iter+1u==iters.x && sourceDyTaskLoad(endError)==0u)
                for(uint i=bodies.x+lane.x;i<bodies.y;i+=128u)
                    saveMotion(i,endError);
            return;
        }
#if FYZZXYZZY_DY_STAGE == 0 || FYZZXYZZY_DY_STAGE == 7 || FYZZXYZZY_DY_STAGE == 15 || FYZZXYZZY_DY_STAGE == 8 || FYZZXYZZY_DY_STAGE == 2 || FYZZXYZZY_DY_STAGE == 9
        const bool initializedMotion=arena.Load(p.integrationBias+36u)!=0u;
        const bool independent=compactTask && devicePartitions &&
            partitions.y-partitions.x==1u && descriptors.y>descriptors.x;
        if(independent &&
           arena.Load(p.partitionBias+partitions.x*4u)!=descriptors.y) {
            if(lane.x==0u) {
                sourceDyTaskErrorOr(endError,4u);
                publishTaskError(taskId,4u);
            }
            return;
        }
#if FYZZXYZZY_DY_STAGE == 8
        // Packed tasks and initialized independent rows have local preparation.
        // Other tasks publish materialized rows before numerical execution.
        if(preparationError(endError,lane.x)!=0u)return;
        const uint scratch=arena.Load(p.integrationBias+28u);
        const uint recordBytes=devicePartitions && scratch!=0u
            ?arena.Load(scratch):0u;
        if(recordBytes!=24u && recordBytes!=64u) {
            admitPcmContactExtents(descriptors.x,descriptors.y,lane.x,endError);
            AllMemoryBarrierWithGroupSync();
            const uint error=preparationError(endError,lane.x);
            if(error!=0u) {
                if(compactPrepare && lane.x==0u)publishTaskError(taskId,error);
                return;
            }
        }
        if(independent && !initializedMotion) {
            for(uint i=bodies.x+lane.x;i<bodies.y;i+=128u)
                saveMotion(i,endError);
        }
        if(!(independent && initializedMotion)) {
            prepareConstraints(descriptors.x,descriptors.y,lane.x,endError);
            if(compactPrepare) {
                AllMemoryBarrierWithGroupSync();
                if(lane.x==0u)publishTaskError(taskId,sourceDyTaskLoad(endError));
            }
        }
        return;
#elif FYZZXYZZY_DY_STAGE == 7 || FYZZXYZZY_DY_STAGE == 15
        if(!independent || sourceDyTaskLoad(endError)!=0u)return;
        for(uint i=descriptors.x+lane.x;i<descriptors.y;i+=128u) {
            const uint4 desc=sourceDyNumericalDescriptor(i);
            if(sourceDyTaskLoad(endError)!=0u)break;
            SourceDySolverPair unusedState,unusedBiasedState;
#if FYZZXYZZY_DY_STAGE == 15
            if(desc.w==0u)continue;
            SourceDyPreparedJoint prepared=(SourceDyPreparedJoint)0;
            if(initializedMotion)
                prepareJointRows(desc,0u,1u,endError,true,(SourceDyLaneBodies)0,prepared);
            if(sourceDyTaskLoad(endError)!=0u)break;
            sourceDySolveExclusiveJoint(desc,iters,false,endError,
                                        prepared,true,unusedState,unusedBiasedState);
#else
            if(desc.w!=0u)continue;
            SourceDyPreparedNormal normal=(SourceDyPreparedNormal)0;
            SourceDyPreparedFriction friction=(SourceDyPreparedFriction)0;
            if(initializedMotion)
                prepareContactConstraint(desc,0u,1u,endError,true,(SourceDyLaneBodies)0,normal,friction);
            if(sourceDyTaskLoad(endError)!=0u)break;
            sourceDySolveExclusiveContact(desc,iters,false,endError,
                                          normal,friction,true,unusedState,unusedBiasedState);
#endif
        }
        AllMemoryBarrierWithGroupSync();
        if(lane.x==0u)publishTaskError(taskId,sourceDyTaskLoad(endError));
        return;
#else
        if(independent)return;
        // Initial resident-wide rows are prepared by their numerical owners.
#if FYZZXYZZY_DY_STAGE == 9
        if(iter!=0u || iters.x==0u) {
            if(lane.x==0u)sourceDyTaskErrorOr(endError,4u);
            return;
        }
        if(preparationError(endError,lane.x)!=0u)return;
#else
        if(sourceDyTaskLoad(endError)!=0u)return;
#endif
        const bool singleLaneTask=fused &&
            descriptors.y-descriptors.x==1u &&
            partitions.y-partitions.x==1u &&
            bodies.y-bodies.x<=2u;
        bool serialPartitions=false;
        if(fused && partitions.y-partitions.x>=32u &&
           descriptors.y-descriptors.x==partitions.y-partitions.x) {
            // A narrow, deeply dependent island may have thousands of
            // singleton colors. All of those writes occur in the same
            // lane, so per-color group barriers have no consumer.
            if(lane.x==0u) {
                uint begin=descriptors.x;
                dySingletonPartitions=1u;
                for(uint color=partitions.x;color<partitions.y;++color) {
                    const uint end=arena.Load(p.partitionBias+color*4u);
                    if(end-begin!=1u) {
                        dySingletonPartitions=0u;
                        break;
                    }
                    begin=end;
                }
            }
            AllMemoryBarrierWithGroupSync();
            serialPartitions=dySingletonPartitions!=0u;
        }
        const uint ownedTaskLength=fused && devicePartitions &&
            !serialPartitions && descriptors.y>descriptors.x
            ?arena.Load(p.descriptorBias+descriptors.x*16u+12u)>>18u:0u;
        const bool ownedTask=ownedTaskLength>1u &&
            ownedTaskLength==partitions.y-partitions.x;
        const bool fixedRun=ownedTask || (fused && serialPartitions);
        if(fused || phase==partitionTile) {
            const uint total=iters.x+max(iters.y,1u);
            if(!fused && iter>=total)return;
            const uint endIteration=fused?total:min(iter+1u,total);
            const uint steps=fixedRun?(initializedMotion?1u:2u):
                endIteration-(fused?0u:iter);
            for(uint step=0u;step<steps;++step) {
                const uint2 iterations=fixedRun
                    ?(initializedMotion?uint2(0u,total):
                        step==0u?uint2(0u,iters.x):uint2(iters.x,total))
                    :uint2((fused?0u:iter)+step,(fused?0u:iter)+step+1u);
                if(fused || phase==partitionTile) {
                    const bool captureMotion=initializedMotion &&
                        (fused || (residentWide && phase==partitionTile));
                    {
                        uint begin=descriptors.x;
                        uint partition=partitions.x;
                        uint end=descriptors.y;
                        if(!fixedRun && (fused || localRun) && partition<partitions.y)
                            end=arena.Load(p.partitionBias+partition*4u);
                        while(partition<partitions.y) {
                            // Consecutive singleton colors have the same
                            // lane owner and can stream in source order.
                            const uint width=end-begin;
                            const bool singleton=(!dyWideInitial || localRun) &&
                                (fixedRun?serialPartitions:width==1u);
                            uint nextEnd=end,ownedLength=0u;
                            if(fixedRun) {
                                ownedLength=ownedTaskLength;
                                partition=partitions.y;
                            }else {
                                if(devicePartitions && (fused || localRun) &&
                                   width>=2u && width<=dyOwnedWidth)
                                    ownedLength=arena.Load(
                                        p.descriptorBias+begin*16u+12u)>>18u;
                                if(ownedLength>1u) {
                                    if(ownedLength>partitions.y-partition ||
                                       ownedLength>descriptors.y-begin) {
                                        if(lane.x==0u)
                                            sourceDyTaskErrorOr(endError,0x02000000u);
                                        break;
                                    }
                                    partition+=ownedLength;
                                    end=arena.Load(p.partitionBias+(partition-1u)*4u);
                                    nextEnd=partition<partitions.y?
                                        arena.Load(p.partitionBias+partition*4u):end;
                                } else {
                                    ++partition;
                                    if(fused || localRun) {
                                        while(partition<partitions.y) {
                                            nextEnd=arena.Load(
                                                p.partitionBias+partition*4u);
                                            if(!singleton || nextEnd-end!=1u)break;
                                            end=nextEnd;
                                            ++partition;
                                        }
                                    }
                                }
                            }
                            const bool retained=ownedLength>1u || singleton;
                            if(!retained || lane.x<(singleton?1u:dyOwnedWidth))
                                solveNumericalRun(begin,
                                    retained && !singleton?ownedLength:end-begin,
                                    lane.x,retained && !singleton?1u<<lane.x:0u,
                                    retained,iters,iterations,
                                    endError,captureMotion);
                            // The final range hands off at integration
                            // or the dispatch boundary.
                            const bool nextPartition=partition<partitions.y;
                            const bool nextIteration=fused &&
                                iterations.y<endIteration;
                            if(!fixedRun && !singleLaneTask && (fused || localRun) &&
                               (nextPartition || nextIteration))
                                AllMemoryBarrierWithGroupSync();
                            begin=end;
                            end=nextEnd;
                        }
                    }
                }
                if(fused && !initializedMotion &&
                   iterations.y==iters.x) {
                    if(fixedRun)AllMemoryBarrierWithGroupSync();
                    if(singleLaneTask) {
                        // Keep both snapshots with the numerical writer.
                        if(lane.x==0u)
                            for(uint i=bodies.x;i<bodies.y;++i)
                                saveMotion(i,endError);
                    } else {
                        for(uint i=bodies.x+lane.x;i<bodies.y;i+=128u)
                            saveMotion(i,endError);
                        if(fused)AllMemoryBarrierWithGroupSync();
                    }
                }
            }
            if(!fused)return;
        }
#endif
#endif
    }
    if(fused) {
        AllMemoryBarrierWithGroupSync();
        if(lane.x==0u)publishTaskError(taskId,sourceDyTaskLoad(endError));
        return;
    }
    if(dyAuxiliary && (compactIntegrate || phase==integrationTile || freeBody)) {
        const uint motionReport=freeBody && bodies.x<freePrefix
            ?arena.Load(p.integrationBias+96u):0u;
        if(motionReport!=0u) {
            if(lane.x==0u)dyInactiveMotionCount=0u;
            GroupMemoryBarrierWithGroupSync();
        }
        for(uint i=bodies.x+lane.x;i<bodies.y;i+=128u) {
            uint ordinal=i;
            [branch]
            if(freeBody) {
                if(i<freePrefix)
                    ordinal=p.prepBias!=0u?arena.Load(p.prepBias+i*4u):i;
                else ordinal=p.bodyCount+(i-freePrefix);
            }else {
                ordinal=sourceDyBodyOrdinal(i);
                if(ordinal>=p.bodyCount) {
                    sourceDyTaskErrorOr(endError,8u);
                    continue;
                }
            }
            if(freeBody && ordinal<p.bodyCount) {
                const uint flags=sourceDyIntegrationFlags(ordinal);
                if((flags&1u)==0u)continue;
                const uint root=scIslandWork.Load(
                    sourceHeaderBias+48u+ordinal*4u);
                if(root<p.bodyCount &&
                   scIslandWork.Load(sourceHeaderBias+sourceCounts+
                                     root*24u+20u)!=invalidBody)
                    continue;
                // Sleep-ready sources require an active accurate component.
                if((flags&0x8000u)!=0u) {
                    if(root>=p.bodyCount ||
                       scIslandWork.Load(sourceHeaderBias+sourceCounts+
                                         root*24u+8u)==0u) {
                        const uint input=sourceDyIntegrationRecord(ordinal);
                        const uint destination=sourceDyPoseResultAddress(sourceDyResultOrdinal(input,flags,ordinal));
                        arena.Store(destination+28u,root<p.bodyCount?2u:0u);
                        if(motionReport!=0u) {
                            const uint report=p.writebackBias+motionReport;
                            if(root<p.bodyCount) {
                                InterlockedAdd(dyInactiveMotionCount,1u);
                                // Already dormant sources emit no new event.
                                if((flags&sourceDyWakeIntegrationFlag)==0u)
                                    sourceDyPublishDeactivation(report,ordinal);
                            }else sourceDyRejectMotion(ordinal);
                        }
                        continue;
                    }
                }
            }
            integrateBody(ordinal,freeBody);
        }
        if(motionReport!=0u) {
            GroupMemoryBarrierWithGroupSync();
            if(lane.x==0u && dyInactiveMotionCount!=0u)
                arena.InterlockedAdd(p.writebackBias+motionReport,0u-dyInactiveMotionCount);
        }
    }
    if(compactIntegrate) {
        AllMemoryBarrierWithGroupSync();
        if(lane.x==0u)publishTaskError(taskId,sourceDyTaskLoad(endError));
    }
#endif
}
