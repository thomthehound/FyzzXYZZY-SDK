// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

// Accurate island admission consumes Sc's existing EdgeIndex touch state.
// Stable BodyId endpoints are projected once into eligible-node ordinals.
// Immovable endpoints project to INVALID and never merge two islands.
// The output stays in original Sc edge order for Dy descriptor lowering.
#ifdef __spirv__
[[vk::binding(0,0)]]
#endif
RWByteAddressBuffer scEdges:register(u0,space0);
#ifdef __spirv__
[[vk::binding(1,0)]]
#endif
RWByteAddressBuffer edgeHistory:register(u1,space0);
#ifdef __spirv__
[[vk::binding(2,0)]]
#endif
RWByteAddressBuffer nodeFlags:register(u2,space0);
#ifdef __spirv__
[[vk::binding(3,0)]]
#endif
RWByteAddressBuffer work:register(u3,space0);
#ifdef __spirv__
[[vk::binding(4,0)]]
#endif
RWByteAddressBuffer taskDispatch:register(u4,space0);
#ifdef __spirv__
[[vk::binding(5,0)]]
#endif
RWByteAddressBuffer actorWords:register(u5,space0);
#ifdef __spirv__
[[vk::binding(6,0)]]
#endif
RWByteAddressBuffer contactSources:register(u6,space0);
#ifdef __spirv__
[[vk::binding(7,0)]]
#endif
RWByteAddressBuffer contactOrder:register(u7,space0);

struct Parameters {
    uint edgeBias,touchBias,nodeBias,workBias;
    uint rootBias,countBias,admissionBias,taskBias;
    uint blockBias,nodeCount,edgeCount,edgeCapacity;
    uint phase,first,maxGroups,blockCount;
    // responseBiasB holds the contact producer epoch in the activity phase.
    uint responseBiasA,responseBiasB,histBias,primaryCapacity;
    uint tokenBias,radixFlags,bodyOrderBias,sortCapacity;
    uint responseOrderBias,jointRowCount,fullDescriptorCount,blockTilesBias;
    // In canonical admission fullDescriptorCount carries the actor-word view bias.
    uint extentBias,maxGroupsY,contactAdmissionBias,contactPrefixBias;
};
#ifdef __spirv__
[[vk::push_constant]] Parameters p;
#else
ConstantBuffer<Parameters> p:register(b0,space0);
#endif

static const uint invalid=0xffffffffu;
static const uint contactEdge=0u;
static const uint numericalExtentValid=0x80000000u;
static const uint numericalLocalNormal=0x40000000u;
static const uint numericalPcm=0x20000000u;
// The prefix assigns materialized normals, public normals and PCM working slots.
uint3 contactRowCounts(uint extent) {
    const uint emitted=(extent&numericalExtentValid)!=0u?extent&255u:0u;
    return uint3((extent&numericalLocalNormal)==0u?emitted:0u,emitted,
                 uint((extent&numericalPcm)!=0u));
}
static const uint jointEdge=1u;
static const uint noResponse=2u;
static const uint reverseContact=4u;
static const uint deviceJoint=16u;
static const uint nonrespondingNode=0x20000u;
static const uint requireContactTask=0x40000u;
static const uint kinematicAwake=32u;
static const uint retainedContact=64u;
static const uint reuseOrdering=1u,reuseTaskRanges=2u;
static const uint permittedKinds=jointEdge|noResponse|deviceJoint|reverseContact|
    kinematicAwake|retainedContact;
static const uint stableEndpoints=0x100u,projectEndpoints=0x200u;
static const uint isolatedContact=128u;
static const uint pcmContact=0x80000000u;
static const uint orderedCandidates=0x400u;
static const uint edgeContactAdmission=0x800u;
static const uint kinematicA=256u,kinematicB=512u;
static const uint actorDynamic=1u<<16u,actorResponse=1u<<17u,actorAlive=1u<<18u;
static const uint actorKinematicAwake=1u<<19u,actorKinematic=1u<<22u;
static const uint actorActive=1u<<20u,actorSleeping=1u<<21u;

// The existing admission record retains the endpoint projection. Only
// a changed graph or a replaced work allocation needs to resolve BodyIds.
uint4 graphEdge(uint item,out uint kind) {
    if((p.radixFlags&stableEndpoints)!=0u) {
        const uint address=p.admissionBias+item*24u;
        const uint4 record=work.Load4(address);
        kind=work.Load(address+20u);
        return record.yzwx;
    }
    const uint input=p.edgeBias+item*20u;
    kind=scEdges.Load(input+16u);
    return scEdges.Load4(input);
}
uint actorId(uint ordinal) {
    const uint bytes=(p.radixFlags&orderedCandidates)!=0u
        ?p.jointRowCount*16u:p.edgeCount*20u;
    return scEdges.Load(p.edgeBias+bytes+ordinal*4u);
}
uint admissionNodeWord(uint node) {
    if((p.radixFlags&orderedCandidates)!=0u) {
        const uint word=actorWords.Load(p.fullDescriptorCount+actorId(node)*4u);
        return (word&0xffffu)|((word&actorActive)>>4u)|
            ((word&actorSleeping)>>2u)|requireContactTask;
    }
    return nodeFlags.Load(p.nodeBias+node*4u);
}
uint wakeTailBase() {
    return (p.radixFlags&orderedCandidates)!=0u?0u:p.nodeCount;
}
// During admission blockBias carries the actor slot extent.
void scatterActorOrdinal(uint ordinal) {
    work.Store(p.histBias+actorId(ordinal)*4u,ordinal);
}
uint actorOrdinal(uint id) {
    if(id==invalid)return invalid;
    if(id>=p.blockBias)return p.nodeCount;
    const uint ordinal=work.Load(p.histBias+id*4u);
    if(ordinal>=p.nodeCount)return p.nodeCount;
    return actorId(ordinal)==id?ordinal:p.nodeCount;
}
uint projectCandidateEndpoint(uint id,uint actorCount,uint kinematicBit,inout uint kind) {
    if(id>=actorCount)return p.nodeCount;
    const uint word=actorWords.Load(p.fullDescriptorCount+id*4u);
    if((word&actorAlive)==0u)return p.nodeCount;
    if((kind&jointEdge)==0u && (word&actorResponse)==0u)kind|=noResponse;
    if((word&actorDynamic)!=0u)return actorOrdinal(id);
    if((word&actorKinematic)!=0u)kind|=kinematicBit;
    return invalid;
}
uint3 candidateContactRecord(uint edge) {
    uint bytes;
    contactSources.GetDimensions(bytes);
    return contactSources.Load3(bytes-p.edgeCapacity*12u+edge*12u);
}
// The encounter order addresses stable manager slots independently
// of the extent of the retained topology allocation.
uint4 candidateSourceEdge(uint item) {
    if(item<p.jointRowCount)return scEdges.Load4(p.edgeBias+item*16u);
    uint bytes;
    contactOrder.GetDimensions(bytes);
    const uint edge=contactOrder.Load(bytes-p.primaryCapacity*4u+(item-p.jointRowCount)*4u);
    if(edge>=p.edgeCapacity)return uint4(invalid,invalid,invalid,0u);
    return uint4(edge,candidateContactRecord(edge));
}
uint4 projectGraphEdge(uint item,out uint kind) {
    if((p.radixFlags&projectEndpoints)==0u)return graphEdge(item,kind);
    const bool ordered=(p.radixFlags&orderedCandidates)!=0u;
    const uint input=p.edgeBias+item*20u;
    uint4 edge;
    if(ordered) {
        edge=candidateSourceEdge(item);
        kind=edge.w&~(isolatedContact|retainedContact|pcmContact);
        edge.w=(kind&jointEdge)!=0u?item:item-p.jointRowCount;
        uint bytes;
        actorWords.GetDimensions(bytes);
        const uint actorCount=(bytes-p.fullDescriptorCount)/4u;
        edge.y=projectCandidateEndpoint(edge.y,actorCount,kinematicA,kind);
        edge.z=projectCandidateEndpoint(edge.z,actorCount,kinematicB,kind);
    }else {
        edge=scEdges.Load4(input);
        kind=scEdges.Load(input+16u)&~isolatedContact;
        edge.yz=uint2(actorOrdinal(edge.y),actorOrdinal(edge.z));
    }
    return edge;
}
void storeGraphEdge(uint item,uint4 edge,uint kind) {
    const uint address=p.admissionBias+item*24u;
    work.Store4(address,edge.wxyz);
    work.Store(address+20u,kind);
}

void reject(uint bits) {
    uint previous;
    work.InterlockedOr(p.workBias,bits,previous);
}
void clearNumericalDispatches() {
    taskDispatch.Store3(0u,uint3(0u,1u,1u));
    taskDispatch.Store3(16u,uint3(0u,1u,1u));
}
void invalidateDispatch() {
    work.Store3(p.workBias+16u,uint3(0u,1u,1u));
    clearNumericalDispatches();
}
void resetDispatch() {
    work.Store4(p.workBias+16u,uint4(0u,1u,1u,p.edgeCount));
    clearNumericalDispatches();
}
uint taskClasses(uint bodies,uint edges) {
    return uint(bodies!=1u || edges!=1u) |
           (uint(edges==1u && bodies>=1u && bodies<=2u)<<1u);
}

uint3 numericalGrid(uint groups) {
    const uint y=groups==0u?1u:1u+(groups-1u)/p.maxGroups;
    const uint x=groups==0u?0u:1u+(groups-1u)/y;
    return uint3(x,y,1u);
}

void publishDispatch(uint taskCount,uint classes) {
    const bool packedOnly=taskCount>1u && (classes&1u)==0u;
    const uint packedGroups=(classes&2u)!=0u
        ?(taskCount>>7u)+uint((taskCount&127u)!=0u):0u;
    const uint3 cooperative=numericalGrid(packedOnly?0u:taskCount);
    const uint3 packed=numericalGrid(packedGroups);
    if(cooperative.y>p.maxGroupsY || packed.y>p.maxGroupsY) {
        reject(128u);
        invalidateDispatch();
        return;
    }
    work.Store3(p.workBias+16u,packedOnly?packed:cooperative);
    taskDispatch.Store3(0u,cooperative);
    taskDispatch.Store3(16u,packed);
}
bool validNode(uint node) {
    if(node==invalid)return true;
    if(node<p.nodeCount)return true;
    reject(2u);
    return false;
}
bool validSource(uint source,uint kind) {
    // Nonresponding edges still carry accurate connectivity but do not
    // address any numerical table. All admitted numerical response
    // tokens must resolve within their typed Dy input table.
    if((kind&noResponse)!=0u)return true;
    const uint limit=(kind&jointEdge)==0u?p.primaryCapacity:
        (kind&deviceJoint)!=0u?p.jointRowCount:
        (p.radixFlags&orderedCandidates)!=0u?0u:p.fullDescriptorCount;
    if(source>=limit || source>=0x40000000u) {
        reject(64u);
        return false;
    }
    return true;
}
bool newContactTouch(uint edge,uint kind) {
    if((kind&(jointEdge|retainedContact))!=0u)return false;
    const uint prior=edgeHistory.Load(p.touchBias+edge*240u+76u);
    return (prior&1u)==0u && ((p.radixFlags&orderedCandidates)==0u ||
        (prior>>1u)==p.responseBiasB);
}
bool kinematicWake(uint item,uint edge,uint kind) {
    if((kind&(kinematicA|kinematicB))==0u)return (kind&kinematicAwake)!=0u;
    // Connectivity has already resolved the stable manager identity.
    uint3 source;
    if((kind&jointEdge)!=0u)source=scEdges.Load3(p.edgeBias+item*16u+4u);
    else source=candidateContactRecord(edge);
    const uint actor=(kind&kinematicA)!=0u?source.x:source.y;
    uint bytes;
    actorWords.GetDimensions(bytes);
    if(bytes<p.fullDescriptorCount || actor>=(bytes-p.fullDescriptorCount)/4u) {
        reject(2u);
        return false;
    }
    const bool awake=(actorWords.Load(p.fullDescriptorCount+actor*4u)&actorKinematicAwake)!=0u;
    if(awake && (kind&jointEdge)==0u &&
       ((kind&retainedContact)!=0u ||
        ((p.radixFlags&orderedCandidates)!=0u &&
         (edgeHistory.Load(p.touchBias+edge*240u+76u)>>1u)!=p.responseBiasB)))
        reject(1u);
    return awake;
}
bool edgeConnected(uint edge,uint kind) {
    if(edge==invalid) {
        reject(1u);
        return false;
    }
    const uint allowed=permittedKinds|((p.radixFlags&orderedCandidates)!=0u
        ?kinematicA|kinematicB:0u);
    if((kind&~allowed)!=0u ||
       ((kind&deviceJoint)!=0u && (kind&jointEdge)==0u) ||
       ((kind&reverseContact)!=0u && (kind&jointEdge)!=0u) ||
       ((kind&retainedContact)!=0u && (kind&(jointEdge|kinematicAwake))!=0u)) {
        reject(1u);
        return false;
    }
    if((kind&jointEdge)!=0u)return true;
    // Both host Gu and device PCM publish physical touch to the same
    // EdgeIndex history before accurate admission. No source flag
    // substitutes for the committed/current resident touch state.
    if(edge>=p.edgeCapacity) {
        reject(1u);
        return false;
    }
    const uint touch=edgeHistory.Load(p.touchBias+edge*240u+72u);
    if((touch&0x80000000u)!=0u) {
        reject(256u);
        return false;
    }
    return (touch&1u)!=0u;
}

// Every successful union links a current root to a strictly smaller
// root. Concurrent unions cannot form cycles. Halving preserves the
// monotone parent invariant while other workgroups attach roots.
uint findRoot(uint node,uint parentBias,uint parentMask) {
    for(uint step=0u;step<p.nodeCount;++step) {
        const uint parent=work.Load(parentBias+node*4u)&parentMask;
        if(parent==node)return node;
        if(parent>=node) {
            reject(4u);
            return invalid;
        }
        const uint grand=work.Load(parentBias+parent*4u)&parentMask;
        if(grand>parent) {
            reject(4u);
            return invalid;
        }
        if(grand!=parent) {
            uint previous;
            work.InterlockedMin(parentBias+node*4u,grand,previous);
        }
        node=grand;
    }
    reject(4u);
    return invalid;
}
bool respondingNode(uint node) {
    if(node>=p.nodeCount)return false;
    if((p.radixFlags&orderedCandidates)!=0u)return true;
    return (nodeFlags.Load(p.nodeBias+node*4u)&nonrespondingNode)==0u;
}
void connectNodes(uint a,uint b,uint parentBias) {
    if(a==b)return;
    for(uint attempt=0u;attempt<p.nodeCount;++attempt) {
        const uint rootA=findRoot(a,parentBias,invalid);
        const uint rootB=findRoot(b,parentBias,invalid);
        if(rootA==invalid || rootB==invalid || rootA==rootB)return;
        const uint high=max(rootA,rootB);
        const uint low=min(rootA,rootB);
        uint prior;
        work.InterlockedCompareExchange(parentBias+high*4u,
                                        high,low,prior);
        if(prior==high)return;
    }
    reject(8u);
}

// Body-remap storage becomes live only after admission. During the
// parallel union it holds temporary parents, separate from canonical roots.
uint contactAdmissionWords() {
    const uint capacity=(p.radixFlags&edgeContactAdmission)!=0u
        ?p.edgeCapacity:p.primaryCapacity;
    return (capacity>>5u)+uint((capacity&31u)!=0u);
}
uint admissionWords() {
    return contactAdmissionWords()+(p.nodeCount>>5u)+uint((p.nodeCount&31u)!=0u)+
        uint(p.primaryCapacity!=0u);
}
uint contactPublicationAddress() {
    return p.contactAdmissionBias+(admissionWords()-1u)*4u;
}
uint unionParentBias() {
    return p.contactAdmissionBias+((admissionWords()*4u+15u)&~15u);
}
bool retainedUnion(uint item) {
    const uint address=p.admissionBias+item*24u;
    const uint2 nodes=work.Load2(address+8u);
    // Distinct nodes share a canonical root only if both previously
    // responded. The admission owner also establishes physical touch.
    return nodes.x<p.nodeCount && nodes.y<p.nodeCount && nodes.x!=nodes.y &&
        work.Load(address+16u)!=invalid &&
        work.Load(p.rootBias+nodes.x*4u)==work.Load(p.rootBias+nodes.y*4u);
}
bool currentUnion(uint4 edge,uint kind) {
    if(edge.y==edge.z || !respondingNode(edge.y) || !respondingNode(edge.z))
        return false;
    if((kind&jointEdge)!=0u)return true;
    if(edge.x>=p.edgeCapacity)return false;
    // Full source and history validation belongs to admission after
    // initialization has finished publishing the current error word.
    return (edgeHistory.Load(p.touchBias+edge.x*240u+72u)&1u)!=0u;
}
bool unionChanged(uint item,uint4 edge,uint kind) {
    const bool connected=currentUnion(edge,kind);
    return connected!=retainedUnion(item) ||
        (connected && any(edge.yz!=work.Load2(p.admissionBias+item*24u+8u)));
}

// The same prefix owns runnable task, response and body ranges.
groupshared uint taskScan[128],responseScan[128],bodyScan[128];
groupshared uint taskCarry,responseCarry,bodyCarry;
groupshared uint radixMasks[1024],radixOffsets[256],radixTotals[256];
groupshared uint3 compactContactScan[256];
groupshared uint3 contactGroupCarry;
groupshared uint compactBodyKeys[256],compactBodyStarts[256];
groupshared uint compactEdgeKeys[256],compactEdgeStarts[256];
groupshared uint compactRetained,compactTopologyChanged,compactOrderingChanged;
groupshared uint compactTaskRangesChanged;
groupshared uint2 compactPreviousCounts;

uint responseRoot(uint edgeIndex) {
    if(work.Load(p.workBias)!=0u)return p.nodeCount;
    const uint address=p.admissionBias+edgeIndex*24u;
    const uint root=work.Load(address+16u);
    if(root==invalid || root>=p.nodeCount ||
       (work.Load(address+20u)&noResponse)!=0u)
        return p.nodeCount;
    return work.Load(p.countBias+root*24u+20u)!=invalid?root:p.nodeCount;
}
uint responseToken(uint edgeIndex) {
    const uint address=p.admissionBias+edgeIndex*24u;
    const uint kind=work.Load(address+20u);
    // Complete Sc graphs name persistent contact managers. Explicit
    // numerical subgraphs retain their own typed source-table indices.
    const uint source=(p.radixFlags&orderedCandidates)!=0u && (kind&jointEdge)==0u
        ?work.Load(address+4u):work.Load(address);
    if(source>=0x40000000u) {
        reject(64u);
        invalidateDispatch();
        return invalid;
    }
    // Dy token kinds: 0=full 1D descriptor, 2=device joint row,
    // 3=contact manager.
    const uint tag=(kind&jointEdge)==0u?0xc0000000u:
        ((kind&deviceJoint)!=0u?0x80000000u:0u);
    return tag|source;
}
// Admitted source responses retain the device-published numerical extent.
uint responseExtent(uint edgeIndex) {
    const uint address=p.admissionBias+edgeIndex*24u;
    const uint kind=work.Load(address+20u);
    if((kind&jointEdge)!=0u)return 0u;
    const uint edge=work.Load(address+4u);
    if(edge>=p.edgeCapacity) {
        reject(1u);
        return 0u;
    }
    const uint touch=edgeHistory.Load(p.touchBias+edge*240u+72u);
    // Both producers publish exact response extents in one EdgeIndex
    // journal; CPU Gu supports the full 255-contact source range.
    const bool pcm=(touch&0x10000u)!=0u;
    const bool gu=(touch&0x20000u)!=0u;
    if((kind&retainedContact)!=0u && !pcm) {
        reject(256u);
        invalidateDispatch();
        return 0u;
    }
    if(!pcm && !gu)return 0u;
    const uint emitted=pcm?(touch>>8u)&7u:(touch>>8u)&255u;
    if((pcm && gu) || (pcm && emitted>4u) ||
       ((touch&1u)!=0u)!=(emitted!=0u)) {
        reject(256u);
        invalidateDispatch();
        return 0u;
    }
    const uint root=work.Load(address+16u);
    const uint2 counts=work.Load2(p.countBias+root*24u);
    const bool local=(emitted==1u || (pcm && emitted>0u && emitted<=4u)) &&
        counts.x>0u && counts.x<=2u && counts.y==1u;
    return numericalExtentValid|emitted|(local?numericalLocalNormal:0u)|
        (pcm?numericalPcm:0u);
}
uint itemRoot(uint item) {
    if(item>=p.nodeCount)return responseRoot(item-p.nodeCount);
    if(!respondingNode(item) || work.Load(p.workBias)!=0u)
        return p.nodeCount;
    const uint root=work.Load(p.rootBias+item*4u);
    if(root>=p.nodeCount)return p.nodeCount;
    return work.Load(p.countBias+root*24u+20u)!=invalid?root:p.nodeCount;
}
uint itemKey(uint item) {
    const uint root=itemRoot(item);
    if(root==p.nodeCount)return invalid;
    if(item<p.nodeCount)return root*3u;
    const uint edge=item-p.nodeCount;
    const uint kind=work.Load(p.admissionBias+edge*24u+20u);
    // setupDescTask admits 1D rows before contact managers. Preserve
    // original source order within each type; Sc supplies joint edges
    // in descending Constraint.index order.
    return root*3u+((kind&jointEdge)!=0u?1u:2u);
}
// Admission bits retain the source identities of runnable responses.
void publishContactSource(uint edge) {
    const uint address=p.admissionBias+edge*24u;
    const uint kind=work.Load(address+20u);
    const uint nodeA=work.Load(address+8u);
    const uint nodeB=work.Load(address+12u);
    // Numerical participation is an endpoint property, not a component property.
    const uint bodyBits=p.contactAdmissionBias+contactAdmissionWords()*4u;
    uint unused;
    if(respondingNode(nodeA))
        work.InterlockedOr(bodyBits+(nodeA>>5u)*4u,1u<<(nodeA&31u),unused);
    if(respondingNode(nodeB))
        work.InterlockedOr(bodyBits+(nodeB>>5u)*4u,1u<<(nodeB&31u),unused);
    if((kind&jointEdge)!=0u)return;
    const bool stable=(p.radixFlags&edgeContactAdmission)!=0u;
    const uint source=work.Load(address+(stable?4u:0u));
    if(source>=(stable?p.edgeCapacity:p.primaryCapacity)) {
        reject(64u);
        return;
    }
    work.InterlockedOr(p.contactAdmissionBias+(source>>5u)*4u,
        1u<<(source&31u),unused);
}
void scatterItem(uint position,uint item) {
    const uint root=itemRoot(item);
    if(root==p.nodeCount)return;
    const uint ordinal=work.Load(p.countBias+root*24u+20u);
    const uint task=p.taskBias+ordinal*36u;
    const uint responseBegin=work.Load(task);
    const uint responseCount=work.Load(task+4u)-responseBegin;
    const uint bodyBegin=work.Load(task+16u);
    const uint bodyCount=work.Load(task+20u)-bodyBegin;
    const uint start=bodyBegin+responseBegin;
    if(position<start) {
        reject(128u);invalidateDispatch();return;
    }
    const uint local=position-start;
    if(item<p.nodeCount) {
        if(local>=bodyCount) {
            reject(128u);invalidateDispatch();return;
        }
        work.Store(p.bodyOrderBias+(bodyBegin+local)*4u,item);
    } else {
        if(local<bodyCount || local-bodyCount>=responseCount) {
            reject(128u);invalidateDispatch();return;
        }
        const uint response=responseBegin+local-bodyCount;
        const uint edge=item-p.nodeCount;
        work.Store(p.responseOrderBias+response*4u,edge);
        work.Store(p.tokenBias+response*4u,responseToken(edge));
        work.Store(p.extentBias+response*4u,responseExtent(edge));
        publishContactSource(edge);
    }
}
bool runnableRoot(uint index) {
    if(index>=p.nodeCount || work.Load(p.workBias)!=0u ||
       work.Load(p.rootBias+index*4u)!=index)return false;
    const uint count=p.countBias+index*24u;
    if(work.Load(count)==0u || work.Load(count+8u)==0u)return false;
    if((p.radixFlags&orderedCandidates)!=0u)return work.Load(count+4u)!=0u;
    return (nodeFlags.Load(p.nodeBias+index*4u)&requireContactTask)==0u ||
        work.Load(count+4u)!=0u;
}
// A strictly ordered stream of current eligible identities is complete
// when its cardinality agrees with the current admission count.
uint orderedKey(uint item,bool response) {
    if(response) {
        if(item>=p.edgeCount)return invalid;
        const uint address=p.admissionBias+item*24u;
        const uint root=work.Load(address+16u);
        const uint kind=work.Load(address+20u);
        if((kind&noResponse)!=0u || !runnableRoot(root))return invalid;
        return root*3u+((kind&jointEdge)!=0u?1u:2u);
    }
    if(!respondingNode(item))return invalid;
    const uint root=work.Load(p.rootBias+item*4u);
    return runnableRoot(root)?root:invalid;
}
bool orderedEntryValid(uint index,uint bias,bool response) {
    const uint item=work.Load(bias+index*4u);
    const uint key=orderedKey(item,response);
    if(key==invalid)return false;
    if(index==0u)return true;
    const uint previous=work.Load(bias+(index-1u)*4u);
    const uint previousKey=orderedKey(previous,response);
    return previousKey<key || (previousKey==key && previous<item);
}
bool retainedOrderValid(uint index,uint2 counts) {
    return (index>=counts.x || orderedEntryValid(index,p.bodyOrderBias,false)) &&
           (index>=counts.y || orderedEntryValid(index,p.responseOrderBias,true));
}
// Root order is canonical. Unchanged runnable roots and per-root
// cardinalities preserve task ordinals and exclusive range prefixes.
bool retainedTaskRangeValid(uint root,bool runnable,uint nodes,uint edges) {
    const uint ordinal=work.Load(p.countBias+root*24u+20u);
    if(!runnable)return ordinal==invalid;
    if(ordinal>=work.Load(p.workBias+4u) || ordinal>=p.nodeCount)return false;
    const uint task=p.taskBias+ordinal*36u;
    const uint2 response=work.Load2(task);
    const uint2 body=work.Load2(task+16u);
    return response.y>=response.x && response.y-response.x==edges &&
           body.y>=body.x && body.y-body.x==nodes;
}
void publishRetainedTaskDispatch() {
    const uint count=work.Load(p.workBias+4u);
    publishDispatch(count,work.Load(p.workBias+32u));
}
void publishResponse(uint position,uint edge) {
    work.Store(p.tokenBias+position*4u,responseToken(edge));
    work.Store(p.extentBias+position*4u,responseExtent(edge));
    publishContactSource(edge);
}
void inclusiveTaskScan(uint lane) {
    [loop]
    for(uint step=1u;step<128u;step<<=1u) {
        const uint previous=lane>=step?taskScan[lane-step]:0u;
        const uint edges=lane>=step?responseScan[lane-step]:0u;
        const uint nodes=lane>=step?bodyScan[lane-step]:0u;
        GroupMemoryBarrierWithGroupSync();
        taskScan[lane]+=previous;
        responseScan[lane]+=edges;
        bodyScan[lane]+=nodes;
        GroupMemoryBarrierWithGroupSync();
    }
}

// The transient speculative union occupies sort scratch before numerical
// ordering. Only roots receive a wake bit after union has completed.
static const uint speculativeRootAuthored=0x80000000u;
static const uint speculativeRootTouch=0x40000000u;
static const uint speculativeRootWake=speculativeRootAuthored|speculativeRootTouch;
static const uint speculativeWakeSleeping=1u<<19u;
void connectSpeculative(uint item,uint2 endpoints) {
    // Retired bridges occupy the tail of the speculative edge stream.
    const bool retired=item>=p.edgeCount;
    if(retired) {
        const uint bridge=item-p.edgeCount;
        if(bridge>=p.blockTilesBias)return;
        endpoints=nodeFlags.Load2(p.nodeBias+(wakeTailBase()+2u*bridge)*4u);
        if((p.radixFlags&stableEndpoints)!=0u)
            endpoints=uint2(actorOrdinal(endpoints.x),actorOrdinal(endpoints.y));
    }else if(!validNode(endpoints.x) || !validNode(endpoints.y))return;
    if(!respondingNode(endpoints.x) || !respondingNode(endpoints.y)) {
        if(retired)reject(16u);
        return;
    }
    connectNodes(endpoints.x,endpoints.y,p.responseBiasA);
}
void seedSpeculativeWake(uint node,uint reason) {
    if(!respondingNode(node))return;
    const uint group=findRoot(node,p.responseBiasA,~speculativeRootWake);
    if(group==invalid)return;
    uint previous;
    work.InterlockedOr(p.responseBiasA+group*4u,reason,previous);
}
// Wake seeds follow the retired bridges. Nonparticipating actor IDs
// have no speculative root and require no numerical work.
void seedAuthoredWake(uint item) {
    uint node=nodeFlags.Load(p.nodeBias+
        (wakeTailBase()+2u*p.blockTilesBias+item)*4u);
    if((p.radixFlags&stableEndpoints)!=0u)node=actorOrdinal(node);
    seedSpeculativeWake(node,speculativeRootAuthored);
}
void propagateSpeculativeWake(uint node) {
    if(!respondingNode(node))return;
    const uint group=findRoot(node,p.responseBiasA,~speculativeRootWake);
    if(group==invalid)return;
    const uint wake=work.Load(p.responseBiasA+group*4u)&speculativeRootWake;
    // An authored/SAP wake reaches sleeping members. A conditional
    // physical touch can also activate ready accurate roots.
    if(wake==0u || ((wake&speculativeRootAuthored)!=0u &&
       (admissionNodeWord(node)&speculativeWakeSleeping)==0u))return;
    const uint root=work.Load(p.rootBias+node*4u);
    if(root>=p.nodeCount){reject(4u);return;}
    uint previous;
    work.InterlockedOr(p.countBias+root*24u+8u,1u,previous);
}

// Small graphs complete accurate admission in one ordered dispatch.
void admitCompact(uint lane,bool speculativeWake) {
    if(lane==0u) {
        compactRetained=0u;
        if(p.first!=0u) {
            const uint2 prior=work.Load2(p.workBias+8u);
            compactRetained=uint(work.Load(p.workBias)==0u &&
                prior.x<=p.nodeCount && prior.y<=p.sortCapacity-p.nodeCount);
        }
        compactTopologyChanged=1u-compactRetained;
        compactOrderingChanged=1u-compactRetained;
        compactTaskRangesChanged=1u-compactRetained;
        compactPreviousCounts=compactRetained!=0u
            ?work.Load2(p.workBias+8u):uint2(invalid,invalid);
    }
    GroupMemoryBarrierWithGroupSync();
    const bool retained=compactRetained!=0u;
    if(lane==0u) {
        work.Store(p.workBias,0u);
        if(!retained) {
            work.Store3(p.workBias+4u,uint3(0u,0u,0u));
            work.Store(p.workBias+32u,0u);
        }
        resetDispatch();
        work.Store3(p.workBias+36u,uint3(0u,0u,0u));
    }
    for(uint word=lane;word<admissionWords();word+=128u)
        work.Store(p.contactAdmissionBias+word*4u,0u);
    const bool project=(p.radixFlags&projectEndpoints)!=0u;
    for(uint node=lane;node<p.nodeCount;node+=128u) {
        if(project)scatterActorOrdinal(node);
        if(!retained)work.Store(p.rootBias+node*4u,node);
        const uint count=p.countBias+node*24u;
        work.Store4(count,uint4(0u,0u,0u,0u));
        work.Store(count+16u,0u);
        if(!retained)work.Store(count+20u,invalid);
        if(speculativeWake)work.Store(p.responseBiasA+node*4u,node);
    }
    AllMemoryBarrierWithGroupSync();

    if(retained || project) {
        // Compare before replacing the committed endpoint projection.
        for(uint item=lane;item<p.edgeCount;item+=128u) {
            uint kind;
            const uint4 edge=projectGraphEdge(item,kind);
            if(retained && unionChanged(item,edge,kind)) {
                uint previous;
                InterlockedOr(compactTopologyChanged,1u,previous);
            }
            if(project)storeGraphEdge(item,edge,kind);
        }
        AllMemoryBarrierWithGroupSync();
        if(retained && compactTopologyChanged!=0u) {
            for(uint node=lane;node<p.nodeCount;node+=128u)
                work.Store(p.rootBias+node*4u,node);
            AllMemoryBarrierWithGroupSync();
        }
    }
    if(compactTopologyChanged!=0u) {
        for(uint item=lane;item<p.edgeCount;item+=128u) {
            uint kind;
            const uint4 edge=graphEdge(item,kind);
            if(validNode(edge.y) && validNode(edge.z) &&
               edgeConnected(edge.x,kind) && validSource(edge.w,kind) &&
               respondingNode(edge.y) && respondingNode(edge.z))
                connectNodes(edge.y,edge.z,p.rootBias);
        }
        AllMemoryBarrierWithGroupSync();
    }
    if(lane==0u)work.Store(p.workBias+36u,uint(compactTopologyChanged==0u));
    if(speculativeWake) {
        for(uint item=lane;item<p.edgeCount+p.blockTilesBias;item+=128u) {
            uint kind;
            uint2 endpoints=uint2(invalid,invalid);
            if(item<p.edgeCount)endpoints=graphEdge(item,kind).yz;
            connectSpeculative(item,endpoints);
        }
        AllMemoryBarrierWithGroupSync();
    }

    if(speculativeWake)
        for(uint item=lane;item<p.blockCount;item+=128u)
            seedAuthoredWake(item);
    for(uint node=lane;node<p.nodeCount;node+=128u) {
        const uint root=compactTopologyChanged!=0u
            ?findRoot(node,p.rootBias,invalid):work.Load(p.rootBias+node*4u);
        if(root<p.nodeCount) {
            if(compactTopologyChanged!=0u)work.Store(p.rootBias+node*4u,root);
            const uint flags=admissionNodeWord(node);
            const uint position=flags&255u;
            const bool responds=(flags&nonrespondingNode)==0u;
            if((flags&0xfff00000u)!=0u ||
               (responds && position==0u))
                reject(16u);
            const uint count=p.countBias+root*24u;
            uint previous;
            if(responds) {
                work.InterlockedAdd(count,1u,previous);
                work.InterlockedMax(count+12u,position,previous);
                work.InterlockedMax(count+16u,(flags>>8u)&255u,previous);
            }
            if((flags&0x10000u)!=0u)
                work.InterlockedAdd(count+8u,1u,previous);
        }
    }
    AllMemoryBarrierWithGroupSync();

    for(uint item=lane;item<p.edgeCount;item+=128u) {
        uint kind;
        const uint4 edge=graphEdge(item,kind);
        uint owner=invalid;
        if(validNode(edge.y) && validNode(edge.z) &&
           edgeConnected(edge.x,kind) && validSource(edge.w,kind)) {
            const uint node=respondingNode(edge.y)?edge.y:
                respondingNode(edge.z)?edge.z:invalid;
            if(node!=invalid) {
                owner=work.Load(p.rootBias+node*4u);
                if(owner<p.nodeCount) {
                    const uint count=p.countBias+owner*24u;
                    uint previous;
                    if((kind&noResponse)==0u)
                        work.InterlockedAdd(count+4u,1u,previous);
                    if(kinematicWake(item,edge.x,kind))
                        work.InterlockedAdd(count+8u,1u,previous);
                    if(newContactTouch(edge.x,kind)) {
                        work.InterlockedAdd(count+8u,1u,previous);
                        if(speculativeWake) {
                            seedSpeculativeWake(edge.y,speculativeRootTouch);
                            seedSpeculativeWake(edge.z,speculativeRootTouch);
                        }
                    }
                }
            }
        }
        const uint address=p.admissionBias+item*24u;
        if((p.radixFlags&stableEndpoints)!=0u)
            work.Store(address+16u,owner);
        else {
            work.Store4(address,uint4(edge.w,edge.x,edge.y,edge.z));
            work.Store2(address+16u,uint2(owner,kind));
        }
    }
    AllMemoryBarrierWithGroupSync();

    if(speculativeWake) {
        for(uint node=lane;node<p.nodeCount;node+=128u)
            propagateSpeculativeWake(node);
        AllMemoryBarrierWithGroupSync();
    }
    if(work.Load(p.workBias)!=0u) {
        if(lane==0u)work.Store3(p.workBias+4u,uint3(0u,0u,0u));
        return;
    }
    if(retained) {
        for(uint root=lane;root<p.nodeCount;root+=128u) {
            const bool runnable=runnableRoot(root);
            const uint2 counts=work.Load2(p.countBias+root*24u);
            if(!retainedTaskRangeValid(root,runnable,counts.x,counts.y)) {
                uint unused;
                InterlockedOr(compactTaskRangesChanged,1u,unused);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    const bool reuseRanges=compactTaskRangesChanged==0u;
    if(reuseRanges) {
        for(uint root=lane;root<p.nodeCount;root+=128u) {
            if(!runnableRoot(root))continue;
            const uint count=p.countBias+root*24u;
            const uint ordinal=work.Load(count+20u);
            const uint task=p.taskBias+ordinal*36u;
            work.Store2(task+8u,work.Load2(task));
            work.Store3(task+24u,uint3(work.Load(count+12u),
                                      work.Load(count+16u),0u));
        }
        if(lane==0u)publishRetainedTaskDispatch();
    }else if(lane==0u) {
        uint taskCount=0u,bodyCount=0u,responseCount=0u;
        uint classes=0u;
        for(uint root=0u;root<p.nodeCount;++root) {
            const uint count=p.countBias+root*24u;
            if(!runnableRoot(root)) {
                work.Store(count+20u,invalid);
                continue;
            }
            const uint bodies=work.Load(count);
            const uint edges=work.Load(count+4u);
            classes|=taskClasses(bodies,edges);
            work.Store(count+20u,taskCount);
            const uint task=p.taskBias+taskCount*36u;
            work.Store4(task,uint4(responseCount,responseCount+edges,
                                    responseCount,responseCount+edges));
            work.Store4(task+16u,uint4(bodyCount,bodyCount+bodies,
                                       work.Load(count+12u),
                                       work.Load(count+16u)));
            work.Store(task+32u,0u);
            bodyCount+=bodies;
            responseCount+=edges;
            ++taskCount;
        }
        work.Store(p.workBias+4u,taskCount);
        work.Store(p.workBias+8u,bodyCount);
        work.Store(p.workBias+12u,responseCount);
        work.Store(p.workBias+32u,classes);
        publishDispatch(taskCount,classes);
    }
    AllMemoryBarrierWithGroupSync();
    if(work.Load(p.workBias)!=0u)return;

    const uint2 currentCounts=work.Load2(p.workBias+8u);
    if(all(currentCounts==compactPreviousCounts) && compactRetained!=0u) {
        for(uint item=lane;item<max(currentCounts.x,currentCounts.y);item+=128u) {
            if(!retainedOrderValid(item,currentCounts)) {
                uint unused;
                InterlockedOr(compactOrderingChanged,1u,unused);
            }
        }
    }else if(lane==0u)compactOrderingChanged=1u;
    GroupMemoryBarrierWithGroupSync();
    const bool reuseOrder=compactOrderingChanged==0u;
    if(lane==0u)work.Store(p.workBias+44u,
        (reuseOrder?reuseOrdering:0u)|(reuseRanges?reuseTaskRanges:0u));
    if(reuseOrder) {
        for(uint item=lane;item<currentCounts.y;item+=128u)
            publishResponse(item,work.Load(p.responseOrderBias+item*4u));
    }else {
    // Two source entries per lane stay in one workgroup and retain
    // the canonical root, kind and source order.
    const uint bodyShift=p.nodeCount<=128u?7u:8u;
    const uint edgeShift=p.edgeCount<=128u?8u:9u;
    const uint contactBit=1u<<(edgeShift-1u);
    for(uint item=lane;item<256u;item+=128u) {
        const uint bodyRoot=item<p.nodeCount && respondingNode(item)
            ?work.Load(p.rootBias+item*4u):invalid;
        compactBodyKeys[item]=bodyRoot<p.nodeCount
            ?(bodyRoot<<bodyShift)|item:invalid;
        const uint edgeRoot=item<p.edgeCount?responseRoot(item):invalid;
        const uint edgeKind=item<p.edgeCount
            ?work.Load(p.admissionBias+item*24u+20u):0u;
        compactEdgeKeys[item]=edgeRoot<p.nodeCount
            ?(edgeRoot<<edgeShift)|
                ((edgeKind&jointEdge)!=0u?0u:contactBit)|item
            :invalid;
        compactBodyStarts[item]=invalid;
        compactEdgeStarts[item]=invalid;
    }
    GroupMemoryBarrierWithGroupSync();

    uint sortWidth=1u;
    while(sortWidth<max(p.nodeCount,p.edgeCount))sortWidth<<=1u;
    [loop]
    for(uint width=2u;width<=sortWidth;width<<=1u) {
        [loop]
        for(uint stride=width>>1u;stride!=0u;stride>>=1u) {
            const uint other=lane+128u;
            const uint body0=compactBodyKeys[lane];
            const uint body1=compactBodyKeys[other];
            const uint edge0=compactEdgeKeys[lane];
            const uint edge1=compactEdgeKeys[other];
            const uint peerBody0=compactBodyKeys[lane^stride];
            const uint peerBody1=compactBodyKeys[other^stride];
            const uint peerEdge0=compactEdgeKeys[lane^stride];
            const uint peerEdge1=compactEdgeKeys[other^stride];
            const bool ascending0=((lane&width)==0u)==
                ((lane&stride)==0u);
            const bool ascending1=((other&width)==0u)==
                ((other&stride)==0u);
            const uint nextBody0=ascending0
                ?min(body0,peerBody0):max(body0,peerBody0);
            const uint nextBody1=ascending1
                ?min(body1,peerBody1):max(body1,peerBody1);
            const uint nextEdge0=ascending0
                ?min(edge0,peerEdge0):max(edge0,peerEdge0);
            const uint nextEdge1=ascending1
                ?min(edge1,peerEdge1):max(edge1,peerEdge1);
            GroupMemoryBarrierWithGroupSync();
            compactBodyKeys[lane]=nextBody0;
            compactBodyKeys[other]=nextBody1;
            compactEdgeKeys[lane]=nextEdge0;
            compactEdgeKeys[other]=nextEdge1;
            GroupMemoryBarrierWithGroupSync();
        }
    }
    for(uint item=lane;item<256u;item+=128u) {
        const uint sortedBody=compactBodyKeys[item];
        const uint sortedEdge=compactEdgeKeys[item];
        const uint bodyRootSorted=sortedBody>>bodyShift;
        const uint edgeRootSorted=sortedEdge>>edgeShift;
        if(bodyRootSorted<p.nodeCount) {
            const uint previous=item==0u
                ?invalid:compactBodyKeys[item-1u];
            if((previous>>bodyShift)!=bodyRootSorted)
                compactBodyStarts[bodyRootSorted]=item;
        }
        if(edgeRootSorted<p.nodeCount) {
            const uint previous=item==0u
                ?invalid:compactEdgeKeys[item-1u];
            if((previous>>edgeShift)!=edgeRootSorted)
                compactEdgeStarts[edgeRootSorted]=item;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    for(uint item=lane;item<256u;item+=128u) {
        const uint sortedBody=compactBodyKeys[item];
        const uint sortedEdge=compactEdgeKeys[item];
        const uint bodyRootSorted=sortedBody>>bodyShift;
        const uint edgeRootSorted=sortedEdge>>edgeShift;
        if(bodyRootSorted<p.nodeCount) {
            const uint ordinal=work.Load(
                p.countBias+bodyRootSorted*24u+20u);
            if(ordinal!=invalid) {
                const uint task=p.taskBias+ordinal*36u;
                const uint begin=work.Load(task+16u);
                const uint end=work.Load(task+20u);
                const uint rank=item-compactBodyStarts[bodyRootSorted];
                if(begin+rank>=end)reject(128u);
                else work.Store(p.bodyOrderBias+(begin+rank)*4u,
                                sortedBody&((1u<<bodyShift)-1u));
            }
        }
        if(edgeRootSorted<p.nodeCount) {
            const uint edge=sortedEdge&((1u<<(edgeShift-1u))-1u);
            const uint ordinal=work.Load(
                p.countBias+edgeRootSorted*24u+20u);
            const uint task=p.taskBias+ordinal*36u;
            const uint begin=work.Load(task);
            const uint end=work.Load(task+4u);
            const uint rank=item-compactEdgeStarts[edgeRootSorted];
            if(begin+rank>=end)reject(128u);
            else {
                const uint position=begin+rank;
                work.Store(p.responseOrderBias+position*4u,edge);
                publishResponse(position,edge);
            }
        }
    }
    }
    // The resident response stream owns exact contact-row offsets.
    // Compact graphs compute their global prefix inside admission.
    AllMemoryBarrierWithGroupSync();
    if(work.Load(p.workBias)!=0u)return;
    const uint responses=work.Load(p.workBias+12u);
    if(responses<=1u) {
        if(lane==0u && responses!=0u) {
            work.Store3(p.contactPrefixBias,uint3(0u,0u,0u));
            if(p.primaryCapacity!=0u)
                work.Store(contactPublicationAddress(),
                           contactRowCounts(work.Load(p.extentBias)).y);
        }
        return;
    }
    for(uint index=lane;index<256u;index+=128u) {
        const uint extent=index<responses
            ?work.Load(p.extentBias+index*4u):0u;
        compactContactScan[index]=contactRowCounts(extent);
    }
    GroupMemoryBarrierWithGroupSync();
    [loop]
    for(uint step=1u;step<responses;step<<=1u) {
        const uint3 a=lane>=step?compactContactScan[lane-step]:uint3(0u,0u,0u);
        const uint other=lane+128u;
        const uint3 b=other>=step?compactContactScan[other-step]:uint3(0u,0u,0u);
        GroupMemoryBarrierWithGroupSync();
        compactContactScan[lane]+=a;
        compactContactScan[other]+=b;
        GroupMemoryBarrierWithGroupSync();
    }
    for(uint index=lane;index<responses;index+=128u) {
        const uint extent=work.Load(p.extentBias+index*4u);
        const uint3 count=contactRowCounts(extent);
        work.Store3(p.contactPrefixBias+index*12u,
                   compactContactScan[index]-count);
        if(p.primaryCapacity!=0u && index+1u==responses)
            work.Store(contactPublicationAddress(),compactContactScan[index].y);
    }
}
// The large-graph scan uses the discarded radix histogram as its
// block/group prefix workspace after response ordering has completed.
void scanContactBlock(uint lane) {
    [loop]
    for(uint step=1u;step<128u;step<<=1u) {
        const uint3 prior=lane>=step?compactContactScan[lane-step]:uint3(0u,0u,0u);
        GroupMemoryBarrierWithGroupSync();
        compactContactScan[lane]+=prior;
        GroupMemoryBarrierWithGroupSync();
    }
}
#ifdef FYZZ_SC_COMPACT_ADMISSION
[numthreads(128,1,1)]
void main(uint3 lane:SV_GroupThreadID) {
    admitCompact(lane.x,p.phase==39u);
}
#else
[numthreads(128,1,1)]
void main(uint3 thread:SV_DispatchThreadID,
          uint3 group:SV_GroupID,uint3 lane:SV_GroupThreadID) {
    const uint index=p.first+thread.x;
#if defined(FYZZ_SC_TOPOLOGY_ADMISSION)
    if(p.phase==41u) {
        if(index<p.nodeCount)propagateSpeculativeWake(index);
        return;
    }
    if(p.phase==0u || p.phase==42u || p.phase==43u || p.phase==44u) {
        const bool retained=p.phase==43u || p.phase==44u;
        if(index==0u) {
            bool previousValid=false;
            if(retained) {
                const uint2 prior=work.Load2(p.workBias+8u);
                previousValid=work.Load(p.workBias)==0u &&
                    prior.x<=p.nodeCount && prior.y<=p.sortCapacity-p.nodeCount;
            }
            work.Store(p.workBias,0u);
            if(!previousValid) {
                work.Store(p.workBias+4u,0u);
                work.Store2(p.workBias+8u,uint2(invalid,invalid));
            }
            resetDispatch();
            work.Store2(p.workBias+32u,uint2(0u,0u));
            work.Store(p.workBias+44u,previousValid
                ?reuseOrdering|reuseTaskRanges:0u);
            // A committed parallel admission leaves the dirty word clear.
            if(!retained)work.Store(p.workBias+40u,1u);
            else if(!previousValid) {
                uint unused;
                work.InterlockedOr(p.workBias+40u,1u,unused);
            }
        }
        if(index<admissionWords())
            work.Store(p.contactAdmissionBias+index*4u,0u);
        const bool project=(p.radixFlags&projectEndpoints)!=0u;
        if(index<p.nodeCount) {
            if(project)scatterActorOrdinal(index);
            work.Store(unionParentBias()+index*4u,index);
            const uint count=p.countBias+index*24u;
            work.Store4(count,uint4(0u,0u,0u,0u));
            work.Store(count+16u,0u);
            if(!retained)work.Store(count+20u,invalid);
            if(p.phase==42u || p.phase==44u)
                work.Store(p.responseBiasA+index*4u,index);
        }
        if(retained && !project && index<p.edgeCount) {
            uint kind;
            const uint4 edge=graphEdge(index,kind);
            if(unionChanged(index,edge,kind)) {
                uint unused;
                work.InterlockedOr(p.workBias+40u,1u,unused);
            }
        }
        return;
    }
    if(p.phase==1u || p.phase==45u) {
        const bool speculativeWake=p.phase==45u;
        const bool project=(p.radixFlags&projectEndpoints)!=0u;
        if(!project && !speculativeWake && work.Load(p.workBias+40u)==0u)return;
        uint kind=0u;
        uint4 edge=uint4(invalid,invalid,invalid,invalid);
        if(index<p.edgeCount) {
            edge=projectGraphEdge(index,kind);
            if(project) {
                // The inverse scatter is complete. Build new parents while
                // comparing with committed admissions; unchanged roots can
                // still retain their ordering and task ranges.
                if((work.Load(p.workBias+44u)&reuseOrdering)!=0u &&
                   unionChanged(index,edge,kind)) {
                    uint unused;
                    work.InterlockedOr(p.workBias+40u,1u,unused);
                }
                storeGraphEdge(index,edge,kind);
            }
        }
        if(speculativeWake)connectSpeculative(index,edge.yz);
        if(index>=p.edgeCount ||
           (!project && work.Load(p.workBias+40u)==0u))return;
        if(!validNode(edge.y) || !validNode(edge.z) ||
           !edgeConnected(edge.x,kind))return;
        if(!validSource(edge.w,kind))return;
        // Static/kinematic endpoints do not connect two dynamic
        // components through a shared nonresponding body.
        if(respondingNode(edge.y) && respondingNode(edge.z))
            connectNodes(edge.y,edge.z,unionParentBias());
        return;
    }
    if(p.phase==2u || p.phase==40u) {
        const bool rebuild=work.Load(p.workBias+40u)!=0u;
        if(p.phase==40u && index<p.blockCount)seedAuthoredWake(index);
        if(index<p.nodeCount) {
            const uint root=rebuild?findRoot(index,unionParentBias(),invalid):
                work.Load(p.rootBias+index*4u);
            if(root<p.nodeCount) {
                if(rebuild)work.Store(p.rootBias+index*4u,root);
                const uint flags=admissionNodeWord(index);
                const uint position=flags&255u;
                const uint velocity=(flags>>8u)&255u;
                const bool responds=(flags&nonrespondingNode)==0u;
                if((flags&0xfff00000u)!=0u ||
                   (responds && !position))reject(16u);
                const uint count=p.countBias+root*24u;
                uint previous;
                if(responds) {
                    work.InterlockedAdd(count,1u,previous);
                    work.InterlockedMax(count+12u,position,previous);
                    work.InterlockedMax(count+16u,velocity,previous);
                }
                if((flags&0x10000u)!=0u)
                    work.InterlockedAdd(count+8u,1u,previous);
            }
        }
        if(index>=p.edgeCount)return;
        uint kind;
        const uint4 edge=graphEdge(index,kind);
        uint owner=invalid;
        if(validNode(edge.y) && validNode(edge.z) &&
           edgeConnected(edge.x,kind) && validSource(edge.w,kind)) {
            const uint node=respondingNode(edge.y)?edge.y:
                respondingNode(edge.z)?edge.z:invalid;
            if(node!=invalid) {
                owner=rebuild?findRoot(node,unionParentBias(),invalid):
                    work.Load(p.rootBias+node*4u);
                if(owner<p.nodeCount) {
                    uint previous;
                    if((kind&noResponse)==0u)
                        work.InterlockedAdd(p.countBias+owner*24u+4u,
                                            1u,previous);
                    if(kinematicWake(index,edge.x,kind))
                        work.InterlockedAdd(p.countBias+owner*24u+8u,
                                            1u,previous);
                    if(newContactTouch(edge.x,kind)) {
                        work.InterlockedAdd(p.countBias+owner*24u+8u,1u,previous);
                        if(p.phase==40u) {
                            seedSpeculativeWake(edge.y,speculativeRootTouch);
                            seedSpeculativeWake(edge.z,speculativeRootTouch);
                        }
                    }
                }
            }
        }
        // Source contact-manager/joint order is unchanged. Invalid
        // owner means no admitted response for this same-frame edge.
        const uint address=p.admissionBias+index*24u;
        if((p.radixFlags&stableEndpoints)!=0u)
            work.Store(address+16u,owner);
        else {
            work.Store4(address,uint4(edge.w,edge.x,edge.y,edge.z));
            work.Store2(address+16u,uint2(owner,kind));
        }
        return;
    }
#elif defined(FYZZ_SC_RADIX_ADMISSION)
    if(p.phase<8u)return;
    const uint pass=(p.phase-8u)/3u;
    const uint operation=(p.phase-8u)%3u;
    const uint2 admitted=work.Load2(p.workBias+8u);
    if(admitted.x>p.nodeCount || admitted.y>p.sortCapacity-p.nodeCount) {
        if(operation==1u && index==0u) {
            reject(32u);
            invalidateDispatch();
        }
        return;
    }
    if((work.Load(p.workBias+44u)&reuseOrdering)!=0u) {
        if(operation==2u && pass+1u==(p.radixFlags&255u) &&
           index<admitted.y && work.Load(p.workBias)==0u)
            publishResponse(index,work.Load(p.responseOrderBias+index*4u));
        return;
    }
    const uint numericalItems=admitted.x+admitted.y;
    const uint items=pass==0u?p.nodeCount+p.edgeCount:numericalItems;
    const uint shift=pass*8u;
    const uint source=(pass&1u)!=0u?p.responseBiasB:p.responseBiasA;
    const uint target=(pass&1u)!=0u?p.responseBiasA:p.responseBiasB;
    const uint blocks=(items+127u)/128u;
    const uint block=index/128u;
    if(operation!=1u && block>=blocks)return;
    if(operation==0u) {
        radixMasks[lane.x]=0u;
        radixMasks[lane.x+128u]=0u;
        GroupMemoryBarrierWithGroupSync();
        if(index<items && work.Load(p.workBias)==0u) {
            const uint item=pass==0u?index:work.Load(source+index*4u);
            const uint key=itemKey(item);
            if(key!=invalid) {
                const uint digit=(key>>shift)&255u;
                uint previous;
                InterlockedAdd(radixMasks[digit],1u,previous);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        const uint base=p.histBias+block*1024u;
        work.Store(base+lane.x*4u,radixMasks[lane.x]);
        work.Store(base+(lane.x+128u)*4u,radixMasks[lane.x+128u]);
        return;
    }
    if(operation==1u) {
        if(group.x!=0u)return;
        const uint bucket0=lane.x,bucket1=lane.x+128u;
        uint total0=0u,total1=0u;
        for(uint b=0u;b<blocks;++b) {
            total0+=work.Load(p.histBias+b*1024u+bucket0*4u);
            total1+=work.Load(p.histBias+b*1024u+bucket1*4u);
        }
        radixTotals[bucket0]=total0;
        radixTotals[bucket1]=total1;
        GroupMemoryBarrierWithGroupSync();
        if(lane.x==0u) {
            uint carry=0u;
            for(uint b=0u;b<256u;++b) {
                radixOffsets[b]=carry;
                carry+=radixTotals[b];
            }
            if(carry!=numericalItems) {
                reject(32u);
                invalidateDispatch();
            }
        }
        GroupMemoryBarrierWithGroupSync();
        uint cursor0=radixOffsets[bucket0];
        uint cursor1=radixOffsets[bucket1];
        for(uint b=0u;b<blocks;++b) {
            const uint a=p.histBias+b*1024u;
            const uint c0=work.Load(a+bucket0*4u);
            const uint c1=work.Load(a+bucket1*4u);
            work.Store(a+bucket0*4u,cursor0);
            work.Store(a+bucket1*4u,cursor1);
            cursor0+=c0;
            cursor1+=c1;
        }
        return;
    }
    if(operation==2u) {
        // Four membership words per digit encode stable source order
        // independently of the hardware's subgroup width.
        [unroll]
        for(uint i=0u;i<8u;++i)radixMasks[i*128u+lane.x]=0u;
        uint item=invalid,digit=0u;
        const uint word=lane.x>>5u;
        const uint bit=1u<<(lane.x&31u);
        GroupMemoryBarrierWithGroupSync();
        if(index<items && work.Load(p.workBias)==0u) {
            item=pass==0u?index:work.Load(source+index*4u);
            const uint key=itemKey(item);
            if(key==invalid)item=invalid;
            else {
                digit=(key>>shift)&255u;
                uint previous;
                InterlockedOr(radixMasks[digit*4u+word],bit,previous);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if(item!=invalid) {
            const uint base=digit*4u;
            uint rank=countbits(radixMasks[base+word]&(bit-1u));
            [unroll]
            for(uint i=0u;i<3u;++i)
                if(i<word)rank+=countbits(radixMasks[base+i]);
            const uint position=work.Load(
                p.histBias+block*1024u+digit*4u)+rank;
            if(pass+1u==(p.radixFlags&255u))scatterItem(position,item);
            else work.Store(target+position*4u,item);
        }
    }
#else
    if(p.phase==33u) {
        // Compact source ordinals map to the final Dy body and joint rows.
        const uint count=work.Load(p.workBias+8u);
        if(index<count) {
            const uint actor=work.Load(p.bodyOrderBias+index*4u);
            const uint row=actor<p.nodeCount
                ?nodeFlags.Load(p.nodeBias+actor*4u):invalid;
            if(row==invalid || row>=p.primaryCapacity) {
                reject(512u);
                invalidateDispatch();
            } else work.Store(p.bodyOrderBias+index*4u,row);
        }
        if(p.fullDescriptorCount==0u)return;
        const uint responses=work.Load(p.workBias+12u);
        if(index<responses) {
            const uint address=p.tokenBias+index*4u;
            const uint token=work.Load(address);
            if((token&0xc0000000u)==0x80000000u) {
                const uint ordinal=token&0x3fffffffu;
                const uint row=ordinal<p.fullDescriptorCount
                    ?nodeFlags.Load(p.nodeBias+
                        (p.nodeCount+ordinal)*4u):invalid;
                if(row==invalid || row>=p.jointRowCount) {
                    reject(512u);
                    invalidateDispatch();
                } else work.Store(address,0x80000000u|row);
            }
        }
        return;
    }
    if(p.phase==38u) {
        // Bounded response streams retain their exact row prefix in
        // one dispatch without intermediate block and group launches.
        if(group.x!=0u)return;
        if(lane.x==0u)contactGroupCarry=uint3(0u,0u,0u);
        GroupMemoryBarrierWithGroupSync();
        const uint responses=work.Load(p.workBias+12u);
        if(responses>p.edgeCount || p.edgeCount>512u) {
            if(lane.x==0u)reject(128u);
            return;
        }
        for(uint start=0u;start<responses;start+=128u) {
            const uint item=start+lane.x;
            const uint extent=item<responses
                ?work.Load(p.extentBias+item*4u):0u;
            const uint3 amount=contactRowCounts(extent);
            compactContactScan[lane.x]=amount;
            GroupMemoryBarrierWithGroupSync();
            scanContactBlock(lane.x);
            if(item<responses) {
                const uint3 inclusive=contactGroupCarry+compactContactScan[lane.x];
                work.Store3(p.contactPrefixBias+item*12u,inclusive-amount);
                if(item+1u==responses)
                    work.Store(contactPublicationAddress(),inclusive.y);
            }
            GroupMemoryBarrierWithGroupSync();
            if(lane.x==0u)
                contactGroupCarry+=compactContactScan[127u];
            GroupMemoryBarrierWithGroupSync();
        }
        return;
    }
    if(p.phase>=34u && p.phase<=37u) {
        const uint responses=work.Load(p.workBias+12u);
        if(responses>p.edgeCount) {
            if(p.phase==34u && index==0u)reject(128u);
            return;
        }
        const uint capacityBlocks=(p.edgeCount+127u)/128u;
        const uint blocks=(responses+127u)/128u;
        const uint groups=(blocks+127u)/128u;
        if(p.phase==34u) {
            if(index/128u>=blocks)return;
            const uint extent=index<responses
                ?work.Load(p.extentBias+index*4u):0u;
            const uint3 amount=contactRowCounts(extent);
            compactContactScan[lane.x]=amount;
            GroupMemoryBarrierWithGroupSync();
            scanContactBlock(lane.x);
            if(index<responses) {
                work.Store3(p.contactPrefixBias+index*12u,
                           compactContactScan[lane.x]-amount);
                if(p.edgeCount<=128u && index+1u==responses)
                    work.Store(contactPublicationAddress(),compactContactScan[lane.x].y);
            }
            if(lane.x==127u)
                work.Store3(p.histBias+
                    ((p.first>>7u)+group.x)*12u,
                    compactContactScan[127u]);
            return;
        }
        if(p.phase==35u) {
            if(index/128u>=groups)return;
            const uint3 amount=index<blocks
                ?work.Load3(p.histBias+index*12u):uint3(0u,0u,0u);
            compactContactScan[lane.x]=amount;
            GroupMemoryBarrierWithGroupSync();
            scanContactBlock(lane.x);
            if(index<blocks)
                work.Store3(p.histBias+index*12u,
                           compactContactScan[lane.x]-amount);
            if(lane.x==127u)
                work.Store3(p.histBias+
                    (capacityBlocks+(p.first>>7u)+group.x)*12u,
                    blocks<=128u?uint3(0u,0u,0u):compactContactScan[127u]);
            return;
        }
        if(p.phase==36u) {
            if(group.x!=0u || blocks<=128u)return;
            if(lane.x==0u)contactGroupCarry=uint3(0u,0u,0u);
            GroupMemoryBarrierWithGroupSync();
            for(uint start=0u;start<groups;start+=128u) {
                const uint i=start+lane.x;
                const uint3 amount=i<groups
                    ?work.Load3(p.histBias+(capacityBlocks+i)*12u):uint3(0u,0u,0u);
                compactContactScan[lane.x]=amount;
                GroupMemoryBarrierWithGroupSync();
                scanContactBlock(lane.x);
                if(i<groups)
                    work.Store3(p.histBias+(capacityBlocks+i)*12u,
                               contactGroupCarry+
                               compactContactScan[lane.x]-amount);
                GroupMemoryBarrierWithGroupSync();
                if(lane.x==0u)
                    contactGroupCarry+=compactContactScan[127u];
                GroupMemoryBarrierWithGroupSync();
            }
            return;
        }
        if(index<responses) {
            const uint block=index>>7u;
            const uint groupIndex=block>>7u;
            const uint3 local=work.Load3(p.contactPrefixBias+index*12u);
            const uint3 blockOffset=work.Load3(p.histBias+block*12u);
            const uint3 groupOffset=work.Load3(
                p.histBias+(capacityBlocks+groupIndex)*12u);
            const uint3 prefix=local+blockOffset+groupOffset;
            work.Store3(p.contactPrefixBias+index*12u,prefix);
            if(index+1u==responses)
                work.Store(contactPublicationAddress(),prefix.y+
                    contactRowCounts(work.Load(p.extentBias+index*4u)).y);
        }
        return;
    }
    if(p.phase==3u) {
        if(index==0u) {
            const uint reused=uint(work.Load(p.workBias+40u)==0u);
            work.Store2(p.workBias+36u,uint2(reused,0u));
        }
        const uint2 priorCounts=work.Load2(p.workBias+8u);
        if(priorCounts.x<=p.nodeCount &&
           priorCounts.y<=p.sortCapacity-p.nodeCount &&
           !retainedOrderValid(index,priorCounts)) {
            uint unused;
            work.InterlockedAnd(p.workBias+44u,~reuseOrdering,unused);
        }
        if(index/128u>=max(p.blockCount,1u))return;
        const uint active=runnableRoot(index)?1u:0u;
        taskScan[lane.x]=active;
        responseScan[lane.x]=active!=0u
            ?work.Load(p.countBias+index*24u+4u):0u;
        bodyScan[lane.x]=active!=0u
            ?work.Load(p.countBias+index*24u):0u;
        if(index<p.nodeCount && priorCounts.x<=p.nodeCount &&
           priorCounts.y<=p.sortCapacity-p.nodeCount &&
           !retainedTaskRangeValid(index,active!=0u,
                                   bodyScan[lane.x],responseScan[lane.x])) {
            uint unused;
            work.InterlockedAnd(p.workBias+44u,~reuseTaskRanges,unused);
        }
        if(active!=0u) {
            uint previous;
            work.InterlockedOr(p.workBias+32u,
                taskClasses(bodyScan[lane.x],responseScan[lane.x]),previous);
        }
        GroupMemoryBarrierWithGroupSync();
        for(uint stride=64u;stride!=0u;stride>>=1u) {
            if(lane.x<stride) {
                taskScan[lane.x]+=taskScan[lane.x+stride];
                responseScan[lane.x]+=responseScan[lane.x+stride];
                bodyScan[lane.x]+=bodyScan[lane.x+stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if(lane.x==0u && p.blockCount!=0u)
            work.Store4(p.blockBias+(index/128u)*16u,
                uint4(taskScan[0],responseScan[0],bodyScan[0],0u));
        return;
    }
    if(p.phase==4u) {
        if((work.Load(p.workBias+44u)&reuseTaskRanges)!=0u) {
            if(p.blockCount<=128u && index==0u)publishRetainedTaskDispatch();
            return;
        }
        const uint block=index;
        const uint4 value=block<p.blockCount
            ?work.Load4(p.blockBias+block*16u):uint4(0u,0u,0u,0u);
        taskScan[lane.x]=value.x;
        responseScan[lane.x]=value.y;
        bodyScan[lane.x]=value.z;
        GroupMemoryBarrierWithGroupSync();
        inclusiveTaskScan(lane.x);
        if(block<p.blockCount)
            work.Store4(p.blockBias+block*16u,uint4(
                taskScan[lane.x]-value.x,
                responseScan[lane.x]-value.y,
                bodyScan[lane.x]-value.z,0u));
        if(lane.x==127u) {
            const uint tasks=taskScan[127u];
            const uint responses=responseScan[127u];
            const uint bodies=bodyScan[127u];
            if(p.blockCount<=128u) {
                if(any(work.Load2(p.workBias+8u)!=uint2(bodies,responses)))
                    work.Store(p.workBias+44u,0u);
                work.Store(p.workBias+4u,tasks);
                work.Store(p.workBias+8u,bodies);
                work.Store(p.workBias+12u,responses);
                publishDispatch(tasks,work.Load(p.workBias+32u));
            }else
                work.Store4(p.blockTilesBias+(block/128u)*16u,
                    uint4(tasks,responses,bodies,0u));
        }
        return;
    }
    if(p.phase==5u) {
        if(group.x!=0u)return;
        if((work.Load(p.workBias+44u)&reuseTaskRanges)!=0u) {
            if(index==0u)publishRetainedTaskDispatch();
            return;
        }
        if(lane.x==0u) {
            taskCarry=0u;responseCarry=0u;bodyCarry=0u;
        }
        GroupMemoryBarrierWithGroupSync();
        const uint tileCount=(p.blockCount+127u)/128u;
        for(uint start=0u;start<tileCount;start+=128u) {
            const uint tile=start+lane.x;
            const uint4 value=tile<tileCount
                ?work.Load4(p.blockTilesBias+tile*16u):
                 uint4(0u,0u,0u,0u);
            taskScan[lane.x]=value.x;
            responseScan[lane.x]=value.y;
            bodyScan[lane.x]=value.z;
            GroupMemoryBarrierWithGroupSync();
            inclusiveTaskScan(lane.x);
            if(tile<tileCount)
                work.Store4(p.blockTilesBias+tile*16u,uint4(
                    taskCarry+taskScan[lane.x]-value.x,
                    responseCarry+responseScan[lane.x]-value.y,
                    bodyCarry+bodyScan[lane.x]-value.z,0u));
            GroupMemoryBarrierWithGroupSync();
            if(lane.x==0u) {
                taskCarry+=taskScan[127u];
                responseCarry+=responseScan[127u];
                bodyCarry+=bodyScan[127u];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if(lane.x==0u) {
            if(any(work.Load2(p.workBias+8u)!=uint2(bodyCarry,responseCarry)))
                work.Store(p.workBias+44u,0u);
            work.Store(p.workBias+4u,taskCarry);
            work.Store(p.workBias+8u,bodyCarry);
            work.Store(p.workBias+12u,responseCarry);
            publishDispatch(taskCarry,work.Load(p.workBias+32u));
        }
        return;
    }
    if(p.phase==6u) {
        const uint active=runnableRoot(index)?1u:0u;
        const uint count=p.countBias+index*24u;
        if((work.Load(p.workBias+44u)&reuseTaskRanges)!=0u) {
            if(active!=0u) {
                const uint ordinal=work.Load(count+20u);
                const uint task=p.taskBias+ordinal*36u;
                // Dy consumes the same descriptor/body ranges, but its
                // partition end and numerical error are epoch-local.
                work.Store2(task+8u,work.Load2(task));
                work.Store3(task+24u,uint3(work.Load(count+12u),
                                          work.Load(count+16u),0u));
            }
            return;
        }
        const uint edges=active!=0u?work.Load(count+4u):0u;
        const uint nodes=active!=0u?work.Load(count):0u;
        taskScan[lane.x]=active;
        responseScan[lane.x]=edges;
        bodyScan[lane.x]=nodes;
        GroupMemoryBarrierWithGroupSync();
        inclusiveTaskScan(lane.x);
        if(active==0u) {
            if(index<p.nodeCount)work.Store(count+20u,invalid);
            return;
        }
        uint3 base=work.Load3(p.blockBias+(index/128u)*16u);
        if(p.blockCount>128u)
            base+=work.Load3(p.blockTilesBias+(index/16384u)*16u);
        const uint task=base.x+taskScan[lane.x]-1u;
        const uint response=base.y+responseScan[lane.x]-edges;
        const uint bodyBegin=base.z+bodyScan[lane.x]-nodes;
        const uint position=work.Load(count+12u);
        const uint velocity=work.Load(count+16u);
        work.Store(count+20u,task);
        const uint dst=p.taskBias+task*36u;
        work.Store4(dst,uint4(response,response+edges,
                              response,response+edges));
        work.Store4(dst+16u,uint4(bodyBegin,bodyBegin+nodes,
                                  position,velocity));
        work.Store(dst+32u,0u);
        return;
    }
#endif
}
#endif
