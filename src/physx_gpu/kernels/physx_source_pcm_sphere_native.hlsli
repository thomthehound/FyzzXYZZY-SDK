// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

// Gu PCM sphere/sphere and sphere/box produce one world-space contact.
// Store its B-local witness in the existing Sc EdgeIndex cache so the
// source GPU contact publisher and Dy consume the same device stream.
bool sourcePcmSpherePair(uint i,uint a,uint b,uint edge,
                         uint limit,uint result,
                         uint ga,uint gb,float3 pa,float3 pb,
                         float4 qa,float4 qb,float contactDistance) {
    const uint kindA=geometry.Load(ga+28u);
    const uint kindB=geometry.Load(gb+28u);
    if(kindA==0u && kindB==0u)return false;

    const uint edgeBase=p.edgeCacheBias+edge*240u;
    uint status=0u;
    bool touching=false;
    float3 normal=float3(0.f,0.f,0.f);
    float3 witness=float3(0.f,0.f,0.f);
    float separation=0.f;
    if(kindA>1u || kindB>1u) {
        status=1u;
    }else if(kindA==1u && kindB==1u) {
        const float radiusA=asfloat(geometry.Load(ga));
        const float radiusB=asfloat(geometry.Load(gb));
        const float3 delta=pa-pb;
        const float squared=dot(delta,delta);
        const float sum=radiusA+radiusB;
        const float inflated=sum+contactDistance;
        if(inflated*inflated>squared) {
            const float length=sqrt(squared);
            normal=length<=0.00001f
                ? float3(1.f,0.f,0.f):delta/length;
            witness=pb+normal*radiusB;
            separation=length-sum;
            touching=true;
        }
    }else {
        const bool firstSphere=kindA==1u;
        const float3 sphere=firstSphere?pa:pb;
        const float radius=asfloat(geometry.Load(firstSphere?ga:gb));
        const float3 box=firstSphere?pb:pa;
        const float4 boxQ=firstSphere?qb:qa;
        const float3 extents=asfloat(geometry.Load3(firstSphere?gb:ga));
        const float3 localCenter=rotateSource(conjugate(boxQ),sphere-box);
        const float3 closest=clamp(localCenter,-extents,extents);
        const float3 gap=localCenter-closest;
        const float squared=dot(gap,gap);
        const float inflated=radius+contactDistance;
        if(inflated*inflated>squared) {
            float3 outward;
            if(all(abs(localCenter)<=extents)) {
                const float3 distances=extents-abs(closest);
                float3 localNormal=float3(0.f,0.f,0.f);
                float depth;
                if(distances.z<=distances.x && distances.z<=distances.y) {
                    localNormal.z=closest.z>=0.f?1.f:-1.f;
                    depth=distances.z;
                }else if(distances.x<=distances.y && distances.x<=distances.z) {
                    localNormal.x=closest.x>=0.f?1.f:-1.f;
                    depth=distances.x;
                }else {
                    localNormal.y=closest.y>=0.f?1.f:-1.f;
                    depth=distances.y;
                }
                outward=rotateSource(boxQ,localNormal);
                witness=sphere+outward*depth;
                separation=-depth-radius;
            }else {
                const float length=sqrt(squared);
                outward=rotateSource(boxQ,gap/length);
                witness=box+rotateSource(boxQ,closest);
                separation=length-radius;
            }
            normal=firstSphere?outward:-outward;
            touching=true;
        }
    }

    if(touching && (!all(isfinite(normal)) ||
                    !all(isfinite(witness)) || !isfinite(separation)))
        status=1u;
    if(touching && limit==0u)status=2u;
    if(status!=0u)touching=false;
    edgeCaches.Store(edgeBase+12u,touching?1u:0u);
    edgeCaches.Store(edgeBase+64u,touching?1u:0u);
    edgeCaches.Store(edgeBase+68u,0u);
    if(touching) {
        const float3 localA=rotateSource(conjugate(qa),witness-pa);
        const float3 localB=rotateSource(conjugate(qb),witness-pb);
        const float3 normalB=rotateSource(conjugate(qb),normal);
        const uint dst=edgeBase+80u;
        edgeCaches.Store3(dst,asuint(localA));
        edgeCaches.Store3(dst+12u,asuint(localB));
        edgeCaches.Store3(dst+24u,asuint(normalB));
        edgeCaches.Store(dst+36u,asuint(separation));
    }
    publishPair(result,touching?1u:0u,touching?1u:0u,status,
                edge,touching?1u:0u,0u,1u);
    publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
                      p.transformBias,p.geometryBias,p.edgeCacheBias,
                      p.shapeCapacity,p.edgeCapacity);
    return true;
}

float3 roundedProject(float3 position,float3 start,float3 axis) {
    const float squared=dot(axis,axis);
    return squared>0.f?start+axis*saturate(dot(position-start,axis)/squared):start;
}
void roundedConsider(float3 a,float3 b,inout float best,
                     inout float3 pa,inout float3 pb) {
    const float squared=dot(a-b,a-b);
    if(squared<best) {
        best=squared;
        pa=a;
        pb=b;
    }
}
void roundedStore(uint cache,uint index,float3 center,float4 relative,
                  float3 pa,float3 pb,float3 n,float ra,float rb,float distance) {
    const uint dst=cache+80u+index*40u;
    const float3 localA=rotateSource(conjugate(relative),pa-center-n*ra);
    edgeCaches.Store3(dst,asuint(localA));
    edgeCaches.Store3(dst+12u,asuint(pb+n*rb));
    edgeCaches.Store3(dst+24u,asuint(n));
    edgeCaches.Store(dst+36u,asuint(distance-ra-rb));
}

// Rounded cores are points or segments in B's local frame. Their nearest
// features admit surface witnesses without a degenerate EPA simplex.
void sourcePcmRoundedPair(uint i,uint a,uint b,uint edge,uint limit,uint result,
                          float3 paWorld,float3 pbWorld,float4 qa,float4 qb,
                          float ra,float rb,float ha,float hb,float contactDistance) {
    const uint cache=p.edgeCacheBias+edge*240u;
    uint count=0u,status=0u;
    const float3 center=rotateSource(conjugate(qb),paWorld-pbWorld);
    const float4 relative=quatProduct(conjugate(qb),qa);
    if(!(ra>0.f) || !(rb>0.f) || ha<0.f || hb<0.f ||
       !isfinite(ra) || !isfinite(rb) || !isfinite(ha) || !isfinite(hb) ||
       !all(isfinite(center)) || !all(isfinite(relative)) ||
       !(contactDistance>=0.f) || !isfinite(contactDistance)) {
        status=1u;
    }else {
        const float3 axisB=float3(1.f,0.f,0.f);
        const float3 axisA=ha>0.f?rotateSource(relative,axisB):axisB;
        const float3 a0=center-axisA*ha,a1=center+axisA*ha;
        const float3 u=a1-a0;
        float3 pa,pb;
        float best;
        if(ha==0.f) {
            pa=center;
            pb=float3(clamp(center.x,-hb,hb),0.f,0.f);
            best=dot(pa-pb,pa-pb);
        }else if(hb==0.f) {
            pb=float3(0.f,0.f,0.f);
            pa=roundedProject(pb,a0,u);
            best=dot(pa-pb,pa-pb);
        }else {
            const float3 b0=-axisB*hb,b1=axisB*hb;
            const float3 v=b1-b0,w=a0-b0;
            pa=a0;
            pb=float3(clamp(a0.x,-hb,hb),0.f,0.f);
            best=dot(pa-pb,pa-pb);
            roundedConsider(a1,float3(clamp(a1.x,-hb,hb),0.f,0.f),best,pa,pb);
            roundedConsider(roundedProject(b0,a0,u),b0,best,pa,pb);
            roundedConsider(roundedProject(b1,a0,u),b1,best,pa,pb);
            const float3 perpendicular=cross(u,v);
            const float determinant=dot(perpendicular,perpendicular);
            if(determinant>0.f) {
                const float s=dot(cross(v,w),perpendicular)/determinant;
                const float t=dot(cross(u,w),perpendicular)/determinant;
                if(s>=0.f && s<=1.f && t>=0.f && t<=1.f)
                    roundedConsider(a0+u*s,b0+v*t,best,pa,pb);
            }
        }
        const float distance=sqrt(best);
        if(!isfinite(distance))status=1u;
        else if(distance<ra+rb+contactDistance) {
            float3 normal;
            if(distance>0.f)normal=(pa-pb)/distance;
            else {
                normal=cross(axisA,axisB);
                if(ha==0.f || hb==0.f || dot(normal,normal)<=1.1920928955078125e-7f) {
                    const float3 axis=ha>0.f?axisA:axisB;
                    normal=cross(axis,abs(axis.y)<0.5f?
                        float3(0.f,1.f,0.f):float3(0.f,0.f,1.f));
                }
                normal=normalize(normal);
            }
            if(!all(isfinite(normal)))status=1u;
            else {
                const float extent=abs(axisA.x)*ha;
                const float lo=max(center.x-extent,-hb);
                const float hi=min(center.x+extent,hb);
                bool two=ha>0.f && hb>0.f &&
                    dot(axisA.yz,axisA.yz)<=1.e-10f && abs(normal.x)<=1.e-5f &&
                    hi-lo>1.e-5f*min(ra,rb);
                if(two) {
                    const float3 loA=center+axisA*((lo-center.x)/axisA.x);
                    const float3 hiA=center+axisA*((hi-center.x)/axisA.x);
                    const float3 loB=float3(lo,0.f,0.f),hiB=float3(hi,0.f,0.f);
                    const float3 loGap=loA-loB,hiGap=hiA-hiB;
                    const float dl=length(loGap),dh=length(hiGap);
                    two=dl<=ra+rb+contactDistance && dh<=ra+rb+contactDistance;
                    if(two && limit>=2u) {
                        roundedStore(cache,0u,center,relative,loA,loB,
                            dl>0.f?loGap/dl:normal,ra,rb,dl);
                        roundedStore(cache,1u,center,relative,hiA,hiB,
                            dh>0.f?hiGap/dh:normal,ra,rb,dh);
                    }
                }
                count=two?2u:1u;
                if(count>limit)status=2u;
                else if(!two)roundedStore(cache,0u,center,relative,
                    pa,pb,normal,ra,rb,distance);
            }
        }
    }
    if(status!=0u)count=0u;
    edgeCaches.Store(cache+12u,count);
    edgeCaches.Store(cache+64u,count!=0u?1u:0u);
    edgeCaches.Store(cache+68u,0u);
    publishPair(result,count,count!=0u?1u:0u,status,edge,
                count,count==2u?0x100u:0u,1u);
    publishScContacts(i,a,b,edge,result,p.outputBias,p.headerBias,
        p.transformBias,p.geometryBias,p.edgeCacheBias,p.shapeCapacity,p.edgeCapacity);
}
