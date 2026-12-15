// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include <PxPhysicsAPI.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <utility>

using namespace physx;
namespace {
void require(bool condition,const char* message) {
    if(!condition)throw std::runtime_error(message);
}
void near(float actual,float expected,const char* message) {
    require(std::isfinite(actual) && std::abs(actual-expected)<2.e-5f,message);
}
void near(PxVec3 actual,PxVec3 expected,const char* message) {
    near(actual.x,expected.x,message);
    near(actual.y,expected.y,message);
    near(actual.z,expected.z,message);
}
void check(const PxGeometry& geom,const PxTransform& pose,
           PxVec3 local_point,PxVec3 local_witness,PxVec3 half_bounds,float expected) {
    require(PxGeometryQuery::isValid(geom),"Geometry validity");
    PxVec3 witness(0.f);
    PxU32 index=123u;
    const float squared=PxGeometryQuery::pointDistance(
        pose.transform(local_point),geom,pose,&witness,&index);
    near(squared,expected,"Squared point distance");
    near(witness,pose.transform(local_witness),"Closest surface point");
    near(PxGeometryQuery::pointDistance(pose.p,geom,pose),0.f,"Interior point");
    PxBounds3 bounds;
    require(PxGeometryQuery::computeGeomBounds(bounds,geom,pose),"Bounds query");
    near(bounds.minimum,pose.p-half_bounds,"Bounds minimum");
    near(bounds.maximum,pose.p+half_bounds,"Bounds maximum");
    require(PxGeometryQuery::computeGeomBounds(bounds,geom,pose,0.25f),"Offset bounds");
    near(bounds.minimum,pose.p-half_bounds-PxVec3(0.25f),"Offset minimum");
    near(bounds.maximum,pose.p+half_bounds+PxVec3(0.25f),"Offset maximum");
    require(PxGeometryQuery::computeGeomBounds(bounds,geom,pose,0.f,1.5f),"Inflated bounds");
    near(bounds.minimum,pose.p-half_bounds*1.5f,"Inflated minimum");
    near(bounds.maximum,pose.p+half_bounds*1.5f,"Inflated maximum");
}
}
int main() {
    try {
        static_assert(sizeof(PxVec3)==12 && sizeof(PxQuat)==16 && sizeof(PxTransform)==28);
        static_assert(sizeof(PxGeometry)==8 && sizeof(PxSphereGeometry)==12 &&
                      sizeof(PxCapsuleGeometry)==16 && sizeof(PxBoxGeometry)==20);
        static_assert(sizeof(PxGeometryQueryFlags)==4);
        static_assert(std::is_same_v<decltype(PxGeometryQuery::computeGeomBounds(
            std::declval<PxBounds3&>(),std::declval<const PxGeometry&>(),
            std::declval<const PxTransform&>())),bool>);
        const PxTransform pose(PxVec3(3.f,-2.f,4.f),
            PxQuat(PxPi*0.5f,PxVec3(0.f,0.f,1.f)));
        check(PxSphereGeometry(0.5f),pose,PxVec3(2.f,0.f,0.f),
              PxVec3(0.5f,0.f,0.f),PxVec3(0.5f),2.25f);
        check(PxCapsuleGeometry(0.5f,1.f),pose,PxVec3(0.f,2.f,0.f),
              PxVec3(0.f,0.5f,0.f),PxVec3(0.5f,1.5f,0.5f),2.25f);
        check(PxCapsuleGeometry(0.5f,1.f),pose,PxVec3(3.f,0.f,0.f),
              PxVec3(1.5f,0.f,0.f),PxVec3(0.5f,1.5f,0.5f),2.25f);
        check(PxCapsuleGeometry(0.5f,0.f),pose,PxVec3(2.f,0.f,0.f),
              PxVec3(0.5f,0.f,0.f),PxVec3(0.5f),2.25f);
        check(PxBoxGeometry(1.f,0.5f,0.25f),pose,PxVec3(2.f,1.5f,0.25f),
              PxVec3(1.f,0.5f,0.25f),PxVec3(0.5f,1.f,0.25f),2.f);
        require(!PxGeometryQuery::isValid(PxBoxGeometry(0.f,1.f,1.f)),"Degenerate box admitted");
        require(!PxGeometryQuery::isValid(PxSphereGeometry(-1.f)),"Negative radius admitted");
        require(!PxGeometryQuery::isValid(PxCapsuleGeometry(1.f,-1.f)),"Negative half-height admitted");
        require(PxGeometryQuery::isValid(PxPlaneGeometry()),"Plane descriptor validity");
        std::cout<<"compatible geometry consumer: passed\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"compatible geometry consumer: "<<e.what()<<'\n';
        return 1;
    }
}
