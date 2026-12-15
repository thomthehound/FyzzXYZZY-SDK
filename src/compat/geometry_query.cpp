// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "geometry/PxGeometryQuery.h"
#include "geometry/PxSphereGeometry.h"
#include "geometry/PxCapsuleGeometry.h"
#include "geometry/PxBoxGeometry.h"
#include "geometry/PxPlaneGeometry.h"
#include "foundation/PxBounds3.h"
#include "native/primitive_geometry.h"
#include <cmath>
#include <limits>

namespace {
fyzz::Vec3 native_vec(const physx::PxVec3& v) {return {v.x,v.y,v.z};}
fyzz::Transform native_pose(const physx::PxTransform& p) {
    return {native_vec(p.p),{p.q.x,p.q.y,p.q.z,p.q.w}};
}
physx::PxVec3 public_vec(fyzz::Vec3 v) {return {v.x,v.y,v.z};}
fyzz::Vec3 rotate(fyzz::Quat q,fyzz::Vec3 v) {
    return native_vec(physx::PxQuat(q.x,q.y,q.z,q.w).rotate(public_vec(v)));
}
}

namespace physx {
bool PxGeometryQuery::isValid(const PxGeometry& geom) {
    switch(geom.getType()) {
    case PxGeometryType::eSPHERE:return static_cast<const PxSphereGeometry&>(geom).isValid();
    case PxGeometryType::eCAPSULE:return static_cast<const PxCapsuleGeometry&>(geom).isValid();
    case PxGeometryType::eBOX:return static_cast<const PxBoxGeometry&>(geom).isValid();
    case PxGeometryType::ePLANE:return static_cast<const PxPlaneGeometry&>(geom).isValid();
    default:return false;
    }
}
PxReal PxGeometryQuery::pointDistance(const PxVec3& point,const PxGeometry& geom,
    const PxTransform& pose,PxVec3* closestPoint,PxU32*,PxGeometryQueryFlags) {
    if(!pose.isValid() || !point.isFinite() || !isValid(geom))return -1.f;
    fyzz::native::PrimitivePointDistance result{};
    const auto p=native_vec(point);
    const auto t=native_pose(pose);
    switch(geom.getType()) {
    case PxGeometryType::eSPHERE:
        result=fyzz::native::point_distance_rounded(
            p,t,static_cast<const PxSphereGeometry&>(geom).radius,0.f);
        break;
    case PxGeometryType::eCAPSULE: {
        const auto& capsule=static_cast<const PxCapsuleGeometry&>(geom);
        result=fyzz::native::point_distance_rounded(p,t,capsule.radius,capsule.halfHeight);
        break;
    }
    case PxGeometryType::eBOX:
        result=fyzz::native::point_distance_box(
            p,t,native_vec(static_cast<const PxBoxGeometry&>(geom).halfExtents));
        break;
    default:return -1.f;
    }
    if(!std::isfinite(result.squared) || result.squared>std::numeric_limits<PxReal>::max())
        return -1.f;
    if(result.squared>0.0 && closestPoint) {
        const auto witness=public_vec(result.closest);
        if(!witness.isFinite())return -1.f;
        *closestPoint=witness;
    }
    return static_cast<PxReal>(result.squared);
}
bool PxGeometryQuery::computeGeomBounds(PxBounds3& bounds,const PxGeometry& geom,
    const PxTransform& pose,float offset,float inflation,PxGeometryQueryFlags) {
    if(!pose.isValid() || !isValid(geom) || !std::isfinite(offset) ||
       !std::isfinite(inflation) || offset<0.f || inflation<0.f)return false;
    const auto t=native_pose(pose);
    fyzz::Vec3 extent{};
    switch(geom.getType()) {
    case PxGeometryType::eSPHERE: {
        const auto r=static_cast<const PxSphereGeometry&>(geom).radius;
        extent={r,r,r};
        break;
    }
    case PxGeometryType::eCAPSULE: {
        const auto& capsule=static_cast<const PxCapsuleGeometry&>(geom);
        extent=fyzz::native::capsule_half_bounds(capsule.radius,capsule.halfHeight,t.orientation,rotate);
        break;
    }
    case PxGeometryType::eBOX:
        extent=fyzz::native::box_half_bounds(
            native_vec(static_cast<const PxBoxGeometry&>(geom).halfExtents),t.orientation,rotate);
        break;
    default:return false;
    }
    const PxVec3 h=public_vec(extent)*inflation+PxVec3(offset);
    const PxBounds3 result(pose.p-h,pose.p+h);
    if(!result.isValid())return false;
    bounds=result;
    return true;
}
}
