// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "foundation/PxTransform.h"
#include "geometry/PxGeometryQueryFlags.h"

namespace physx {
class PxGeometry;
class PxBounds3;

class PxGeometryQuery {
public:
    static bool isValid(const PxGeometry& geom);
    static PxReal pointDistance(const PxVec3& point,const PxGeometry& geom,
        const PxTransform& pose,PxVec3* closestPoint=nullptr,
        PxU32* closestIndex=nullptr,
        PxGeometryQueryFlags queryFlags=PxGeometryQueryFlag::eDEFAULT);
    static bool computeGeomBounds(PxBounds3& bounds,const PxGeometry& geom,
        const PxTransform& pose,float offset=0.f,float inflation=1.f,
        PxGeometryQueryFlags queryFlags=PxGeometryQueryFlag::eDEFAULT);
};
}
