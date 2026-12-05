// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "geometry/PxGeometry.h"
#include "foundation/PxVec3.h"

namespace physx {
class PxBoxGeometry:public PxGeometry {
public:
    PxBoxGeometry(PxReal x=0.f,PxReal y=0.f,PxReal z=0.f)
        :PxGeometry(PxGeometryType::eBOX),halfExtents(x,y,z) {}
    PxBoxGeometry(PxVec3 half):PxGeometry(PxGeometryType::eBOX),halfExtents(half) {}
    PxBoxGeometry(const PxBoxGeometry& other)
        :PxGeometry(other),halfExtents(other.halfExtents) {}
    void operator=(const PxBoxGeometry& other) {
        PxGeometry::operator=(other);
        halfExtents=other.halfExtents;
    }
    bool isValid() const {
        return getType()==PxGeometryType::eBOX && halfExtents.isFinite() &&
            halfExtents.x>0.f && halfExtents.y>0.f && halfExtents.z>0.f;
    }
    PxVec3 halfExtents;
};
}
