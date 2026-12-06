// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "geometry/PxGeometry.h"
#include "foundation/PxMath.h"

namespace physx {
class PxSphereGeometry:public PxGeometry {
public:
    PxSphereGeometry(PxReal r=0.f):PxGeometry(PxGeometryType::eSPHERE),radius(r) {}
    PxSphereGeometry(const PxSphereGeometry& other):PxGeometry(other),radius(other.radius) {}
    void operator=(const PxSphereGeometry& other) {
        PxGeometry::operator=(other);
        radius=other.radius;
    }
    bool isValid() const {
        return getType()==PxGeometryType::eSPHERE && PxIsFinite(radius) && radius>0.f;
    }
    PxReal radius;
};
}
