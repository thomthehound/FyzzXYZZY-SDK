// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "geometry/PxGeometry.h"
#include "foundation/PxMath.h"

namespace physx {
class PxCapsuleGeometry:public PxGeometry {
public:
    PxCapsuleGeometry(PxReal r=0.f,PxReal h=0.f)
        :PxGeometry(PxGeometryType::eCAPSULE),radius(r),halfHeight(h) {}
    PxCapsuleGeometry(const PxCapsuleGeometry& other)
        :PxGeometry(other),radius(other.radius),halfHeight(other.halfHeight) {}
    void operator=(const PxCapsuleGeometry& other) {
        PxGeometry::operator=(other);
        radius=other.radius;
        halfHeight=other.halfHeight;
    }
    bool isValid() const {
        return getType()==PxGeometryType::eCAPSULE &&
            PxIsFinite(radius) && radius>0.f &&
            PxIsFinite(halfHeight) && halfHeight>=0.f;
    }
    PxReal radius,halfHeight;
};
}
