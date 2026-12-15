// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "geometry/PxGeometry.h"

namespace physx {
class PxPlaneGeometry:public PxGeometry {
public:
    PxPlaneGeometry():PxGeometry(PxGeometryType::ePLANE) {}
    PxPlaneGeometry(const PxPlaneGeometry& other):PxGeometry(other) {}
    void operator=(const PxPlaneGeometry& other) {PxGeometry::operator=(other);}
    bool isValid() const {return getType()==PxGeometryType::ePLANE;}
};
}
