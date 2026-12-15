// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "foundation/PxSimpleTypes.h"

namespace physx {
struct PxGeometryType {
    enum Enum {
        eSPHERE=0, ePLANE, eCAPSULE, eBOX, eCONVEXCORE, eCONVEXMESH,
        ePARTICLESYSTEM, eTETRAHEDRONMESH, eTRIANGLEMESH, eHEIGHTFIELD,
        eCUSTOM, eGEOMETRY_COUNT, eINVALID=-1
    };
};

class PxGeometry {
public:
    PxGeometryType::Enum getType() const {return mType;}
    void operator=(const PxGeometry& other) {mType=other.mType;}
protected:
    explicit PxGeometry(PxGeometryType::Enum type):mType(type) {}
    PxGeometry(const PxGeometry& other):mType(other.mType) {}
    PxGeometryType::Enum mType;
public:
    float mTypePadding;
};
}
