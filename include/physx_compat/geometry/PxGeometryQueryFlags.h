// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "foundation/PxFlags.h"

namespace physx {
struct PxGeometryQueryFlag {
    enum Enum {eSIMD_GUARD=1u<<0,eDEFAULT=eSIMD_GUARD};
};
PX_FLAGS_TYPEDEF(PxGeometryQueryFlag,PxU32)
}
