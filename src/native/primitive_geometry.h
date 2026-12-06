// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "fyzzxyzzy/world.h"
#include <cmath>

namespace fyzz::native {
// The caller supplies the existing unit-quaternion rotation operation.
template<class Rotate>
Vec3 box_half_bounds(Vec3 h,Quat q,Rotate rotate) noexcept {
    if(q.x==0.f && q.y==0.f && q.z==0.f && q.w==1.f)return h;
    const Vec3 x=rotate(q,{1.f,0.f,0.f});
    const Vec3 y=rotate(q,{0.f,1.f,0.f});
    const Vec3 z=rotate(q,{0.f,0.f,1.f});
    return {std::abs(x.x)*h.x+std::abs(y.x)*h.y+std::abs(z.x)*h.z,
            std::abs(x.y)*h.x+std::abs(y.y)*h.y+std::abs(z.y)*h.z,
            std::abs(x.z)*h.x+std::abs(y.z)*h.y+std::abs(z.z)*h.z};
}
template<class Rotate>
Vec3 capsule_half_bounds(float radius,float half_height,Quat q,Rotate rotate) noexcept {
    const Vec3 axis=rotate(q,{half_height,0.f,0.f});
    return {std::abs(axis.x)+radius,std::abs(axis.y)+radius,std::abs(axis.z)+radius};
}

// A zero distance denotes an interior or boundary point; the witness
// is only meaningful for a strictly positive distance.
struct PrimitivePointDistance {
    double squared;
    Vec3 closest;
};
PrimitivePointDistance point_distance_box(Vec3 point,Transform pose,Vec3 half) noexcept;
PrimitivePointDistance point_distance_rounded(
    Vec3 point,Transform pose,float radius,float half_height) noexcept;
}
