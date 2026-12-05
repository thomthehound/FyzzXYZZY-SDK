<!-- SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FyzzXYZZY

Burping new life into real-time physical simulations.

Independent C++23 physics SDK for CPU, Vulkan and D3D12. The design
targets performance, extensible physical models and qualified numerical
accuracy beyond PhysX, with source and binary compatibility at the public
boundary. Godot is an optional consumer, not a core dependency.

## Current capabilities

| Subsystem | Native CPU | Vulkan / D3D12 |
| --- | --- | --- |
| Rigid geometry | Box, sphere, plane, capsule, cooked convex | Box, sphere, plane, cooked convex |
| Compound bodies | Independent attachments, transforms, materials and mass properties | Shared scene ownership and device pose/bounds publication |
| Collision and dynamics | Persistent SAP, PCM, PGS and contact events | Device SAP/aggregate, PCM, GJK/EPA and PGS with resident numerical admission |
| Hard rigid constraints | Distance, fixed, spherical, revolute, prismatic | Same admitted joint families |
| Scene queries | Raycasts, sphere sweeps, sphere/capsule overlap | Last published poses |
| Application compatibility | Primitive foundation/geometry API | Shared native SDK; binary adapters not yet qualified |

The [roadmap](docs/ROADMAP.md) tracks remaining geometry, rigid controls,
articulations, deformables, particles, coupled physics and compatibility.

## Physical performance

Radeon 8060S, Release, median whole simulation step (ms):

| Independent contacting bodies | Vulkan CPU Dy | Vulkan GPU Dy | D3D12 CPU Dy | D3D12 GPU Dy |
| --- | ---: | ---: | ---: | ---: |
| 1,000 | 0.957 | 0.718 | 0.968 | 0.698 |
| 10,000 | 8.247 | 5.389 | 8.109 | 4.905 |

CPU Dy retains GPU SAP/PCM; GPU Dy uses device admission. These results
qualify the independent-contact workload, not universal solver superiority.
Connected-contact performance and reference CPU comparison are open
qualification targets. See [hardware qualification](docs/HARDWARE_QUALIFICATION.md).

## Native SDK

```cpp
#include <fyzzxyzzy/world.h>

fyzz::World world({.execution=fyzz::ExecutionMode::NativeCpu});
const auto body=world.create_dynamic_body({{0,3,0},{}});
world.attach_box_shape(body,{0.6f,0.2f,0.3f},{{0,-0.4f,0},{}});
world.attach_sphere_shape(body,0.35f,{{0.5f,0.2f,0},{}});
world.update_mass_properties(body,10.0f);
world.step(1.0f/120.0f);
```

Use `create_native_gpu_world` from `fyzzxyzzy/native_gpu_world.h` for
explicit GPU execution. A reference-free build sets
`FYZZXYZZY_ENABLE_PHYSX_SOURCE=OFF`. Unsupported execution requests fail
explicitly.

## Development

- [Build and test](docs/BUILDING.md)
- [Architecture contract](docs/ARCHITECTURE_CONTRACT.md)
- [Capability roadmap](docs/ROADMAP.md)
- [Execution and performance worklist](docs/EXECUTION_WORKLIST.md)
- [Physical qualification](docs/HARDWARE_QUALIFICATION.md)
- [Portable compute backend](docs/COMPUTE.md)

[Apache 2.0 license](LICENSE.md). Source files retain their applicable
license and attribution.
