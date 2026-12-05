<!-- SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FyzzXYZZY implementation program

This is the active capability inventory, dependency order and acceptance
contract. The target is a complete, independent CPU/Vulkan/D3D12 physics
SDK targeting superiority in capability, numerical quality and performance,
with source compatibility, qualified binary replacement and additional
coupled physics. The rigid execution foundation has
a [physical baseline](HARDWARE_QUALIFICATION.md#initial-physical-baseline).
Full capability coverage and workload-specific performance acceptance
remain open.

## Scope and completion

The source baseline includes the public simulation, geometry, cooking,
query, immediate-mode, extension and diagnostic facilities, not only rigid
GPU kernels. Reference updates require an explicit inventory and conformance
review. Record the resolved reference version and build configuration with
comparison results; a moving reference branch is not a reproducible oracle.
Consumers do not need a reference runtime or a particular host engine.

Native CPU, Vulkan and D3D12 are execution choices within one engine. CPU
coverage follows the source's CPU capabilities; GPU-only features need GPU
source comparisons and independent numerical checks. A CPU fallback cannot
claim to implement an absent deformable or particle solver. Each capability
records its actual execution stages and supported combinations.

Completion has five independent conditions: a public SDK operation works;
its source semantics are established; lifecycle and failure behavior hold;
representative workloads meet numerical quality requirements; and physical
hardware meets an explicit performance budget. A passing helper, translated
kernel, copied header, populated enum or PR review form satisfies none of
these conditions by itself.

## Public compatibility and extension

PhysX 5.11 is the current numerical comparison baseline. Application
compatibility targets the current SDK and the final Win32 SDK, without
limiting native capability. Deliver compatible public types, signatures, defaults, object
identity, ownership, callbacks and observable simulation/query semantics
alongside each subsystem. Native extensions expose additional capabilities
without changing the meaning of existing compatible operations.

| Surface | Current coverage | Required delivery |
| --- | --- | --- |
| Foundation and geometry | Compatible primitive descriptors and foundation math; standalone primitive point distance, bounds and validity queries | Complete geometry/query surface, cooked resources and ABI qualification |
| Object lifecycle | World-scoped actor, shape and constraint handles | Physics/scene factories, object identity, attachment ownership, reference counts and release semantics |
| Simulation and queries | Native synchronous step, published state, contact events and primitive queries | Simulate/fetch contract, scene configuration, callbacks, filters, query flags and result buffers |
| Constraints and extensions | Native hard rigid joints and explicit mass updates | Compatible joint and extension entry points with their full parameter and lifetime contracts |
| Application distribution | Native static core, explicit backend factories and a reference-free compatible geometry target | Complete compatible SDK distribution, application lifecycle tests and binary substitution |

Source compatibility requires compiling and running representative applications
without changes to their physics API calls or a reference runtime. Test supported
operations, failure behavior and lifecycle on native CPU, Vulkan and D3D12.
An unsupported operation must not silently invoke another engine or report
success. Complete the compatible surface incrementally with each capability.

Binary replacement is a delivery target for Windows x64 and legacy Win32.
Inventory the exact releases and build configurations before implementing
their ABI adapters. Qualify DLL names, exports, data layout, virtual dispatch,
allocation, callbacks and completion semantics using unchanged dynamically
linked binaries. Keep version-specific ABI and cross-bitness transport at
the public boundary. The native x64 scene and Vulkan/D3D12 execution remain
independent of these contracts. Source compatibility alone does not establish
binary compatibility.

## Audited starting point

This table describes native production coverage. Reference-backend
features do not count as native coverage. The compound rigid scene now supports independent box/sphere attachments,
shape-keyed contacts, mass-frame dynamics and compound GPU broadphase/Dy.
GPU sphere/box/plane contacts, cooked convex geometry, basic hard joint
families and native geometry queries are implemented. General shape
authoring and workload-specific performance acceptance remain open.

| Capability | Native behavior and evidence | Remaining coverage |
| --- | --- | --- |
| Public construction | Explicit NativeCpu and shader-bundle GPU factories; `src/world.cpp`, `native_gpu_world.h`, `native_boundary_smoke.cpp` | Ordinary World defaults to reference CPU; direct NativePortableGpu construction rejects; full scene configuration/API absent |
| Actors, shapes, mass | Independent box/sphere/convex attachments and CPU capsule attachments with local poses and explicit compound mass-center/principal-inertia recomputation | GPU capsule geometry, shared/exclusive shape resources and full shape flags |
| Broadphase/aggregates | Persistent CPU SAP and Vulkan/D3D12 AABB/SAP/aggregate reports with separate shape elements and actor-owned filtering identity | Other source broadphase modes, general shape/node categories and full public controls |
| Contacts | CPU/GPU box, sphere and plane contacts, finite convex GJK/EPA, CPU capsule PCM and shape-keyed contact histories connected to Sc | GPU capsule contacts, broader capsule conformance, mesh midphase, general dispatch and full contact/material forms |
| PGS/dynamics | CPU and explicit GPU contact/distance prep, friction, solve, integration, body controls and sleep for admitted rigid scenes | Full source solver forms, batching, mixed nodes and scalable GPU execution |
| GPU frame | Shared source heap/stream, independent witness and numerical publication, resident Sc task admission and reused actor/joint/contact data | Reduce remaining host observation, topology preparation and result-publication costs |
| Events/filtering | Bounded touch, threshold, material, simulation-flag and island lifecycle coverage | Shape-level callbacks, triggers, general filtering, reporting and scene publication API |
| General rigid physics | Hard distance, fixed, spherical, revolute and prismatic constraints; discrete collision | Limits, drives, general joint families, TGS, CCD, contact modification and remaining rigid controls |
| Queries/cooking | Cooked convex hulls, native closest raycasts, sphere sweeps and sphere/capsule overlaps across attached box/sphere/plane/convex and CPU capsule geometry | General overlap and sweep queries, scene spatial indexing, mesh cooking and remaining geometry |
| Articulations | Island node categories reserved | No integrated articulation topology, dynamics, drives, tendons or inverse dynamics |
| FEM surfaces/volumes | Island node categories reserved | No integrated deformable solver, material, attachment, self-contact or coupling |
| Particles/fluids | Island node category reserved | No integrated PBD system, buffers, phases, neighborhood/collision or fluid behavior |
| Extensions/tools | Independent builds, source foundation/heap, narrow Godot consumer | Controllers, vehicles, serialization, immediate mode, direct GPU access and general diagnostics |

`tests/headless_smoke.cpp` contains independent PhysX CPU comparisons.
`tests/physx_gpu_source_sc_pcm_scene_native.cpp` principally compares native
CPU and native GPU scenes. That is valuable lowering coverage, but a defect
shared by both implementations can pass it. Source-enabled comparisons and
independent physical checks remain necessary.

### Architectural qualification still open

| Evidence in current code | Required resolution | Delivery |
| --- | --- | --- |
| Compound shape-element and body identities now separate collision history from rigid Dy response | Shared geometry ownership, per-shape filters/triggers and complete public scene semantics | Scene and geometry |
| Native CPU/GPU rigid rows use source PxReal; compiled SPIR-V/DXIL checks reject FP64 requirements | Extend error/conditioning and cost validation with each subsystem; numerical representation follows the supported physical domain | Every capability |
| Packed independent, compact and wide Dy paths pass the scaled physical suite | Improve high-degree fused tasks, connected-island scaling and executor crossover | Execution optimization |
| Scene uses explicit numerical submission and result joins; eligible resident admission precedes witness publication | Reduce remaining Sc preparation and host observation using measured consumer costs | Execution optimization |
| Direct buffer views/32-bit offsets cover the current bounded stage set | Qualify local offsets plus cross-allocation references before pointer-rich solver/nonrigid intake | Device foundation |
| Existing memory timing harness compares two offset-loading forms of one SAP operation | Add actual nested/multi-allocation source accesses; current results cannot select a general ABI | Device foundation |
| Software GPU CI and full scaled physical Release/instrumented baseline exist | Extend physical frame/quality/scaling measurements and establish workload-specific budgets | Every capability |

These are remaining engineering and qualification tasks. Fix each at its existing owner; do not introduce a
second scene, solver state store or per-stage scheduler.

## Numerical quality and implementation freedom

Define fidelity through model validity, contact and constraint error,
conservation where applicable, conditioning, stability, convergence and
runtime cost. Source arithmetic provides the initial conformance baseline.
Use consumer GPU FP32 as the default; improve scaling, local coordinate
representations, formulations and accumulation before requiring wider
arithmetic. Select higher precision per operation where necessary and
supported, including explicit CPU execution for workloads requiring it.
No blanket FP64 requirement or claim of universal research-grade accuracy.

Expose meaningful choices of physical model, timestep/substeps, integration,
solver tolerances and precision as capabilities mature. Validate the
supported numerical domain and compare performance at equivalent physical
quality. Real-time and scientific workloads share the same authoritative
state and execution architecture.

## Architecture decisions

| Concern | Required design |
| --- | --- |
| Ownership | One scene owns topology and publication. Each rigid body, articulation, FEM body and particle system owns its actual state and solver data; typed interactions connect these owners. |
| Identity | Distinguish actor, body/link, shape attachment, collision element, contact manager and constraint identities. Recycling follows outstanding GPU work, caches and observable reports. Geometry and source nonexclusive shapes may be shared; each attachment has its own collision element and derived world transform. Shared shape edits reach every attachment. |
| Frames | Separate actor, body center-of-mass/principal-inertia, shape-local and world frames. Convert contact lever arms and attachments at the owning boundary; compound geometry cannot assume actor origin equals mass center. |
| Geometry | Geometry is independent of motion. Shape dispatch and cooked resources serve collision, queries and CPU/GPU execution; extend pair dispatch rather than actor-kind switches. |
| Solver composition | Preserve supported public behavior and numerical state contracts. PGS, TGS, alternative rigid solvers, reduced-coordinate articulation, FEM and PBD follow workload quality and performance requirements. Typed coupling returns reaction to every dynamic endpoint; no generic rigid-row surrogate for a deformable body. |
| Time and visibility | One scene clock and dependency graph; subsystem substeps and coupling iterations have explicit joins. API fetch/callback visibility does not force every internal stage onto the host. |
| Storage | Source-owned persistent pools, local 32-bit offsets for hot known-arena accesses, 64-bit segmented logical references for cross-allocation traversal. Physical lowering may differ by backend. Resolve stable references outside iterative solve loops. |
| Execution | CPU and GPU placement follows measured end-to-end latency and throughput. Keep sparse structural work on the CPU when cheaper, while device numerical streams remain resident across dependent stages. CPU/compute backends do not own a second scene. Vulkan BDA and D3D12 descriptor views may specialize the same logical operation. |
| Extension | New materials, fields, contacts and solvers attach to existing topology/time/lifetime contracts. Add concrete state when a working capability needs it; avoid a speculative universal framework. |
| Fidelity | PhysX establishes initial algorithms and observable behavior. Preserve required numerical/dependency contracts; source class names, CUDA launch geometry and physical ABI are not permanent architectural constraints. Prove equivalent lowerings and measure improvements. |

## Delivery order and exit workloads

Scene and device foundations are the immediate critical path. Complete
admitted rigid geometry and its public contracts while qualifying dense
connected-scene throughput against the [execution worklist](EXECUTION_WORKLIST.md).
Geometry, rigid completion, articulations, FEM and particles advance against
these shared contracts. SDK operations and coupling ship with their owning
capabilities. A broader capability inventory does not substitute for
performance and numerical qualification of existing workloads.

### Scene foundation — finish actual compound simulation

Replace actor-keyed collision state throughout World, Sc, SAP, Gu and reports
with shape attachment/element identities. Retain actor/body-keyed velocity,
island response and Dy integration. Include shape create/attach/detach,
local pose, geometry/material/filter edits and safe retirement. Preserve
shared/exclusive shape semantics and simulation/query/trigger flags;
unimplemented operations still reject explicitly. Geometry resources and
shared shape authoring state have explicit owners.

Implement the source mass-properties operation: density-weighted shape
contributions, rotated inertia tensors, parallel-axis shifts, aggregate
center of mass and principal axes. Shape attachment and mass recomputation
are distinct operations, with the source's authored update semantics.

The migration stays in the existing production path:

| Boundary | Required change |
| --- | --- |
| `world.h`, `world.cpp`, reference adapter | Actor/shape attachment operations, shape-aware events and explicit mass update; reference comparisons select their backend explicitly |
| `native::Scene::Actor`, Pair and contact/cache records | Move authored shape state out of Actor; key collision/cache records by attachment; retain body identity and mass-frame state |
| `source_sc_scene_elements_native.h` and GPU producer | Map each attached element/volume to its rigid owner and shape pose; retire elements independently; retain sibling filtering |
| Sc interaction/island edges and Gu managers | Keep one manager per shape pair; map responding endpoints to body/link nodes without collapsing multiple contacts between the same bodies |
| Dy preparation/integration and reporting | Use body mass-center lever arms and one body update; publish shape identity alongside actor identity |

Keep stable topology mappings at admission/edit boundaries; do not rebuild a
second shape-to-body registry or all shape descriptors each frame.

**Exit workload:** a rotating dynamic compound has unequal, offset shapes
and a displaced mass center. Multiple shape pairs between the same two
actors retain separate contact histories and reports while producing one
linear/angular body response. Mutate and remove one shape, reuse its slot,
change motion/filter state, reject a frame, and continue simulation without
reviving contacts or losing the body. Compare the independent CPU reference
and execute compound box contact solving on both GPU APIs. Mixed sphere
contacts also run end to end, including device PCM and Dy.

Compound rigid bodies and independent shape lifetimes are implemented in
the native scene. The complete workload remains open for shared shape
authoring and filter/trigger semantics. Box/sphere device contacts and
compound rigid execution have cross-API physical qualification.

### Accelerated execution foundation — hybrid CPU/GPU scene

The native Scene owns actor, shape, contact-manager and island identity, rigid
state and result publication. Vulkan and D3D12 construct selected SAP,
aggregate, PCM, and Dy stages in one compute context, allocator and ordered
queue. Source numerical execution can run on the CPU or GPU between completed
frames without creating a second scene or discarding contact history.

- **Placement:** choose CPU or GPU stages from whole-frame cost, including CPU
  preparation, kernel time, dispatch, synchronization, transfer traffic and
  publication. Sparse structural work and bounded analytic Gu contacts may
  remain on the CPU. Incremental CPU SAP and dense GPU SAP are competing
  execution choices, not universal policies. GPU bounds/contact residency
  changes their crossover. Batched contact work and numerical Dy use GPU
  acceleration where total cost justifies it. Executor changes invalidate
  affected device pose caches without rebuilding unrelated shape state.
- **Dependencies:** keep GPU-produced records resident when their consumers
  can use them directly. A PCM witness fetch is permitted when Sc genuinely
  consumes contact geometry or friction history and the resulting CPU/GPU
  handoff is more efficient than moving that work to the device. Overlap
  independent host preparation with GPU submissions and readback. Record
  unavoidable joins; do not require zero host synchronization as a design goal.
- **Scheduling:** preserve accurate contact/joint connectivity, task ordering,
  sleep/wake, rollback and generation-safe retirement in one Sc graph. Reuse
  CPU-prepared Dy task boundaries when they expose the available independent
  islands; device admission can split groups that otherwise conceal GPU
  parallelism. Tile large connected islands without serializing them into one
  workgroup. Do not introduce separate persistent CPU and GPU island owners.
- **State and lifetime:** preserve the same scene-owned contact/response
  identities across mixed GPU PCM, CPU Gu, and CPU/GPU Dy execution. CPU Gu
  touch transitions update the shared device edge history independently of
  solver selection. Device-produced numerical state must not be re-uploaded
  merely to satisfy a host-facing abstraction. Keep hazard tracking,
  completion-delayed recycling, failure-atomic publication and explicit
  rollback/rebuild behavior.
- **Addressing and precision:** qualify local 32-bit offsets and segmented
  cross-allocation references under growth, relocation, aliasing and delayed
  reuse. Compare appropriate Vulkan BDA and D3D12 descriptor lowerings.
  Select precision by supported input range, conditioning, numerical quality
  and hardware cost rather than imposing FP64 on all operations.
- **Extension:** articulations, deformables, particles and coupled constraints
  join this existing scene clock and execution graph through their real state
  and response contracts. Their algorithms determine the necessary compute
  placement; no rigid-body surrogate or independent scene scheduler substitutes
  for their numerical models.

**Acceleration-candidate exit:** one production World can compose the available
GPU stages, run real coupled contacts and rigid constraints, switch CPU/GPU
numerical execution across completed frames, preserve consistent shape/contact
history and publication, and reject failed work atomically. Vulkan and D3D12
must compile and pass their available functional gates. A complete SDK feature
inventory and physical-GPU performance acceptance are separate milestones.

**Hardware qualification:** the initial scaled physical baseline is established.
Extend profiling to quiet and changing mixed-primitive scenes
at 1K, 10K and 100K active bodies where supported, varying the fraction of
moving shapes and found/lost pair density separately. Include wide connected
networks, independent islands and authored topology churn. Record numerical
quality, CPU and GPU critical paths, peak allocations, dispatches, transferred
bytes and waits. Build and qualify an equivalent CPU SAP -> GPU PCM -> GPU Dy
production configuration before selecting a broadphase crossover; the current
GPU World does not provide that placement. Measure CPU/GPU solver crossovers
and switching costs before installing any automatic selection policy. WARP and
software Vulkan validate functional behavior, not native GPU throughput.

### Geometry — primitives, convex, meshes and queries

Extend the existing device sphere contacts, convex/support mapping and
native scene queries. Extend CPU capsule geometry and contacts to the GPU,
convex-core/custom geometry where source-supported, triangle-mesh midphase,
heightfields and SDF geometry. Port cooking, BVH construction/refit, mesh
scaling, face/material identity and applicable geometry query operations
with the collision users. Reject unsupported pairs explicitly.

Delivery order: extend primitive and convex geometry queries (overlap,
sweep and shared spatial pruning); complete GPU capsule bounds and contact
generation using the existing CPU capsule geometry and query contracts; add triangle meshes, cooking
and midphase; extend to heightfields, SDF and custom geometry. Each slice
uses the existing Scene ownership and execution graph.

**Exit workloads:** mixed compound primitives and convex bodies on cooked
terrain, moving concave/SDF geometry where supported, and authored mesh
updates. Verify witness positions, normals, separation, feature/material IDs,
cache retirement and dynamics. Raycast, sweep and overlap results consume
the same authored geometry. Device-resident admission is tracked per pair;
CPU custom callbacks are explicit host boundaries.

### Rigid completion — constraints, TGS, CCD and scene semantics

Complete source contact/material forms, general constraint prep and joint
families (D6, fixed, revolute, spherical, prismatic, distance, gear and
rack-and-pinion), limits/drives/breakage/projection, PGS/TGS, discrete and
speculative CCD, sweep CCD, triggers, filtering/contact modification and
reports. Include scene queries/pruning, origin shifts, split simulate/fetch,
scene access rules, sleep/wake and capacity/failure behavior.

**Exit workloads:** a jointed rigid mechanism with limits,
drives and breakage; fast thin-feature impacts; conveyor/contact-modified
pairs; and a sleeping mixed-geometry world under insertion/removal, queries
and origin shift. Compare source scene behavior and validate long-running
stability. TGS is independently admitted; PGS success cannot close it.

### Articulations — start after shared topology/device contracts

Port reduced-coordinate links, spatial inertia, forward/inverse dynamics,
cache/Jacobian/mass-matrix operations, joint coordinates/limits/drives,
tendons/mimic constraints, loop constraints and source-supported GPU access.
Rigid and articulation contacts participate in the same interaction and
completion graph. This work need not wait for every rigid extension.

**Exit workload:** a driven multi-link mechanism manipulates and supports
ordinary rigid objects, with reciprocal contact response, limits, sleeping,
link/shape reports and lifecycle. Compare source articulation outputs plus
independent momentum and joint-residual checks. Add closed-loop and tendon
cases as those operations are admitted.

### FEM — surfaces and volumes with real coupling

Port simulation/collision mesh preparation, material models, FEM state and
integration, attachments/filters, self-contact and source-supported mixed
interactions. Volume and surface algorithms retain their own degrees of
freedom; this is not rigid motion with a deformed render mesh.

**Exit workloads:** a volumetric object deforms under gravity/contact and
returns reaction to a moving rigid or articulated participant; a surface
drapes and slides with thickness/self-contact. Check source stage results,
load/displacement response, mesh/time-step convergence, conditioning and
material limits. Attach, edit and retire objects during a multiframe scene.

### Particles and fluids — source PBD systems

Port particle buffers/phases/materials, neighborhood construction, collision,
PBD iteration, density/pressure/viscosity and source-supported boundaries
and feedback. Include particle creation/removal and applicable source
smoothing, anisotropy, neighborhood and isosurface utilities. Rendering
output does not replace fluid dynamics or force exchange.

**Exit workload:** a fluid basin with a moving dynamic obstacle and a
source-supported rigid/articulation coupling, showing reciprocal forces,
density/volume error and controlled particle loss at stated resolution and
step size. Compare source stages and hydrostatic/momentum checks. Verify
which interactions across separate particle systems are source-defined.

### SDK completion — carried with each subsystem

Deliver the corresponding compatible public API and application conformance
tests as each capability becomes available. Complete native scene/configuration APIs, immediate mode, direct GPU state
access, standalone queries/broadphase, controllers, vehicle components,
serialization/collections, deformable/mesh/particle extensions, statistics,
visualization and debugging. Include independent packaging and consumer
integration. The vehicle program includes suspension, tire, wheel,
drivetrain, steering, braking, road-query and rigid-body/constraint coupling.

**Exit workloads:** a controller and vehicle operate on the shared queried
world; serialized scenes restore all supported topology/material/state and
declared cache behavior; a GPU consumer reads/applies batched state without
a CPU pose round trip. A reference-free standalone SDK and host consumer
exercise each advertised feature and reject unsupported operations clearly.

## Interaction coverage

For each pairing of rigid, articulation, surface, volume and particle
systems, record collision, attachment, filtering, self-contact, material,
reaction, event/query availability and backend execution. Distinguish
source-supported behavior, a source limitation and a planned extension.
Unsupported source pairings remain explicit extension work; they do not
quietly count as implemented multiphysics.

Each admitted mixed interaction must identify its typed endpoints, geometric
witnesses, response mapping, substep clock, coupling iteration/order,
completion dependency and retirement owner. Test both directions of force
exchange. Prescribed kinematic motion is identified separately from a
participant capable of receiving reaction.

Use source-supported rigid/articulation, rigid/deformable and rigid/particle
couplings as early witnesses. Audit surface/volume, articulation/nonrigid,
particle/deformable and cross-system particle combinations before promising
parity. Deeper coupling beyond source capability remains a required extension
program, with its own algorithm and validation work.

## Evidence and performance gates

Every delivered capability updates its inventory entry with the production
API, compatible entry points and remaining compatibility gaps, state owner,
source operation, supported pairs/options/backends,
conformance workload, numerical limits, failure behavior and measurements.
Track functional, fidelity, robustness and performance acceptance separately.
No percentage based on files, kernels or subsystem names represents parity.

Use four complementary checks: independent source comparisons; exact
stage-level invariants where ordering permits; analytical/metamorphic
physics checks; and multiframe stress/lifecycle workloads. Native CPU/GPU
agreement alone is insufficient. For GPU-only features, source-stage
comparisons and reference device captures supplement physical checks.
CPU and GPU source algorithms may differ; compare equivalent configurations
and document legitimate numerical differences rather than demanding false
bitwise parity or widening tolerances after a failure.

Declare quality budgets before comparisons: contact/constraint residuals,
penetration, trajectory and angular error, density/volume error, and
energy/momentum balance after accounting for external work and intended
dissipation. Run time-step/iteration/mesh convergence where applicable.
Specify units, tolerances scale and supported parameter ranges.

Performance measurements cover a quiet scene, authored churn, many small
islands, one large island, dense contacts, mixed geometry and eventually
mixed solvers. Scale workloads by actual contacts/constraints/vertices/
particles as well as actor count. Start with 1K/10K/100K rigid checkpoints;
report resource-limit failures rather than silently simplifying them.

Record warmed Release-build median/p95/p99 host frame time, device critical
path/stage timestamps, host blocking, bytes transferred each direction,
submissions, descriptor/pipeline work, allocations/growth and peak memory.
Record adapter, driver, API, compiler, scene seed, step, solver settings,
quality and actual CPU/GPU stage selection. Construction and warm-up are
reported separately. Extend the existing scene harness and compute counters
rather than creating another benchmark scheduler or simulation path.

Set an absolute target frame budget and relative regression limit for each
representative hardware workload before accepting an optimization. Establish
these from the measured baseline. Compare
against the same-quality native baseline and source implementation where
hardware permits. An intentionally more expensive feature needs an explicit
quality/cost tradeoff, not a hidden change to the benchmark workload.

Vulkan 1.4 and D3D12 SM6.6 remain the baseline, with actual feature probes.
Wave32 must work; width-independent algorithms may use wave64. AMD is the
primary performance target, including both UMA and discrete-memory costs.
Software Vulkan/WARP remain functional infrastructure. Optional BDA, matrix
instructions or newer shader facilities must earn their packing, occupancy
and synchronization costs in integrated workloads.

## Beyond the source baseline

The extension backlog includes nonlinear/anisotropic/viscoelastic and
near-incompressible materials; rods/strands with bending and twist; thin
shells/membranes and pressure; wetting, adhesion, lubrication and film
transport; enclosed fluid/structure coupling; and material/surface fields
such as moisture and temperature. These are additional physics to implement,
not effects assumed to emerge from source parity.

Acceptance includes sliding nonlinear volumes, a compressed fluid-filled
membrane, strands attached to deforming surfaces, and pressure-dependent wet
sliding, eventually combined in one scene. Validate constitutive models,
resolution, coupling convergence and energy/momentum budgets. Partitioned
solvers are valid when their coupling is demonstrated. Measured fidelity and
frame cost determine supported use; visual plausibility alone does not.

## Execution discipline

Finish the current Scene delivery and Device decisions before another
unrelated optimization sequence. Start articulation, FEM and particle
production work as their shared prerequisites close; do not wait for complete
rigid SDK parity. Each implementation slice includes public use, real solver
execution, lifecycle and evidence. Optimize when it enables the next
capability or addresses a measured integrated bottleneck.

Keep this inventory current in the capability's own change. Historical
source-intake documents retain technical mappings, but do not define a
second milestone/status system. Review text and CI status cannot establish
semantic correctness; qualification must cite executable behavior.

Technical contracts: [architecture](ARCHITECTURE_CONTRACT.md),
[source intake](NATIVE_SOURCE_INTAKE.md),
[GPU trace](PHYSX_GPU_PORT.md),
[address lowering](GPU_MEMORY_ADDRESSING_RFC.md),
[performance](GPU_PORT_PERFORMANCE.md), and [build/integration](BUILDING.md).
