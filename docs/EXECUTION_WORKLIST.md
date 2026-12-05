<!-- SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Execution architecture worklist

The [architecture contract](ARCHITECTURE_CONTRACT.md) and
[Scene-owned compute frame](SCENE_COMPUTE_FRAME.md) define execution
ownership, dependencies, data placement and publication.
The [roadmap](ROADMAP.md) owns capability delivery. This worklist tracks
execution improvements beyond the qualified rigid-body foundation.

## Qualified foundation

- One Scene transaction owns actor, shape, contact-manager and island
  identity, state publication, history and rollback. CPU and GPU Dy are
  explicit executor choices between completed frames.
- A shared compute context, heap and ordered source queue compose SAP,
  aggregate, PCM and Dy stages. Independent host preparation overlaps
  device work. Witness and numerical readbacks have independent submission
  ownership; joins follow actual CPU consumers.
- Resident Sc admission produces deterministic task, body and response
  streams and indirect dispatch arguments. CPU task boundaries remain
  useful when they already expose parallelism. CPU Gu and GPU PCM share
  physical-touch history; neither owns a duplicate contact graph.
- Dy uses lane-owned packed independent constraints, compact cooperative
  tasks and partitioned wide tasks. Free-flight integration has no
  constraint work. Numerical preparation and inertia generation stay with
  their consumers. Eligible exclusive contact and joint rows need no
  global numerical backing; other rows retain the required storage.
- Persistent actor, joint, contact and topology inputs are reused.
  Transient arenas, transfer staging and descriptors reuse bounded
  working sets. Both backends validate access ranges and retire resources
  after their actual consumers complete.
- Integration coverage exercises rejected transactions, changing
  connectivity, mixed contact producers, numerical executor switching,
  packed/compact/wide solving and independent integration. The complete
  scaled physical suite passes on Vulkan and D3D12 in normal and
  instrumented Release configurations.

The [hardware baseline](HARDWARE_QUALIFICATION.md#initial-physical-baseline)
establishes correctness for the covered configurations and identifies
performance targets. It does not establish full capability coverage or
universal GPU superiority.

## Execution and lifetime work

### Critical path and residency

- Reduce Sc collision preparation, host observation and synchronization
  costs using whole-frame traces. Reuse unchanged accurate connectivity,
  component ordering and admission data; handle edge removal, splits,
  wake, retirement and authored changes exactly.
- Revisit broadphase-to-PCM overlap and independent resident numerical
  work. Preserve Sc identity/filtering and real contact touch. Compare
  sparse CPU work with resident GPU work only in equivalent production
  configurations.
- Continue separating physical allocation, shader binding and declared
  access extents. Exclude padding and unused scratch from hazards; do not
  create transfers or descriptors solely to communicate dependencies.
- Measure transient arena peaks, initialization and locality. Keep
  persistent histories separate from transient storage; materialize
  numerical rows only for actual consumers. Conservative pre-witness
  capacity is valid where resolving it would introduce a host join.

### Numerical execution

- Investigate high-degree fused tasks and wide-island classification.
  Measure dependency depth, retained schedule construction, mixed
  iteration budgets, lane utilization and cross-cluster communication.
  Preserve PGS ordering, biased motion, friction and convergence; never
  depend on cross-workgroup spin-wait forward progress.
- Retain local endpoint-owned runs and first-iteration resident-wide
  preparation. Extend them only where whole-frame evidence supports the
  change.
- Evaluate pair-local PCM/GJK/EPA fusion, worklist necessity and
  cooperative support searches for complex convex geometry.
- Establish CPU/GPU crossover and switching costs using connectivity,
  constraint density, residency and numerical quality rather than actor
  count alone. No automatic executor selection without this evidence.

### Backend cost

- Separate cold pipeline creation and first-use submission costs from
  warmed numerical execution. Evaluate pipeline ownership, compilation,
  cache reuse and shader specialization without sharing mutable scene
  state.
- Attribute D3D12 fused-kernel costs with native register, spill,
  occupancy and memory measurements. Preserve equivalent Vulkan and
  D3D12 numerical behavior.
- Extend calibrated CPU/GPU overlap, native allocation/residency
  accounting and 100K-scale measurements. Report resource limits
  without silently reducing the workload.

### Maintenance

- Review rollback, retirement and publication when changing ownership.
  Remove superseded paths and duplicated state at their authoritative
  owner.
- Keep independent numerical checks and high-signal lifecycle and
  dependency regressions. Eliminate redundant tests without reducing
  functional coverage.
- Review CI caching, shader builds, suite partitioning and runner
  reliability.

## Qualification

Use the [physical qualification procedure](HARDWARE_QUALIFICATION.md).
Compare equivalent scene configurations, solver quality and instrumentation
modes. Record warmed frame distributions, CPU preparation and joins,
device segments, submissions, transferred bytes, peak allocations and
convergence. Software adapters validate functional behavior, not physical
GPU throughput.

A stage boundary requires a numerical dependency, device-wide coordination,
host observation or resource lifetime constraint. Dispatch count alone
does not establish an improvement. Maintain one authoritative scene and
numerical state; do not introduce a general-purpose graph runtime or a
shadow solver.
