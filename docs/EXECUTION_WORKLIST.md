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

## Performance delivery order

Connected-contact throughput is the immediate performance gate. Independent
contacts measure throughput with abundant parallelism; neither they nor a
first-step star result establish general solver scalability.

1. Qualify the same warmed workload on native CPU, reference CPU, GPU SAP/PCM
   with CPU Dy, GPU Dy with host admission, and GPU Dy with device admission.
   Begin with the confined 3D sphere network at 1K and 10K; extend to 100K
   when resource capacity permits. Retain the extreme-degree star and mixed
   chain workloads as distinct diagnostics. Add stack and irregular dense
   contact workloads to prevent specialization to the regular lattice.
2. Record quality with performance: active responding bodies, actual
   contact/constraint counts, geometric overlap, containment, energy,
   joint residuals and convergence where applicable. Establish absolute
   error and latency budgets per workload; compare at equivalent quality,
   not merely equal iteration count. Do not accept a speedup from dropped
   responses, premature sleep, reduced fidelity or unreported executor changes.
3. Attribute the critical path using normal Release timings and separate
   instrumented captures. Measure real-device register use, scratch/spills,
   occupancy, active lanes, dependency depth, memory transactions and
   dispatch costs for fused, packed and wide execution. Inspect generated
   ISA before attributing cost to register pressure or uniform loads.
4. Optimize the measured bottleneck. Compare FP32 operation order and FMA
   contraction at matched quality; test logical addressing using actual Dy
   endpoint, constraint and history access patterns. Evaluate degree-aware
   scheduling, block solves and alternative parallel iterative methods
   where dependency depth dominates. An alternative solver must earn its
   convergence and performance on the same state and contact contracts.
5. Requalify compatibility, numerical quality, rollback, and whole-frame
   performance on Vulkan and D3D12. No automatic crossover or precision
   policy without workload evidence. Native scientific models remain
   independent of the compatible application's required numerical behavior.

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
  Preserve PGS ordering where the selected compatibility policy requires
  it. Alternative formulations require equivalent physical response and
  convergence evidence. Never depend on cross-workgroup spin-wait progress.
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
- Attribute fused-kernel costs on both backends using physical GPU
  register, spill, occupancy, memory and dependency measurements. Preserve
  equivalent numerical behavior for the selected policy.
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
- Keep named CTest groups and failure diagnostics. Split large source
  units along actual ownership and dependency boundaries, not arbitrary
  line counts. Remove redundant build registration and obsolete active
  documentation when the corresponding owner changes.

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
