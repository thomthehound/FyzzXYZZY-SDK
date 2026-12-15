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

## GPU-resident frame completion

In the fully device-admitted configuration, the CPU owns authored mutations,
application-facing identities, required publication, events and resource
lifetimes. The device advances resident numerical state without host
interpretation of intermediate simulation products. Explicit CPU and hybrid
executors retain their own required producer/consumer boundaries.

CPU work scales with authored changes, required publication, events and
actual lifetime operations, plus bounded frame submission. It must not
independently scale with the body, candidate, contact-row or island
population merely to prepare device execution.

Complete the following tranches in order. Each tranche replaces an ownership
dependency and retires the corresponding redundant representation or pass.
Retention is useful only for records that remain necessary.

### 1. Persistent numerical ownership

- Address persistent actor dynamics, contact preparation, material, joint
  and friction records by stable source identity. Assign transient solver
  ordinals and row ranges only for actual numerical execution.
- Update records at authored mutations, physical membership changes and
  retirement. Separate numerical membership and capacity from refresh
  routing, graph classification and activity revisions.
- Preserve unaffected records across insertions, retirement, wake and
  sleep. Eliminate population-wide host staging, endpoint remapping and
  capacity reconstruction where the device already owns the inputs.

**Gate:** An isolated change does not invalidate or rebuild unrelated
numerical records. Stable frames do not reconstruct numerical membership.

Graph actor extent and eligibility follow roster insertion and retirement.
PCM numerical reservation edits maintain capacity aggregates and preserve
surviving preparations independently of refresh ordinals. Material edits
and imported history nominate stable edge owners, including response-cap
transitions that change endpoint references and row capacity. Independent
motion uses relative source slots and a reserved numerical range separate
from graph extent; graph capacity growth relocates records without reconstructing
them. Authored payload uploads do not invalidate retained activity.

The integration regressions check retained packed records across middle
candidate retirement, sparse material and history edits, exact numerical
capacity, admission-sized result publication, stable joint inputs and
independent motion through graph membership changes. They compare physical
response and integration with CPU execution. The numerical reservation
order can change without changing the underlying edge-owned records.

The retained CPU candidate graph and refresh routing are collision-topology
dependencies, not additional numerical owners. Their replacement belongs
to tranche 2; activity authority and transaction publication remain later
gates.

Cross-backend wide-island qualification covers the optimized preparation
shader and changing compact/wide task membership. Closeout also requires
the physical admission and lifecycle regressions on both backends. The
full WARP source suite remains subject to its admission-test timeout;
software adapter timing is not physical qualification.

### 2. Resident collision topology

- Feed broadphase candidates and PCM touch directly into numerical admission.
  Maintain device candidate membership and response connectivity through
  actual lifecycle changes.
- Remove host reconstruction of device graph inputs and speculative PCM
  refresh dependencies. Preserve filtering, contact identity, lost-edge
  handling and application-facing lifecycle publication.

The finite SAP producer already owns overlap membership, including pairs
that do not qualify for a contact manager. Sc owns contact-manager identity
and application-facing lifecycle. Neither the raw SAP pair ordinal nor the
sorted Sc candidate ordinal is a persistent numerical identity.

Implementation order:

1. Resolve device candidate membership to stable contact-manager handles.
   Apply Sc eligibility and authored refiltering at the membership boundary.
   Include aggregate remapping and infinite-plane candidates; retain the
   explicit host boundary for application callbacks and CPU Gu.
2. Generate admission endpoints and response classification from resident
   shape, actor, joint and manager records. Replace the host candidate-edge
   array and participating actor roster as device execution inputs, rather
   than adding a device copy of either. Derive execution ranges and
   exclusivity from the same topology; keep conservative allocation bounds
   where exact counts would require a host join.
3. Generate PCM refresh membership from resident candidates and actual cache
   invalidation or activity changes. Complete GPU PCM refreshes consume the
   resident manager order directly. Cache reset words reside in the
   manager route independently of refresh ordinals. Authored invalidation
   and manager admission stage cache resets without consulting the refresh
   roster. Resident actor words and stable manager endpoint records are
   published before PCM and borrowed by island admission. Partial and hybrid
   refreshes still require an explicit schedule. The device refresh selector
   generates a stable compact manager order, exact count and PCM/journal
   indirect dimensions from these resident inputs. Manager records identify
   GPU PCM ownership independently of activity or route invalidation; CPU Gu
   managers remain in the shared topology without entering the PCM selector.
   The snapshot records its restore domain independently of Sc publication.
   Counted rollback requires only the retained selection count and journal
   launch dimensions; it does not consume the selection's manager order.
   Candidate geometry consumes the selected count through indirect dispatch,
   with capacity-defined result/header offsets. Dense GJK and face expansion
   borrow the selected extent and launch dimensions; staged GJK/EPA reads
   only the selected result prefix. The PCM owner retains the counted schedule
   and separate launch resource through commit or rollback. The counted owner
   path publishes the device-selected count and EdgeIndices into a reserved
   output span at the existing witness join. One readback reserves the
   bounded header extent; only the selected prefix is published. Scene must
   consume that span. Counted submission requires no refresh requests:
   lifecycle-owned routes maintain continuation and face eligibility
   without a per-epoch host route traversal. The producer interface accepts
   a candidate domain and output reservation and returns the selected
   witness span. GPU-only Scene epochs borrow resident routes: partial epochs
   execute counted refreshes, while complete awake epochs use canonical order
   without scanning CPU requests. Sc verifies the selected membership against
   the still-host-prepared Dy reservation domain before committing the frame.
   Retire that preparation dependency
   before removing Sc's refresh roster.
   Plane manager routes own authored height and combined contact distance;
   refresh submission no longer rewrites those fields.
   Retained touch contributes directly to
   connectivity and numerical admission without scheduling dormant geometry.
   Preserve pre-loss wake connectivity until the relevant wake decisions
   are complete.
4. Retire candidate-ordinal reconciliation, graph reuse proofs and routing
   metadata that have no remaining lifecycle, publication or explicit
   hybrid consumer. Commit topology and touch together with the Scene
   transaction; rejected frames must not publish speculative membership.

**Gate:** Overlap insertion and removal propagate through contact generation,
admission and solving without mandatory host graph construction. Exercise
middle-manager retirement, equal-count pair replacement, refilter without a
geometric crossing, plane and aggregate membership, dormant retained touch,
mixed Gu/PCM, and rejected-frame recovery. Check physical response and
surviving stable identities, not merely matching candidate counts. Account
for host lifecycle work separately from graph preparation and graph uploads.

### 3. Device activity authority

- Resolve numerical activation, propagation, sleep and integration membership
  from device motion, touch and connectivity. Submit authored wake requests
  as mutations; publish actual activity events.
- Retire host-derived numerical activity rosters and arbitration. Preserve
  required speculative wake semantics and kinematic transitions.

**Gate:** Increasing unrelated dormant population introduces no
population-dependent host numerical preparation. Local wake/sleep changes
do not reconstruct unaffected activity or numerical membership.

### 4. Independent GPU frame execution

- Consume device-produced task ranges, worklists and indirect arguments
  without constructing host numerical solver tasks, body permutations
  or rows. Keep explicit CPU and hybrid execution contracts.
- Use the existing scene transaction and compute queue. Retire host
  task-completion machinery that has no publication or lifetime consumer.

**Gate:** A fully device-admitted frame constructs no host solver tasks,
body permutations or constraint rows for device consumption.

### 5. Publication and transaction boundary

- Publish required API results, lifecycle events and callbacks from committed
  device state. Consolidate transfers around actual consumers; do not
  observe intermediate numerical state merely to relay it to another kernel.
- Preserve failed-frame atomicity, pending authored inputs, event ordering,
  resource retirement and executor switching without redundant host numerical
  snapshots. Explicit host callbacks retain their required synchronization.

**Gate:** Every readback and host wait has a named application, transaction,
lifetime or explicitly selected hybrid consumer.

### 6. Retirement and qualification

- Delete superseded representations, retention proofs, alternate task
  construction and validation of redundant views. Preserve authoritative
  boundary validation and independent numerical conformance.
- Qualify stable awake scenes, dormant population scaling, isolated activity
  changes, sparse material/actor edits, contact churn, joint-induced wake,
  mixed contact producers, rejected frames and executor switching.
- Measure host preparation visits, upload and readback bytes, waits,
  submissions, CPU critical path, GPU execution and physical quality at
  1K, 10K and 100K bodies where capacity permits. Use structural ownership
  assertions as well as timing; software adapters establish functionality,
  not physical throughput.

**Gate:** No population-wide CPU preparation or intermediate host relay
remains in the fully device-admitted path. Required API publication and
explicit hybrid work are accounted for separately. Requalify both backends
before moving to numerical throughput optimization.

## Performance delivery order

After GPU-resident frame completion, connected-contact throughput is the immediate performance gate. Independent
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

### Storage and scheduling

- Separate physical allocation, shader binding and declared access extents.
  Exclude unused scratch and padding from hazards; do not create transfers
  or descriptors solely to communicate dependencies.
- Measure transient arena peaks, initialization and locality. Materialize
  numerical rows only for actual consumers. Conservative capacity is valid
  where resolving it would introduce a host join.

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
