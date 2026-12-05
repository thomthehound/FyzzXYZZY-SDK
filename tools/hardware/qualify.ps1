# SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
# SPDX-License-Identifier: Apache-2.0

[CmdletBinding()]
param(
    [ValidateSet('Both', 'Vulkan', 'D3D12')]
    [string]$Backend = 'Both',
    [string]$VulkanBuild = 'build-profile-vulkan',
    [string]$D3D12Build = 'build-profile-d3d12',
    [string]$OutputDirectory = 'build-hardware-evidence',
    [ValidateRange(1, 50)]
    [int]$Samples = 7,
    [ValidateRange(0, 10)]
    [int]$WarmupRuns = 2,
    [string]$Scenario,
    [switch]$Benchmark,
    [switch]$Scale,
    [switch]$Uninstrumented,
    [switch]$ValidateArtifactsOnly,
    [switch]$DyDisassembly,
    [string]$SummarizeEvidence,
    [string]$ReferenceBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

if (-not $IsWindows) {
    throw 'Physical-GPU qualification currently targets Windows PowerShell 7.'
}
if (-not $ValidateArtifactsOnly -and -not $SummarizeEvidence -and
    $env:FYZZXYZZY_D3D12_FORCE_WARP -eq '1') {
    throw 'Physical-GPU qualification cannot run with FYZZXYZZY_D3D12_FORCE_WARP=1.'
}

$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$instrumentation = if ($Uninstrumented) { 'none' } else { 'FYZZXYZZY_PROFILE_GPU' }
if ($Uninstrumented) {
    if (-not $PSBoundParameters.ContainsKey('VulkanBuild')) { $VulkanBuild = 'build-native' }
    if (-not $PSBoundParameters.ContainsKey('D3D12Build')) { $D3D12Build = 'build-native-d3d12' }
}
function Resolve-RepositoryPath([string]$Path) {
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $repo $Path))
}

function Percentile([double[]]$Values, [double]$Fraction) {
    $sorted = @($Values | Sort-Object)
    if ($sorted.Count -eq 0) { throw 'Cannot summarize an empty sample.' }
    $position = ($sorted.Count - 1) * $Fraction
    $low = [int][Math]::Floor($position)
    $high = [int][Math]::Ceiling($position)
    return [double]$sorted[$low] + ($position - $low) *
        ([double]$sorted[$high] - [double]$sorted[$low])
}

function Get-ScenarioMetrics([string[]]$Lines) {
    $metrics = @()
    foreach ($line in $Lines) {
        if (-not $line.StartsWith('FYZZXYZZY_METRIC ')) { continue }
        $fields = [ordered]@{}
        foreach ($token in ($line -split '\s+' | Select-Object -Skip 1)) {
            $pair = $token.Split('=', 2)
            if ($pair.Count -ne 2) { continue }
            if ($pair[1] -match '^-?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$') {
                $fields[$pair[0]] = [double]::Parse(
                    $pair[1], [Globalization.CultureInfo]::InvariantCulture)
            } else {
                $fields[$pair[0]] = $pair[1]
            }
        }
        $metrics += $fields
    }
    return $metrics
}


function Convert-TraceFields([string]$Line) {
    $fields = [ordered]@{}
    foreach ($token in ($Line -split '\s+' | Select-Object -Skip 1)) {
        $pair = $token.Split('=', 2)
        if ($pair.Count -ne 2) { continue }
        [long]$integer = 0
        [double]$fractional = 0
        if ([long]::TryParse($pair[1], [ref]$integer)) {
            $fields[$pair[0]] = $integer
        } elseif ([double]::TryParse(
            $pair[1], [Globalization.NumberStyles]::Float,
            [Globalization.CultureInfo]::InvariantCulture,
            [ref]$fractional)) {
            $fields[$pair[0]] = $fractional
        } else {
            $fields[$pair[0]] = $pair[1]
        }
    }
    return $fields
}

function Get-Executable([string]$Build, [string]$Name) {
    foreach ($candidate in @(
        (Join-Path $Build "Release/$Name.exe"),
        (Join-Path $Build "$Name.exe")
    )) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    throw "Missing Release executable $Name in $Build. Build the scene test target first."
}

function Get-BackendConfig([string]$Api, [string]$Build) {
    $buildPath = Resolve-RepositoryPath $Build
    $cache = Join-Path $buildPath 'CMakeCache.txt'
    if (-not (Test-Path -LiteralPath $cache -PathType Leaf)) {
        throw "Missing CMakeCache.txt: $cache"
    }
    $cacheText = Get-Content -LiteralPath $cache -Raw
    if ($cacheText -match '(?m)^CMAKE_BUILD_TYPE:STRING=(?!Release\r?$)\S+') {
        throw "The $Api build is not a Release configuration."
    }
    $profileSetting = if ($Uninstrumented) { 'OFF' } else { 'ON' }
    if ($cacheText -notmatch "(?m)^FYZZXYZZY_PROFILE_GPU:BOOL=$profileSetting\r?$") {
        throw "The $Api build must set -DFYZZXYZZY_PROFILE_GPU=$profileSetting."
    }
    $suffix = if ($Api -eq 'Vulkan') { 'spv' } else { 'dxil' }
    $manifestType = if ($Api -eq 'Vulkan') { 'spirv' } else { 'dxil' }
    $exeName = if ($Api -eq 'Vulkan') {
        'fyzzxyzzy_source_sc_gpu_pcm_scene'
    } else {
        'fyzzxyzzy_source_sc_gpu_pcm_scene_d3d12'
    }
    if (-not $ValidateArtifactsOnly) {
        $sourceEntry = [regex]::Match($cacheText, '(?m)^CMAKE_HOME_DIRECTORY:INTERNAL=([^\r\n]+)')
        if (-not $sourceEntry.Success -or
            (Resolve-Path -LiteralPath $sourceEntry.Groups[1].Value).Path -ne $repo) {
            throw "The $Api build does not belong to this repository: $buildPath"
        }
        Write-Host "Building $Api qualification artifacts: $buildPath"
        & cmake --build $buildPath --config Release --target $exeName --parallel 8 | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "$Api qualification build failed ($LASTEXITCODE)."
        }
    }
    $kernels = Join-Path $buildPath 'kernels'
    $shaderArguments = @(
        (Join-Path $kernels "fyzzxyzzy_native_sap_$manifestType.manifest"),
        (Join-Path $kernels "fyzzxyzzy_native_pcm_$suffix.manifest"),
        (Join-Path $kernels "fyzzxyzzy_native_dy_distance_$suffix.manifest"),
        (Join-Path $kernels "fyzzxyzzy_native_dy_convex_$suffix.manifest")
    )
    $aggregate = Join-Path $kernels "fyzzxyzzy_native_aggregate_$manifestType.manifest"
    foreach ($file in @($shaderArguments) + @($aggregate)) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
            throw "Missing compiled shader artifact: $file"
        }
    }
    foreach ($manifest in @($shaderArguments) + @($aggregate)) {
        foreach ($line in (Get-Content -LiteralPath $manifest | Select-Object -Skip 1)) {
            if ([string]::IsNullOrWhiteSpace($line)) { continue }
            $fields = $line -split '\s+'
            if ($fields.Count -ne 2) {
                throw "Malformed shader manifest entry: $manifest -- $line"
            }
            $shader = Join-Path $kernels $fields[1]
            if (-not (Test-Path -LiteralPath $shader -PathType Leaf)) {
                throw "Missing manifest shader artifact: $shader"
            }
        }
    }
    return [pscustomobject]@{
        Api = $Api
        Build = $buildPath
        Executable = (Get-Executable $buildPath $exeName)
        Arguments = $shaderArguments
        Aggregate = $aggregate
    }
}

if ($Benchmark -and (-not $Scenario -or $Scale -or $ValidateArtifactsOnly -or $SummarizeEvidence)) {
    throw 'Benchmark requires a single scenario and no scale, validation, or report-only flags.'
}

if ($ReferenceBuild -and (-not $Benchmark -or -not $Uninstrumented -or
    -not $Scenario.StartsWith('hardware_dense_'))) {
    throw 'ReferenceBuild requires an uninstrumented dense-contact benchmark.'
}

if ($DyDisassembly -and ($Backend -eq 'Vulkan' -or $ValidateArtifactsOnly -or $SummarizeEvidence)) {
    throw 'Dy disassembly requires a D3D12 qualification run.'
}

if ($SummarizeEvidence) {
    if ($ValidateArtifactsOnly -or $Scenario -or $Scale) {
        throw 'Evidence summarization cannot run with validation, scenario, or scale flags.'
    }
    $out = Resolve-RepositoryPath $SummarizeEvidence
    $evidence = Join-Path $out 'runs.jsonl'
    $traces = Join-Path $out 'trace.jsonl'
    $requiredEvidence = @($evidence)
    if (-not $Uninstrumented) { $requiredEvidence += $traces }
    elseif (Test-Path -LiteralPath $traces -PathType Leaf) {
        throw 'Instrumented evidence cannot be summarized as uninstrumented.'
    }
    foreach ($file in $requiredEvidence) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
            throw "Missing qualification evidence: $file"
        }
    }
    $records = [System.Collections.Generic.List[object]]::new()
    foreach ($line in [System.IO.File]::ReadLines($evidence)) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $record = ConvertFrom-Json -InputObject $line
        if ($record.instrumentation -ne $instrumentation) {
            throw "Qualification evidence instrumentation mismatch: $($record.log)"
        }
        if ($record.exit_code -ne 0 -or -not $record.qualified) {
            throw "Cannot summarize failed qualification: $($record.log)"
        }
        $records.Add($record)
    }
    if ($records.Count -eq 0) { throw 'Qualification evidence has no runs.' }
    $configs = @($records | Group-Object backend | ForEach-Object {
        [pscustomobject]@{ Api = $_.Name }
    })
    $profiles = @($records | Where-Object { $_.phase -eq 'sample' } |
        Select-Object -ExpandProperty case -Unique)
    if ($profiles.Count -eq 0) {
        throw 'Qualification evidence has no profiling samples.'
    }
} else {
$configs = @()
if ($Backend -in @('Both', 'Vulkan')) {
    $configs += Get-BackendConfig 'Vulkan' $VulkanBuild
}
if ($Backend -in @('Both', 'D3D12')) {
    $configs += Get-BackendConfig 'D3D12' $D3D12Build
}
if ($ValidateArtifactsOnly) {
    foreach ($config in $configs) {
        Write-Host "Validated $($config.Api) qualification artifacts: $($config.Build)"
    }
    exit 0
}

if ($ReferenceBuild) {
    $cpuBuild = Resolve-RepositoryPath $ReferenceBuild
    $cpuCache = Get-Content -LiteralPath (Join-Path $cpuBuild 'CMakeCache.txt') -Raw
    if ($cpuCache -notmatch '(?m)^FYZZXYZZY_ENABLE_PHYSX_SOURCE:BOOL=ON\r?$' -or
        $cpuCache -notmatch '(?m)^FYZZXYZZY_PROFILE_GPU:BOOL=OFF\r?$' -or
        $cpuCache -match '(?m)^CMAKE_BUILD_TYPE:STRING=(?!Release\r?$)\S+') {
        throw 'CPU comparison requires a Release, reference-enabled, uninstrumented build.'
    }
    $cpuSource = [regex]::Match($cpuCache, '(?m)^CMAKE_HOME_DIRECTORY:INTERNAL=([^\r\n]+)')
    if (-not $cpuSource.Success -or
        (Resolve-Path -LiteralPath $cpuSource.Groups[1].Value).Path -ne $repo) {
        throw 'CPU comparison build must belong to this repository.'
    }
    & cmake --build $cpuBuild --config Release --target fyzzxyzzy_dense_contact_cpu --parallel 8 | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'CPU comparison build failed.' }
    $cpuExe = Get-Executable $cpuBuild 'fyzzxyzzy_dense_contact_cpu'
    foreach ($mode in @('native', 'reference')) {
        $api = if ($mode -eq 'native') { 'NativeCPU' } else { 'ReferenceCPU' }
        $configs += [pscustomobject]@{
            Api = $api
            Build = $cpuBuild
            Executable = $cpuExe
            Arguments = @($mode)
        }
    }
}

$env:FYZZXYZZY_D3D12_REQUIRE_HARDWARE = '1'
$env:FYZZXYZZY_VULKAN_REQUIRE_HARDWARE = '1'
$env:FYZZXYZZY_D3D12_FORCE_WARP = '0'
$env:FYZZXYZZY_PIPELINE_METRICS = if ($Uninstrumented) { '0' } else { '1' }

$root = Resolve-RepositoryPath $OutputDirectory
$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$out = Join-Path $root $stamp
New-Item -ItemType Directory -Path $out | Out-Null
$commit = (& git -C $repo rev-parse HEAD 2>$null)
$dirty = @(& git -C $repo status --porcelain 2>$null)
$adapters = @(Get-CimInstance Win32_VideoController |
    Select-Object Name, DriverVersion, PNPDeviceID)
$metadata = [ordered]@{
    created_utc = (Get-Date).ToUniversalTime().ToString('o')
    repository_commit = $commit
    working_tree_dirty = $dirty.Count -ne 0
    host = [Environment]::MachineName
    os = [Environment]::OSVersion.VersionString
    powershell = $PSVersionTable.PSVersion.ToString()
    graphics_controllers = $adapters
    backend = $Backend
    samples = $Samples
    warmup_runs = $WarmupRuns
    scale = [bool]$Scale
    scenario = $Scenario
    instrumentation = $instrumentation
    dy_disassembly = [bool]$DyDisassembly
    builds = @($configs | ForEach-Object { [ordered]@{
        backend = $_.Api
        directory = $_.Build
        executable = $_.Executable
    } })
}
$metadata | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (
    Join-Path $out 'metadata.json') -Encoding utf8

if ($DyDisassembly) {
    $config = $configs | Where-Object Api -eq 'D3D12'
    $cache = Get-Content -LiteralPath (Join-Path $config.Build 'CMakeCache.txt') -Raw
    $dxc = [regex]::Match($cache, '(?m)^FYZZXYZZY_DXC:FILEPATH=([^\r\n]+)')
    if (-not $dxc.Success -or -not (Test-Path -LiteralPath $dxc.Groups[1].Value -PathType Leaf)) {
        throw 'D3D12 build has no resolved DXC compiler.'
    }
    $compiler = $dxc.Groups[1].Value
    $disassembly = Join-Path $out 'dy-disassembly'
    New-Item -ItemType Directory -Path $disassembly | Out-Null
    $shaders = @($config.Arguments[2..3] | ForEach-Object {
        $manifest = $_
        Get-Content -LiteralPath $manifest | Select-Object -Skip 1 |
            ForEach-Object { Join-Path (Split-Path -Parent $manifest) (($_ -split '\s+')[1]) }
    } | Sort-Object -Unique)
    foreach ($shader in $shaders) {
        $target = Join-Path $disassembly ((Split-Path -Leaf $shader) + '.txt')
        & $compiler -dumpbin $shader | Set-Content -LiteralPath $target -Encoding utf8
        if ($LASTEXITCODE -ne 0 -or (Get-Item -LiteralPath $target).Length -eq 0) {
            throw "DXIL disassembly failed: $shader"
        }
    }
}

$records = [System.Collections.Generic.List[object]]::new()
$evidence = Join-Path $out 'runs.jsonl'
$traces = Join-Path $out 'trace.jsonl'
$sequence = 0

function Invoke-Scenario($Config, [string]$Case, [string]$Phase, [int]$Index) {
    $script:sequence++
    $logName = '{0}-{1}-{2}-{3:D3}.log' -f $Config.Api, $Case, $Phase, $script:sequence
    $logPath = Join-Path $out $logName
    $argv = @($Config.Arguments) + @($Case)
    if ($Case -eq 'aggregate_coupled') { $argv += $Config.Aggregate }
    $cpuOnly = $Config.Api -in @('NativeCPU', 'ReferenceCPU')
    if (-not $cpuOnly -and ($Case.StartsWith('hardware_scene_') -or $Case.StartsWith('hardware_dense_')) -and $Phase -eq 'sample' -and
        ($Index % 2) -eq 1) {
        $argv += 'gpu-first'
    }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $lines = @(& $Config.Executable @argv 2>&1 | ForEach-Object { "$_" })
    $status = $LASTEXITCODE
    $clock.Stop()
    $lines | Set-Content -LiteralPath $logPath -Encoding utf8
    $adapterLines = @($lines | Where-Object { $_.StartsWith('FYZZXYZZY_ADAPTER ') })
    $passMarker = if ($cpuOnly) {
        "Dense CPU contact $($Config.Arguments[0]) $Case PASS"
    } else { "Native Sc GPU PCM scene $Case PASS" }
    $pass = @($lines | Where-Object { $_ -eq $passMarker })
    $selectedAdapter = if ($adapterLines.Count -gt 0) { $adapterLines[0] } else { $null }
    $hasTrace = @($lines | Where-Object { $_.StartsWith('FYZZXYZZY_TRACE ') }).Count -gt 0
    $hasGpuTrace = @($lines | Where-Object { $_.StartsWith('FYZZXYZZY_TRACE kind=gpu ') }).Count -gt 0
    $traceOverflow = @($lines | Where-Object {
        $_.StartsWith('FYZZXYZZY_TRACE kind=overflow ')
    }).Count -ne 0
    $failure = if ($traceOverflow) {
        'Profiling could not retain the complete trace'
    } elseif ($Uninstrumented -and $hasTrace) {
        'Uninstrumented build emitted profiling records'
    } elseif (-not $Uninstrumented -and ($Case.StartsWith('hardware_scene_') -or $Case.StartsWith('hardware_dense_')) -and -not $hasGpuTrace) {
        'Hardware scene produced no GPU timestamps'
    } elseif ($status -ne 0 -or $pass.Count -ne 1 -or
        ($cpuOnly -and $adapterLines.Count -ne 0) -or
        (-not $cpuOnly -and $adapterLines.Count -ne 1)) {
        'Qualification failed'
    } else { $null }
    $record = [pscustomobject][ordered]@{
        backend = $Config.Api
        case = $Case
        phase = $Phase
        run = $Index
        exit_code = $status
        qualified = $null -eq $failure
        failure = $failure
        instrumentation = $instrumentation
        process_wall_ms = $clock.Elapsed.TotalMilliseconds
        adapter = $selectedAdapter
        metrics = @(Get-ScenarioMetrics $lines)
        log = $logName
    }
    $records.Add($record)
    $record | ConvertTo-Json -Depth 10 -Compress |
        Add-Content -LiteralPath $evidence -Encoding utf8
    $traceRecords = [System.Collections.Generic.List[string]]::new()
    foreach ($line in $lines) {
        if (-not $line.StartsWith('FYZZXYZZY_TRACE ')) { continue }
        $item = [ordered]@{
            backend = $Config.Api
            case = $Case
            phase = $Phase
            run = $Index
            log = $logName
            event = (Convert-TraceFields $line)
        }
        $traceRecords.Add(($item | ConvertTo-Json -Depth 8 -Compress))
    }
    if ($traceRecords.Count -gt 0) {
        Add-Content -LiteralPath $traces -Value $traceRecords.ToArray() -Encoding utf8
    }
    if ($failure) {
        $diagnostics = @($lines | Where-Object {
            $_.StartsWith('Native Sc GPU PCM scene regression FAILED:') -or
            ($_.StartsWith('FYZZXYZZY_METRIC ') -and
             ($_.Contains('phase=state_mismatch') -or
              $Case.StartsWith('wide_islands_diagnose')))
        })
        if ($diagnostics.Count -eq 0) {
            $diagnostics = @($lines | Where-Object {
                -not $_.StartsWith('FYZZXYZZY_TRACE ')
            } | Select-Object -Last 12)
        }
        foreach ($diagnostic in $diagnostics) {
            Write-Host $diagnostic
        }
        throw "${failure}: $($Config.Api) $Case ($Phase) -- $logPath"
    }
    Write-Host ('{0,-6} {1,-20} {2,-10} process_wall_ms={3,9:N2}' -f
        $Config.Api, $Case, $Phase, $clock.Elapsed.TotalMilliseconds)
}

if ($Scenario -and -not $Benchmark) {
    foreach ($config in $configs) {
        Invoke-Scenario $config $Scenario 'correctness' 0
    }
    Write-Host "Targeted qualification passed. Evidence: $out"
    exit 0
}

$correctness = @(
    'sap_overlap', 'compound_shapes', 'scene', 'device_admission',
    'device_admission_scene', 'device_admission_mixed_scene',
    'device_admission_joint_scene', 'indirect_api',
    'coupled_stack', 'coupled_solver', 'mixed_solver', 'legacy_gu_solver', 'dy_switch',
    'host_packed', 'plane_only_pcm', 'single_island', 'distance_solver', 'free_integration',
    'sparse_contacts', 'compound_solver', 'sphere_solver', 'capsule_solver', 'friction_normal',
    'convex_plane', 'convex_finite', 'aggregate_coupled',
    'wide_islands', 'zero_response_wide', 'dual_hub', 'star_island',
    'hardware_scene_1k', 'hardware_dense_smoke'
)
$profiles = @('hardware_scene_1k', 'coupled_solver', 'mixed_solver',
    'host_packed', 'device_admission_mixed_scene', 'single_island', 'wide_islands')
if ($Scale) {
    $correctness += @('hardware_scene_10k', 'star_island_10k', 'wide_islands_10k')
    $profiles += @('hardware_scene_10k', 'star_island_10k')
}
if ($Benchmark) {
    if ($Scenario -notin $correctness -and
        $Scenario -notin @('hardware_scene_10k', 'hardware_scene_10k_spheres',
                           'hardware_scene_10k_no_friction', 'star_island_10k', 'wide_islands_10k',
                           'hardware_dense_1k', 'hardware_dense_10k', 'hardware_dense_100k')) {
        throw "Scenario is not a qualification benchmark: $Scenario"
    }
    $correctness = @($Scenario)
    $profiles = @($Scenario)
}
foreach ($config in $configs) {
    foreach ($case in $correctness) {
        Invoke-Scenario $config $case 'correctness' 0
    }
    foreach ($case in $profiles) {
        for ($i = 0; $i -lt $WarmupRuns; $i++) {
            Invoke-Scenario $config $case 'warmup' $i
        }
        for ($i = 0; $i -lt $Samples; $i++) {
            Invoke-Scenario $config $case 'sample' $i
        }
    }
}
}

$summary = @()
foreach ($config in $configs) {
    foreach ($case in $profiles) {
        $times = @($records |
            Where-Object { $_.backend -eq $config.Api -and
                $_.case -eq $case -and $_.phase -eq 'sample' } |
            ForEach-Object { [double]$_.process_wall_ms })
        $entry = [ordered]@{
            backend = $config.Api
            case = $case
            samples = $times.Count
            instrumentation = $instrumentation
            process_wall_p50_ms = (Percentile $times 0.50)
            process_wall_p95_ms = (Percentile $times 0.95)
            process_wall_p99_ms = (Percentile $times 0.99)
        }
        if ($case.StartsWith('hardware_scene_') -or $case.StartsWith('hardware_dense_')) {
            $selected = @($records | Where-Object {
                $_.backend -eq $config.Api -and
                $_.case -eq $case -and $_.phase -eq 'sample'
            })
            $executors = if ($config.Api -in @('NativeCPU','ReferenceCPU')) {
                @('cpu')
            } else { @('cpu', 'gpu_host', 'gpu_device') }
            foreach ($executor in $executors) {
                $gpuValue = if ($executor -eq 'cpu') { 0.0 } else { 1.0 }
                $admissionValue = if ($executor -eq 'gpu_device') { 1.0 } else { 0.0 }
                $frames = @($selected | ForEach-Object {
                    $_.metrics | Where-Object {
                        $_.suite -eq 'hardware_step' -and
                        $_.gpu_dy -eq $gpuValue -and
                        $_.device_admission -eq $admissionValue
                    } | ForEach-Object { [double]$_.step_ms }
                })
                if ($frames.Count -eq 0) {
                    throw "No $executor whole-scene frame samples for $($config.Api) $case."
                }
                $entry[($executor + '_frame_samples')] = $frames.Count
                $entry[($executor + '_frame_p50_ms')] = (Percentile $frames 0.50)
                $entry[($executor + '_frame_p95_ms')] = (Percentile $frames 0.95)
                $entry[($executor + '_frame_p99_ms')] = (Percentile $frames 0.99)
                if ($case.StartsWith('hardware_dense_')) {
                    $qualityExecutor = if ($config.Api -eq 'NativeCPU') { 'native_cpu' }
                        elseif ($config.Api -eq 'ReferenceCPU') { 'reference_cpu' }
                        elseif ($executor -eq 'cpu') { 'hybrid_cpu_dy' }
                        else { $executor }
                    $quality = @($selected | ForEach-Object {
                        $_.metrics | Where-Object {
                            $_.suite -eq 'dense_quality' -and
                            $_.executor -eq $qualityExecutor -and $_.phase -eq 'final'
                        }
                    })
                    if ($quality.Count -ne $selected.Count) {
                        throw "Missing dense workload quality: $($config.Api) $executor"
                    }
                    foreach ($field in @('max_penetration','rms_penetration','max_wall_penetration',
                                         'kinetic_per_mass','potential_per_mass')) {
                        $entry[($executor + '_' + $field + '_p50')] =
                            Percentile @($quality | ForEach-Object { [double]$_.$field }) 0.50
                    }
                    foreach ($field in @('active','near_pairs','largest_near_component')) {
                        $entry[($executor + '_' + $field + '_min')] =
                            ($quality | ForEach-Object { [double]$_.$field } |
                                Measure-Object -Minimum).Minimum
                    }
                }
            }
        }
        $summary += [pscustomobject]$entry
    }
}
$summary | ConvertTo-Json -Depth 5 |
    Set-Content -LiteralPath (Join-Path $out 'summary.json') -Encoding utf8

if ($Uninstrumented) {
    Write-Host "Release qualification summary: $out"
    exit 0
}
if (-not (Test-Path -LiteralPath $traces -PathType Leaf)) {
    throw "Profiling produced no trace file: $traces"
}
$pipelineLabels = @{}
$frameModes = @{}
$earlyAdmission = @{}
$requestedAdmission = @{}
$solverCounts = @{}
foreach ($line in [System.IO.File]::ReadLines($traces)) {
    $record = ConvertFrom-Json -InputObject $line
    if ($record.phase -ne 'sample') { continue }
    $event = $record.event
    if ($event.kind -eq 'pipeline') {
        $key = "$($record.log)|$($event.context)|$($event.pipeline)"
        $pipelineLabels[$key] = $event.label
    } elseif ($event.kind -eq 'frame' -and $event.success -eq 1) {
        $key = "$($record.log)|$($event.trace_id)"
        $frameModes[$key] = [pscustomobject]@{
            mode = if ($event.gpu_dy -eq 1) { 'gpu-dy' } else { 'cpu-dy' }
            frame = [long]$event.frame
        }
    } elseif ($event.kind -eq 'counter' -and
              ($record.case.StartsWith('hardware_scene_') -or
               $record.case.StartsWith('hardware_dense_'))) {
        $key = "$($record.log)|$($event.trace_id)"
        if ($event.name -eq 'sc.device_island_requested') {
            $requestedAdmission[$key] = [long]$event.value
        } elseif ($event.name -eq 'sc.device_island_early') {
            $earlyAdmission[$key] = [long]$event.value
        } elseif ($event.name -in @('solver_tasks', 'solver_bodies', 'constraint_descriptors')) {
            if (-not $solverCounts.ContainsKey($key)) {
                $solverCounts[$key] = @{}
            }
            $solverCounts[$key][$event.name] = [long]$event.value
        }
    }
}
$stages = [System.Collections.Generic.Dictionary[string,System.Collections.Generic.List[double]]]::new()
foreach ($line in [System.IO.File]::ReadLines($traces)) {
    $record = ConvertFrom-Json -InputObject $line
    if ($record.phase -ne 'sample') { continue }
    $event = $record.event
    if ($event.kind -notin @('cpu','gpu') -or $event.trace_id -eq 0) {
        continue
    }
    $frameKey = "$($record.log)|$($event.trace_id)"
    if (-not $frameModes.ContainsKey($frameKey)) { continue }
    $frame = $frameModes[$frameKey]
    if (($record.case.StartsWith('hardware_scene_') -or $record.case.StartsWith('hardware_dense_')) -and $frame.frame -le 4) {
        continue
    }
    if ($event.kind -eq 'cpu') {
        $stage = $event.stage
    } else {
        $pipelineKey = "$($record.log)|$($event.context)|$($event.pipeline)"
        $stage = if ($event.type -eq 'copy') {
            'gpu.copy'
        } elseif ($pipelineLabels.ContainsKey($pipelineKey)) {
            $pipelineLabels[$pipelineKey]
        } else {
            'gpu.unlabeled'
        }
    }
    $mode = $frame.mode
    if ($mode -eq 'gpu-dy' -and $record.case.StartsWith('hardware_dense_')) {
        if (-not $requestedAdmission.ContainsKey($frameKey)) {
            throw "Missing requested dense-scene executor: $frameKey"
        }
        $mode = if ($requestedAdmission[$frameKey] -ne 0) {
            'gpu-device-requested'
        } else { 'gpu-host-requested' }
        if ($earlyAdmission.ContainsKey($frameKey)) {
            $mode += if ($earlyAdmission[$frameKey] -ne 0) {
                '-early-device'
            } else { '-no-early-device' }
        } else { $mode += '-no-early-counter' }
    }
    if ($mode -eq 'gpu-dy' -and $record.case.StartsWith('hardware_scene_')) {
        if ($earlyAdmission.ContainsKey($frameKey)) {
            $mode = if ($earlyAdmission[$frameKey] -ne 0) {
                'gpu-device-admission'
            } else { 'gpu-host-admission' }
        } else {
            $counts = $solverCounts[$frameKey]
            if ($null -eq $counts -or $counts.Count -ne 3 -or
                $counts['solver_tasks'] -ne 0 -or
                $counts['solver_bodies'] -ne 0 -or
                $counts['constraint_descriptors'] -ne 0) {
                throw "Missing hardware scene admission counter: $frameKey"
            }
            $mode = 'gpu-no-solver-tasks'
        }
    }
    $key = "$($record.backend)|$($record.case)|$mode|$($event.kind)|$stage"
    [System.Collections.Generic.List[double]]$bucket = $null
    if (-not $stages.TryGetValue($key, [ref]$bucket)) {
        $bucket = [System.Collections.Generic.List[double]]::new()
        $stages.Add($key, $bucket)
    }
    $bucket.Add(([double]$event.duration_ns / 1000000.0))
}
$stageSummary = foreach ($item in ($stages.GetEnumerator() | Sort-Object Key)) {
    $parts = $item.Key -split '\|', 5
    $values = $item.Value.ToArray()
    [pscustomobject][ordered]@{
        backend = $parts[0]
        case = $parts[1]
        executor = $parts[2]
        timeline = $parts[3]
        stage = $parts[4]
        segments = $values.Count
        segment_p50_ms = (Percentile $values 0.50)
        segment_p95_ms = (Percentile $values 0.95)
        segment_p99_ms = (Percentile $values 0.99)
        total_segment_ms = [double](($values | Measure-Object -Sum).Sum)
    }
}
$stageSummary | ConvertTo-Json -Depth 6 |
    Set-Content -LiteralPath (Join-Path $out 'stages.json') -Encoding utf8
if ($SummarizeEvidence) {
    Write-Host "Qualification evidence summarized: $out"
} else {
    Write-Host "Hardware qualification passed. Evidence: $out"
}
Write-Host 'Process timings include device creation and shader setup; in-scene step metrics are in runs.jsonl.'
