$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "TestRunner.ResourceTrend.ps1")

function New-Sample {
    param(
        [double]$ElapsedSeconds,
        [double]$PrivateMB,
        [int]$Handles = 100,
        [int]$Threads = 10
    )

    return [pscustomobject]@{
        ElapsedSeconds = $ElapsedSeconds
        PrivateMB = $PrivateMB
        Handles = $Handles
        GdiObjects = 10
        UserObjects = 10
        Threads = $Threads
        Responding = $true
    }
}

function Assert-Condition {
    param(
        [bool]$Condition,
        [string]$Message
    )

    if (-not $Condition) {
        throw $Message
    }
}

$oneTimeExpansion = @(
    for ($index = 0; $index -lt 40; $index++) {
        $privateMB = 1000
        if ($index -ge 20) {
            $privateMB += 200
        }
        New-Sample ($index * 30) $privateMB
    }
)
$expansionTrend = Get-ResourceTrend $oneTimeExpansion
Assert-Condition (-not $expansionTrend.PrivateLeak) `
    "A one-time Server GC-style expansion must not be classified as a leak."
Assert-Condition $expansionTrend.HasExpansion `
    "The expansion test must identify the large Private Bytes step."

$monotonicLeak = @(
    for ($index = 0; $index -lt 40; $index++) {
        New-Sample ($index * 30) (1000 + ($index * 2.75))
    }
)
$leakTrend = Get-ResourceTrend $monotonicLeak
Assert-Condition $leakTrend.PrivateLeak `
    "A sustained 330 MB/hour Private Bytes trend must fail."
Assert-Condition $leakTrend.MedianRateLeak `
    "A monotonic leak must be found by the median interval rate."

$expansionThenLeak = @(
    for ($index = 0; $index -lt 50; $index++) {
        $privateMB = 1000
        if ($index -ge 20) {
            $privateMB += 200 + (($index - 20) * 3)
        }
        New-Sample ($index * 30) $privateMB
    }
)
$postExpansionTrend = Get-ResourceTrend $expansionThenLeak
Assert-Condition $postExpansionTrend.PrivateLeak `
    "Growth that continues after a heap expansion must fail."
Assert-Condition $postExpansionTrend.PostExpansionLeak `
    "Post-expansion retained growth must be reported explicitly."

$stableSawtooth = @(
    for ($index = 0; $index -lt 80; $index++) {
        $phase = $index % 4
        $privateMB = 7000 + @(0, 9000, 24000, 4000)[$phase]
        New-Sample ($index * 30) $privateMB
    }
)
$stableSawtoothTrend = Get-ResourceTrend $stableSawtooth
Assert-Condition $stableSawtoothTrend.CyclicExpansion `
    "Repeated capture expansion and collection must be classified as cyclic."
Assert-Condition (-not $stableSawtoothTrend.PrivateLeak) `
    "A stable repeated-capture sawtooth must not depend on its final peak."

# A short physical qualification samples every 30 seconds while capture cycles
# every 14 seconds. The two rates alias, so each half can observe a different
# phase and produce an enormous extrapolated trough rate even when the first
# and last retained values are flat. A sub-ten-minute sample is useful for
# emergency growth and UI-object guards, but is not enough to diagnose a slow
# retained-memory leak.
$shortAliasedSawtooth = @(
    2679.4, 9694.3, 10554.2, 8287.8, 13390.8, 8758.6,
    10367.8, 13592.0, 8254.4, 11755.8, 12170.9, 9295.1,
    12403.4, 11160.2, 11433.5, 10893.6, 11589.4
)
$shortAliasedSamples = @(
    for ($index = 0; $index -lt $shortAliasedSawtooth.Count; $index++) {
        New-Sample ($index * 30) $shortAliasedSawtooth[$index]
    }
)
$shortAliasedTrend = Get-ResourceTrend $shortAliasedSamples
Assert-Condition $shortAliasedTrend.CyclicExpansion `
    "The short qualification fixture must exercise the cyclic path."
Assert-Condition (-not $shortAliasedTrend.PrivateLeak) `
    "A short phase-aliased sawtooth must not be extrapolated into a leak."

$halfHourAliasedSamples = @(
    for ($index = 0; $index -lt 61; $index++) {
        $phase = $index % 7
        $privateMB = 8000 + @(0, 3500, 7000, 2200, 5000, 1400, 6000)[$phase]
        if ($index -ge 31) {
            $privateMB += 600
        }
        New-Sample ($index * 30) $privateMB
    }
)
$halfHourAliasedTrend = Get-ResourceTrend $halfHourAliasedSamples
Assert-Condition $halfHourAliasedTrend.CyclicExpansion `
    "The half-hour fixture must exercise the cyclic path."
Assert-Condition (-not $halfHourAliasedTrend.PrivateLeak) `
    "A half-hour cyclic phase offset is not long enough for a leak verdict."

$shutdownRace = @(
    New-Sample 0 1000 1000 100
    New-Sample 30 1100 1010 101
    New-Sample 60 1050 1020 100
    New-Sample 90 700 600 40
)
$shutdownRaceTrend = Get-ResourceTrend $shutdownRace -WarmupSeconds 0
Assert-Condition ($shutdownRaceTrend.ExcludedShutdownSamples -eq 1) `
    "A half-disposed shutdown sample must be excluded explicitly."
Assert-Condition ($shutdownRaceTrend.Last.Handles -eq 1020) `
    "The last operational sample must remain the resource-trend endpoint."

$leakingSawtooth = @(
    for ($index = 0; $index -lt 80; $index++) {
        $phase = $index % 4
        $baseline = 7000 + ($index * 4)
        $privateMB = $baseline + @(0, 9000, 24000, 4000)[$phase]
        New-Sample ($index * 30) $privateMB
    }
)
$leakingSawtoothTrend = Get-ResourceTrend $leakingSawtooth `
    -MinimumCyclicWindowSeconds 600
Assert-Condition $leakingSawtoothTrend.CyclicExpansion `
    "The leaking sawtooth fixture must exercise the cyclic path."
Assert-Condition $leakingSawtoothTrend.PrivateLeak `
    "A rising retained trough under a cyclic workload must fail."
Assert-Condition $leakingSawtoothTrend.CycleTroughLeak `
    "The cyclic leak must be attributed to the retained trough."

Write-Output "PASS: resource trend guard tests"
