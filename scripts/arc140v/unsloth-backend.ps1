# Swap which llama.cpp build Unsloth Studio uses.
#   .\unsloth-backend.ps1 sycl2026 -> Arc Engine Bonsai build, oneAPI 2026.0 runtime (Arc 140V), for Ternary Bonsai PTQ1_0
#   .\unsloth-backend.ps1 sycl     -> PrismML fork with SYCL, oneAPI 2025.1 runtime (previous build)
#   .\unsloth-backend.ps1 stock    -> Unsloth's own build (~/.unsloth/llama.cpp)
#   .\unsloth-backend.ps1 status   -> show what is set
# Restart Unsloth Studio after switching; it reads the variables at startup and passes them to llama-server.

param([Parameter(Mandatory = $true)][ValidateSet('sycl2026', 'sycl', 'stock', 'status')][string]$Choice)

$sycl2026 = Join-Path $env:USERPROFILE '.unsloth\llama.cpp-prism-sycl2026'
$sycl     = Join-Path $env:USERPROFILE '.unsloth\llama.cpp-prism-sycl'
$stock    = Join-Path $env:USERPROFILE '.unsloth\llama.cpp'
$var      = 'UNSLOTH_LLAMA_CPP_PATH'

# Set only while sycl2026 is active. Studio starts Bonsai with --fit on, 4 slots, f16 KV and the vision projector,
# while its own backend holds ~450 MB of the 8 GB GPU budget. Without these, --fit leaves layers on the CPU
# (1.8-7 t/s) or the first prompt fails with UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY.
$tuning = [ordered]@{
    GGML_SYCL_DISABLE_XMX = '1'    # 28-byte PTQ1_0 layout: ~1 GB smaller on the GPU, same output, decode as fast
    GGML_SYCL_ENABLE_VMM  = '0'    # no VMM pool growth at the first prompt (the OOM above)
    LLAMA_ARG_FIT_TARGET  = '256'  # --fit margin in MiB (llama.cpp default 1024): keeps all 65 layers on the GPU
}

function Set-Tuning([bool]$on) {
    foreach ($k in $tuning.Keys) {
        [Environment]::SetEnvironmentVariable($k, $(if ($on) { $tuning[$k] } else { $null }), 'User')
    }
    if ($on) { Write-Host ("Set " + (($tuning.Keys | ForEach-Object { "$_=$($tuning[$_])" }) -join ', ')) }
    else     { Write-Host ("Cleared " + ($tuning.Keys -join ', ')) }
}

function Set-Backend([string]$dir) {
    $exe = Join-Path $dir 'build\bin\Release\llama-server.exe'
    if (-not (Test-Path $exe)) { throw "Missing $exe" }
    [Environment]::SetEnvironmentVariable($var, $dir, 'User')
    Write-Host "Set $var = $dir. Restart Unsloth Studio."
}

switch ($Choice) {
    'sycl2026' {
        # the oneAPI 2026 runtime must sit next to the server: Studio starts it without oneapi-vars on PATH
        if (-not (Test-Path (Join-Path $sycl2026 'build\bin\Release\sycl9.dll'))) {
            throw "Missing the oneAPI 2026 runtime (sycl9.dll) in $sycl2026\build\bin\Release"
        }
        Set-Backend $sycl2026
        Set-Tuning $true
    }
    'sycl' {
        Set-Backend $sycl
        Set-Tuning $false
    }
    'stock' {
        [Environment]::SetEnvironmentVariable($var, $null, 'User')
        Set-Tuning $false
        Write-Host "Cleared $var; Studio will use $stock. Restart Unsloth Studio."
    }
    'status' {
        $cur = [Environment]::GetEnvironmentVariable($var, 'User')
        $name = switch ($cur) {
            $sycl2026 { 'sycl2026 (oneAPI 2026.0)' }
            $sycl     { 'sycl (oneAPI 2025.1)' }
            default   { if ($cur) { 'custom' } else { 'stock' } }
        }
        if ($cur) { Write-Host "Active: $name -> $cur" } else { Write-Host "Active: stock ($stock)" }
        foreach ($d in @($sycl2026, $sycl, $stock)) {
            $exe = Join-Path $d 'build\bin\Release\llama-server.exe'
            Write-Host ("  {0,-60} {1}" -f $exe, $(if (Test-Path $exe) { 'present' } else { 'missing' }))
        }
        foreach ($k in $tuning.Keys) {
            $v = [Environment]::GetEnvironmentVariable($k, 'User')
            Write-Host ("  {0,-24} {1}" -f $k, $(if ($v) { $v } else { '(unset)' }))
        }
    }
}
