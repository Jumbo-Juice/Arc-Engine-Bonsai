# VTune GPU profile of one llama-bench configuration.
#   .\vtune.ps1 -Bin <dir> -Label name [-Knobs 'A=1'] [-Mode decode|prompt] [-Analysis gpu-offload|gpu-hotspots]
param(
    [Parameter(Mandatory = $true)][string]$Bin,
    [Parameter(Mandatory = $true)][string]$Label,
    [string]$Knobs = '',
    [ValidateSet('decode', 'prompt')][string]$Mode = 'decode',
    [string]$Analysis = 'gpu-offload'
)
$root  = $PSScriptRoot
$model = 'C:\llm-laptop\models\bonsai25\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf'
$vt    = 'C:\Program Files (x86)\Intel\oneAPI\vtune\2026.0\bin64\vtune.exe'
$rd    = "$root\vtune\$Label-$Mode-$Analysis"
New-Item -ItemType Directory -Force "$root\vtune", "$root\logs" | Out-Null
if (Test-Path $rd) { Remove-Item -Recurse -Force $rd }
$bench = if ($Mode -eq 'decode') { '-p 0 -n 64 -r 1' } else { '-p 512 -n 0 -r 1' }
$sets  = ($Knobs -split ';' | Where-Object { $_ } | ForEach-Object { "set `"$_`"" }) -join "`r`n"
$cmd = @"
@echo off
call "C:\Program Files (x86)\Intel\oneAPI\2026.0\oneapi-vars.bat" >nul 2>&1
$sets
"$vt" -collect $Analysis -result-dir "$rd" -- "$Bin\llama-bench.exe" -m "$model" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 $bench
"$vt" -report hotspots -result-dir "$rd" -group-by computing-task -format csv -csv-delimiter comma -report-output "$rd.tasks.csv"
"@
$tmp = "$root\logs\$Label-$Mode.vtune.cmd"
Set-Content -Path $tmp -Value $cmd -Encoding ascii
cmd /c "`"$tmp`" > `"$root\logs\$Label-$Mode.vtune.log`" 2>&1"
"result: $rd ; tasks: $rd.tasks.csv"
