# llama-bench one configuration of the Bonsai 27B PTQ1_0 run on the Arc 140V.
#   .\bench.ps1 -Bin <dir with llama-bench.exe> -Label name [-Knobs 'A=1;B=2'] [-Reps 3] [-BenchArgs '...']
# Results append to results\<label>.jsonl, stderr to logs\<label>.bench.log.
param(
    [Parameter(Mandatory = $true)][string]$Bin,
    [Parameter(Mandatory = $true)][string]$Label,
    [string]$Knobs = '',
    [int]$Reps = 3,
    [string]$BenchArgs = '-p 512 -n 128',
    [string]$Kv = 'q8_0'
)
$root  = $PSScriptRoot
$model = 'C:\llm-laptop\models\bonsai25\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf'
New-Item -ItemType Directory -Force "$root\results", "$root\logs" | Out-Null
$sets = ($Knobs -split ';' | Where-Object { $_ } | ForEach-Object { "set `"$_`"" }) -join "`r`n"
$cmd = @"
@echo off
call "C:\Program Files (x86)\Intel\oneAPI\2026.0\oneapi-vars.bat" >nul 2>&1
$sets
"$Bin\llama-bench.exe" -m "$model" -ngl 99 -lm none -fa 1 -ctk $Kv -ctv $Kv -r $Reps $BenchArgs -o jsonl
"@
$tmp = "$root\logs\$Label.bench.cmd"
Set-Content -Path $tmp -Value $cmd -Encoding ascii
cmd /c "`"$tmp`" >> `"$root\results\$Label.jsonl`" 2> `"$root\logs\$Label.bench.log`""
Get-Content "$root\results\$Label.jsonl" | ForEach-Object {
    $r = $_ | ConvertFrom-Json
    $kind = if ($r.n_gen -gt 0) { "tg$($r.n_gen)" } else { "pp$($r.n_prompt)" }
    '{0,-28} {1,-7} {2,8:N2} +- {3,5:N2} t/s  (n={4})' -f $Label, $kind, $r.avg_ts, $r.stddev_ts, $r.samples_ts.Count
}
