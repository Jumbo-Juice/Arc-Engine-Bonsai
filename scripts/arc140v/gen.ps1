# Greedy, fixed-seed generation for output checks against the baseline.
#   .\gen.ps1 -Bin <dir with llama-completion.exe> -Label name [-Knobs 'A=1;B=2'] [-N 128]
# Writes out\<label>.txt (generated text only) and logs\<label>.gen.log.
param(
    [Parameter(Mandatory = $true)][string]$Bin,
    [Parameter(Mandatory = $true)][string]$Label,
    [string]$Knobs = '',
    [int]$N = 128,
    [string]$Kv = 'q8_0'
)
$root  = $PSScriptRoot
$model = 'C:\llm-laptop\models\bonsai25\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf'
New-Item -ItemType Directory -Force "$root\out", "$root\logs" | Out-Null
$sets = ($Knobs -split ';' | Where-Object { $_ } | ForEach-Object { "set `"$_`"" }) -join "`r`n"
$cmd = @"
@echo off
call "C:\Program Files (x86)\Intel\oneAPI\2026.0\oneapi-vars.bat" >nul 2>&1
$sets
"$Bin\llama-completion.exe" -m "$model" -ngl 99 -fa on -ctk $Kv -ctv $Kv -c 8192 -f "$root\prompt.txt" -n $N --seed 42 --temp 0 --top-k 1 -no-cnv --no-display-prompt
"@
$tmp = "$root\logs\$Label.gen.cmd"
Set-Content -Path $tmp -Value $cmd -Encoding ascii
cmd /c "`"$tmp`" > `"$root\out\$Label.txt`" 2> `"$root\logs\$Label.gen.log`""
Get-Content "$root\logs\$Label.gen.log" | Select-String 'eval time|prompt eval' | ForEach-Object { $_.Line.Trim() }
