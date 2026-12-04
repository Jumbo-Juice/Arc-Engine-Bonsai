# Start a llama-server (clean PATH, as Unsloth Studio starts it), send one greedy request, report, stop.
# A random token guards the test server; it lives only in this process.
#   .\serve-test.ps1 -Exe <llama-server.exe> -Label name [-Extra '-np 1'] [-Knobs 'A=1;B=2'] [-Port 8398]
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [Parameter(Mandatory = $true)][string]$Label,
    [string]$Extra = '',
    [string]$Knobs = '',
    [int]$Port = 8398,
    [int]$NPredict = 128
)
$root = $PSScriptRoot
$m    = 'C:\llm-laptop\models\bonsai25'
$tok  = -join ((48..57) + (97..122) | Get-Random -Count 32 | ForEach-Object { [char]$_ })
$args = @('-m', "$m\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", '--mmproj', "$m\Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf",
          '-ngl', '99', '-c', '8192', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '--host', '127.0.0.1',
          '--port', "$Port", '--api-key', $tok) + ($Extra -split ' ' | Where-Object { $_ })
$saved = @{}
foreach ($kv in ($Knobs -split ';' | Where-Object { $_ })) {
    $k, $v = $kv -split '=', 2; $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $v)
}
$oldPath = $env:PATH; $env:PATH = 'C:\Windows\system32;C:\Windows;C:\Windows\System32\Wbem'
$err = "$root\logs\$Label.serve.err.log"
$p = Start-Process $Exe -ArgumentList $args -RedirectStandardError $err -RedirectStandardOutput "$root\logs\$Label.serve.out.log" -PassThru -WindowStyle Hidden
$env:PATH = $oldPath
foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
$t0 = Get-Date; $ok = $false
foreach ($i in 1..120) { Start-Sleep -Seconds 1; if ($p.HasExited) { break }; if (Select-String -Path $err -Pattern 'listening on' -Quiet) { $ok = $true; break } }
$load = ((Get-Date) - $t0).TotalSeconds
$res = "${Label}: load {0:N0} s" -f $load
if ($ok) {
    $prompt = (Get-Content "$root\prompt.txt" -Raw)
    $body = @{ prompt = $prompt; n_predict = $NPredict; temperature = 0; seed = 42 } | ConvertTo-Json
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/completion" -Method Post -Body $body -ContentType 'application/json' -Headers @{ Authorization = "Bearer $tok" } -TimeoutSec 600
        $res += " | prompt {0:N1} t/s ({1} tok) | decode {2:N2} t/s ({3} tok)" -f $r.timings.prompt_per_second, $r.timings.prompt_n, $r.timings.predicted_per_second, $r.timings.predicted_n
        Set-Content "$root\out\$Label.serve.txt" $r.content -NoNewline
    } catch { $res += " | REQUEST FAILED: $($_.Exception.Message)" }
} else { $res += " | NOT READY (exited: $($p.HasExited))" }
$res
Select-String -Path $err -Pattern 'Level Zero backend|OUT_OF|SYCL error|failed' | Select-Object -First 3 | ForEach-Object { '  ' + $_.Line }
if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
