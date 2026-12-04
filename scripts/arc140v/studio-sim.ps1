# Start llama-server the way Unsloth Studio does (same flags as its Bonsai launch on 2026-12-02), clean PATH,
# random token for this run only; send one chat request; report timings; stop.
#   .\studio-sim.ps1 -Label name [-Exe <llama-server.exe>] [-Extra '...'] [-Port 8399]
param(
    [Parameter(Mandatory = $true)][string]$Label,
    [string]$Exe = "$env:USERPROFILE\.unsloth\llama.cpp-prism-sycl2026\build\bin\Release\llama-server.exe",
    [string]$Extra = '',
    [int]$Port = 8399,
    [int]$MaxTokens = 128
)
$root = $PSScriptRoot
$m    = 'C:\llm-laptop\models\bonsai25'
$tok  = -join ((48..57) + (97..122) | Get-Random -Count 32 | ForEach-Object { [char]$_ })
$argv = @('-m', "$m\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", '--port', "$Port", '--host', '127.0.0.1',
          '--parallel', '4', '--flash-attn', 'on', '--no-context-shift', '-c', '8192',
          '--video-fps', '1', '--video-timestamp-interval', '2000', '--alias', 'prism-ml/Ternary-Bonsai-2.5-27B-GGUF',
          '--fit', 'on', '--metrics', '--kv-unified', '--jinja', '--verbosity', '4', '--spec-type', 'none',
          '--reasoning', 'off', '--mmproj', "$m\Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf",
          '--api-key', $tok) + ($Extra -split ' ' | Where-Object { $_ })
$oldPath = $env:PATH; $env:PATH = 'C:\Windows\system32;C:\Windows;C:\Windows\System32\Wbem'
$err = "$root\logs\$Label.studio.err.log"
$p = Start-Process $Exe -ArgumentList $argv -RedirectStandardError $err -RedirectStandardOutput "$root\logs\$Label.studio.out.log" -PassThru -WindowStyle Hidden
$env:PATH = $oldPath
$t0 = Get-Date; $ok = $false
foreach ($i in 1..180) { Start-Sleep -Seconds 1; if ($p.HasExited) { break }; if (Select-String -Path $err -Pattern 'listening on' -Quiet) { $ok = $true; break } }
$res = "${Label}: load {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds
if ($ok) {
    $body = @{ model = 'x'; max_tokens = $MaxTokens; temperature = 0; seed = 42
               messages = @(@{ role = 'user'; content = 'Explain in a few paragraphs how a CPU cache works, for a first-year computer science student.' }) } | ConvertTo-Json -Depth 5
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -Body $body -ContentType 'application/json' -Headers @{ Authorization = "Bearer $tok" } -TimeoutSec 900
        $res += " | prompt {0:N1} t/s ({1} tok) | decode {2:N2} t/s ({3} tok)" -f $r.timings.prompt_per_second, $r.timings.prompt_n, $r.timings.predicted_per_second, $r.timings.predicted_n
        Set-Content "$root\out\$Label.studio.txt" $r.choices[0].message.content -NoNewline
    } catch { $res += " | REQUEST FAILED: $($_.Exception.Message)" }
} else { $res += " | NOT READY (exited: $($p.HasExited))" }
$res
Select-String -Path $err -Pattern 'Level Zero backend|OUT_OF|SYCL error|failed|fit|offloaded|CtxSize|n_ctx ' | Select-Object -First 8 | ForEach-Object { '  ' + $_.Line.Trim() }
if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
