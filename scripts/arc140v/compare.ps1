# Compare a run's greedy output with the baseline: identical, or where the first difference is.
#   .\compare.ps1 -Label name [-Ref base]
param([Parameter(Mandatory = $true)][string]$Label, [string]$Ref = 'base')
$a = Get-Content "$PSScriptRoot\out\$Ref.txt" -Raw
$b = Get-Content "$PSScriptRoot\out\$Label.txt" -Raw
if ($a -ceq $b) { "${Label}: IDENTICAL to $Ref ($($a.Length) chars)"; return }
$n = [Math]::Min($a.Length, $b.Length); $i = 0
while ($i -lt $n -and $a[$i] -ceq $b[$i]) { $i++ }
$ctx = { param($s) $s.Substring($i, [Math]::Min(60, $s.Length - $i)) -replace "`r?`n", ' / ' }
"${Label}: DIFFERS from $Ref at char $i of $($a.Length) (common prefix $([int](100 * $i / [Math]::Max(1, $a.Length)))%)"
"  ${Ref}: ...$(& $ctx $a)"
"  ${Label}: ...$(& $ctx $b)"
