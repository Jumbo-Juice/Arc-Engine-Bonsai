# Package a SYCL llama.cpp build for Unsloth Studio: <Dest>\build\bin\Release\ gets the build's binaries plus the
# oneAPI 2026.0 runtime DLLs (resolved through the 2026.0\bin symlinks, debug variants skipped).
#   .\package-studio.ps1 -Build C:\llm-laptop\prism-b12220\build-sycl2026-aot\bin -Dest $env:USERPROFILE\.unsloth\llama.cpp-prism-sycl2026
param(
    [Parameter(Mandatory = $true)][string]$Build,
    [Parameter(Mandatory = $true)][string]$Dest,
    [string]$OneApiBin = 'C:\Program Files (x86)\Intel\oneAPI\2026.0\bin',
    [string[]]$Runtime = @()
)
$out = Join-Path $Dest 'build\bin\Release'
New-Item -ItemType Directory -Force $out | Out-Null
Copy-Item (Join-Path $Build '*') $out -Force
foreach ($name in $Runtime) {
    $item = Get-Item (Join-Path $OneApiBin $name)
    $src  = if ($item.LinkType -eq 'SymbolicLink') { [IO.Path]::GetFullPath((Join-Path $OneApiBin $item.Target)) } else { $item.FullName }
    Copy-Item $src (Join-Path $out $name) -Force
}
$files = Get-ChildItem $out -File
"{0}: {1} files, {2:N0} MB" -f $out, $files.Count, (($files | Measure-Object Length -Sum).Sum / 1MB)
