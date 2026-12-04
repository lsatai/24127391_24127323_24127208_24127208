param(
    [string]$SceneFile = 'check_setup.py',
    [string]$Scene = 'SetupCheck',
    [ValidateSet('l', 'm', 'h', 'p', 'k')]
    [string]$Quality = 'l',
    [switch]$Preview
)

$ErrorActionPreference = 'Stop'
$manimPythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $manimPythonPath)) {
    throw 'Missing environment. Run: python -m uv sync --project Manim'
}

# A newly installed MiKTeX may not appear in the current terminal PATH yet.
$manimTexBin = Join-Path $env:LOCALAPPDATA 'Programs\MiKTeX\miktex\bin\x64'
if (Test-Path -LiteralPath $manimTexBin) {
    $env:PATH = $manimTexBin + ';' + $env:PATH
}

Push-Location -LiteralPath $PSScriptRoot
try {
    $manimRenderArgs = @('-m', 'manim', ('-q' + $Quality))
    if ($Preview) { $manimRenderArgs += '-p' }
    $manimRenderArgs += @($SceneFile, $Scene)
    & $manimPythonPath @manimRenderArgs
    if ($LASTEXITCODE -ne 0) { throw ('Manim render failed: ' + $LASTEXITCODE) }
} finally {
    Pop-Location
}
