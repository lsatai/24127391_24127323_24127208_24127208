param(
    [ValidateSet('preview', 'final')]
    [string]$Mode = 'preview',
    [int]$Workers = 2,
    [switch]$OpenVideo
)
$ErrorActionPreference = 'Stop'
$filmPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $filmPython)) {
    throw 'Run python -m uv sync --project Manim --locked first.'
}
$filmTex = Join-Path $env:LOCALAPPDATA 'Programs\MiKTeX\miktex\bin\x64'
if (Test-Path -LiteralPath $filmTex) { $env:PATH = $filmTex + ';' + $env:PATH }
$filmFirstAudio = Join-Path $PSScriptRoot 'audio\01a.wav'
if (-not (Test-Path -LiteralPath $filmFirstAudio)) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'generate_voice.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'Narration generation failed.' }
}
$filmQuality = if ($Mode -eq 'final') { 'h' } else { 'l' }
& $filmPython (Join-Path $PSScriptRoot 'build_video.py') --quality $filmQuality --workers $Workers
if ($LASTEXITCODE -ne 0) { throw 'Video build failed. Inspect Manim\build_logs.' }
if ($OpenVideo) {
    $filmSuffix = if ($Mode -eq 'final') { '1080p' } else { 'preview' }
    Invoke-Item -LiteralPath (Join-Path $PSScriptRoot ('output\Dropout_Explained_' + $filmSuffix + '.mp4'))
}
