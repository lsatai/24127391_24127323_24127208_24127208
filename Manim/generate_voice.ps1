param([switch]$Force)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voiceManifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'narration.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$voiceDir = Join-Path $PSScriptRoot 'audio'
New-Item -ItemType Directory -Force -Path $voiceDir | Out-Null
$voiceSynth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voiceSynth.SelectVoice($voiceManifest.voice)
    $voiceSynth.Rate = [int]$voiceManifest.speech_rate
    $voiceSynth.Volume = 100
    $voiceFormat = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
    foreach ($voiceChapter in $voiceManifest.chapters) {
        foreach ($voiceBeat in $voiceChapter.beats) {
            $voiceOutput = Join-Path $voiceDir ($voiceBeat.id + '.wav')
            if ((Test-Path -LiteralPath $voiceOutput) -and -not $Force) { continue }
            $voiceSynth.SetOutputToWaveFile($voiceOutput, $voiceFormat)
            $voiceSynth.Speak([string]$voiceBeat.text)
            $voiceSynth.SetOutputToNull()
        }
        Write-Output ('Narrated chapter ' + $voiceChapter.id + ' ' + $voiceChapter.scene)
    }
} finally { $voiceSynth.Dispose() }
