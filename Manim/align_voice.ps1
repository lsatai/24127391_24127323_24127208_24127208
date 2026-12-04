param([string]$OnlyBeat = '')
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$alignerSource=@"
using System;
using System.Collections.Generic;
using System.Speech.Synthesis;
using System.Speech.AudioFormat;
public class DropoutWordTiming {
 public int Start; public int Length; public double Seconds; public string Text;
}
public class DropoutVoiceAligner {
 public static List<DropoutWordTiming> Run(string voice,int rate,string text,string wav,int hz) {
  var result=new List<DropoutWordTiming>();
  using(var synth=new SpeechSynthesizer()) {
   synth.SelectVoice(voice); synth.Rate=rate; synth.Volume=100;
   synth.SpeakProgress += (sender,e) => result.Add(new DropoutWordTiming {Start=e.CharacterPosition,Length=e.CharacterCount,Seconds=e.AudioPosition.TotalSeconds,Text=e.Text});
   synth.SetOutputToWaveFile(wav,new SpeechAudioFormatInfo(hz,AudioBitsPerSample.Sixteen,AudioChannel.Mono));
   synth.Speak(text); synth.SetOutputToNull();
  }
  return result;
 }
}
"@
Add-Type -TypeDefinition $alignerSource -ReferencedAssemblies 'System.Speech'
$timingManifest=Get-Content (Join-Path $PSScriptRoot 'narration.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$timingTempDir=Join-Path $PSScriptRoot '..\tmp\subtitle_alignment'
New-Item -ItemType Directory -Force $timingTempDir | Out-Null
$timingBeats=@{}
foreach($timingChapter in $timingManifest.chapters) {
 foreach($timingBeat in $timingChapter.beats) {
  if($OnlyBeat -and $timingBeat.id -ne $OnlyBeat){continue}
  $timingWav=Join-Path $timingTempDir ($timingBeat.id+'.wav')
  $rawRows=[DropoutVoiceAligner]::Run($timingManifest.voice,[int]$timingManifest.speech_rate,$timingBeat.text,$timingWav,24000)
  # Zira's native PCM is 16 kHz. System.Speech reports resampled byte offsets
  # against that native rate, so request native PCM to obtain real word times.
  $nativeWav=Join-Path $timingTempDir ($timingBeat.id+'_native.wav')
  $timingRows=[DropoutVoiceAligner]::Run($timingManifest.voice,[int]$timingManifest.speech_rate,$timingBeat.text,$nativeWav,16000)
  if($timingRows.Count -ne $rawRows.Count){throw ('Word count mismatch: '+$timingBeat.id)}
  for($timingIndex=0;$timingIndex -lt $timingRows.Count;$timingIndex++) {
   if([Math]::Abs($rawRows[$timingIndex].Seconds/1.5-$timingRows[$timingIndex].Seconds) -gt 0.002){throw ('PCM timing mismatch: '+$timingBeat.id)}
  }
  $existingWav=Join-Path $PSScriptRoot ('audio\'+$timingBeat.id+'.wav')
  $existingHash=(Get-FileHash -LiteralPath $existingWav -Algorithm SHA256).Hash
  $generatedHash=(Get-FileHash -LiteralPath $timingWav -Algorithm SHA256).Hash
  if($generatedHash -ne $existingHash){throw ('Synthesized waveform mismatch for '+$timingBeat.id)}
  $timingBeats[$timingBeat.id]=@{sha256=$existingHash.ToLower();text=$timingBeat.text;words=@($timingRows)}
  Write-Output ('Aligned '+$timingBeat.id+' ('+$timingRows.Count+' words), waveform identical')
 }
}
$result=@{voice=$timingManifest.voice;speech_rate=$timingManifest.speech_rate;timing_pcm_rate=16000;waveform_pcm_rate=24000;method='Native 16 kHz System.Speech word boundaries; 24 kHz waveform identity and resampling-offset verification';beats=$timingBeats}
$target=if($OnlyBeat){Join-Path $timingTempDir ($OnlyBeat+'.json')}else{Join-Path $PSScriptRoot 'audio\word_timings.json'}
$result | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $target -Encoding UTF8
Write-Output $target
