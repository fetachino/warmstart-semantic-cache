# Windows PowerShell: synthesize narration segments with the installed
# system voice. Segments are defined in demo/narration.json as
# [{ "id": "...", "text": "..." }]; each becomes demo/narration/<id>.wav.
param([string]$Manifest = "demo/narration.json", [string]$OutDir = "demo/narration")

Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try { $synth.SelectVoice("Microsoft David Desktop") } catch { }
if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Path $OutDir | Out-Null }

$items = Get-Content $Manifest -Raw | ConvertFrom-Json
foreach ($item in $items) {
    $path = Join-Path $OutDir ($item.id + ".wav")
    $format = New-Object System.Speech.Synthesis.SynthesisWaveFormat 22050, 16, 1
    $prompt = New-Object System.Speech.Synthesis.PromptBuilder
    $prompt.AppendSpeechText($item.text)
    $agent = New-Object System.Speech.Synthesis.SpeechSynthesizer
    try { $agent.SelectVoice("Microsoft David Desktop") } catch { }
    $agent.Rate = 0
    $agent.SetOutputToWaveFile($path)
    $agent.Speak($prompt) | Out-Null
    $agent.Dispose()
    Write-Output "wrote $path"
}
$synth.Dispose()
