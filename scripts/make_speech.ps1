# 用 Windows 自带 TTS 造「两个说话人、六句话」的测试语料。
# 用法：powershell -ExecutionPolicy Bypass -File scripts\make_speech.ps1 [-OutDir output\speech]
param(
    [string]$OutDir = "output\speech"
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech

$root = Split-Path -Parent $PSScriptRoot
$raw = Join-Path $root (Join-Path $OutDir 'raw')
New-Item -ItemType Directory -Force $raw | Out-Null

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo }
Write-Host "可用音色:"
$voices | ForEach-Object { "  {0}  [{1}]" -f $_.Name, $_.Culture.Name }

$zh = $voices | Where-Object { $_.Culture.Name -eq 'zh-CN' } | Select-Object -First 1
if (-not $zh) { throw "系统里没有中文 TTS 音色，装一个中文语音包再试" }
Write-Host "使用音色: $($zh.Name)"

# 六句话：A/B 交替，方便验证「切句 + 说话人分组」是否正确
$lines = @(
    @{ spk = 'A'; text = '大家好，今天我们来聊聊人声分离。' },
    @{ spk = 'B'; text = '我觉得这个功能挺实用的。' },
    @{ spk = 'A'; text = '它可以把人声和伴奏分开。' },
    @{ spk = 'B'; text = '还能把每一句话单独切出来。' },
    @{ spk = 'A'; text = '对，文件名就是这句话的内容。' },
    @{ spk = 'B'; text = '最后按说话人分到不同的文件夹。' }
)

$i = 0
foreach ($line in $lines) {
    $i++
    $file = Join-Path $raw ("{0}_{1}.wav" -f $line.spk, $i)
    $synth.SelectVoice($zh.Name)
    # B 语速慢一点；音色差异在 assemble_speech.py 里做变调（System.Speech 没有 Pitch 属性）
    if ($line.spk -eq 'B') { $synth.Rate = -3 } else { $synth.Rate = 1 }
    $synth.SetOutputToWaveFile($file)
    $synth.Speak($line.text)
    $synth.SetOutputToNull()
    Write-Host ("  {0}  {1}  {2}" -f $file, $line.spk, $line.text)
}

Write-Host ""
Write-Host "原始句子已生成到 $raw"
Write-Host "接着跑：.venv\Scripts\python.exe scripts\assemble_speech.py"
