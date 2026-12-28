# VocalSep 一键装环境（在新电脑上从 GitHub 代码跑起来的路线）
#
# 用法（在仓库根目录）：
#   powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1 -CheckOnly   # 只检查不安装
#
# 干的事：找 Python 3.12 → 建 .venv → 装依赖（约 1.5~2 GB 下载）→ 预下模型（约 400 MB）→ 提示启动
# 全部装完后启动图形界面：
#   .\.venv\Scripts\python.exe app.py
param(
    [switch]$CheckOnly,
    [switch]$NoModels,          # 网络慢时可跳过预下模型（首次使用时程序会自己下）
    [string]$IndexUrl = 'https://pypi.tuna.tsinghua.edu.cn/simple'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = 'utf-8'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'

function Step($n, $text) { Write-Host ""; Write-Host "[$n] $text" -ForegroundColor Cyan }
function Ok($text) { Write-Host "    ok: $text" -ForegroundColor Green }
function Warn($text) { Write-Host "    ! $text" -ForegroundColor Yellow }

Write-Host "VocalSep 环境安装脚本" -ForegroundColor Cyan
Write-Host "仓库: $root"

# ---------- 1. 系统检查 ----------
Step '1/5' '检查系统'
if (-not [Environment]::Is64BitOperatingSystem) { throw "这是 32 位系统，跑不了（需要 64 位 Windows 10/11）" }
Ok ("Windows {0}，64 位" -f [Environment]::OSVersion.Version)
$vol = Get-PSDrive -Name ($root.Substring(0,1)) -ErrorAction SilentlyContinue
if ($vol) {
    $freeGB = [math]::Round($vol.Free / 1GB, 1)
    if ($freeGB -lt 6) { Warn "所在磁盘只剩 $freeGB GB，建议留 6 GB 以上（依赖 + 模型 + 输出）" } else { Ok "磁盘剩余 $freeGB GB" }
}

# ---------- 2. 找 Python 3.12 ----------
Step '2/5' '找 Python 3.12'
$py = $null
$cands = @()
if (Test-Path "$root\.venv\Scripts\python.exe") { $cands += "$root\.venv\Scripts\python.exe" }
$pyLauncher = Get-Command py -ErrorAction SilentlyContinue
if ($pyLauncher) {
    try {
        $p312 = & py -3.12 -c "import sys;print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $p312) { $cands += $p312 }
    } catch { }
}
foreach ($name in @('python', 'python3')) {
    $c = Get-Command $name -ErrorAction SilentlyContinue
    if ($c) {
        $v = & $c.Source -c "import sys;print('%d.%d'%sys.version_info[:2])" 2>$null
        if ($v -eq '3.12') { $cands += $c.Source }
    }
}
foreach ($c in $cands) {
    if (Test-Path $c) {
        $v = & $c -c "import sys;print(sys.version.split()[0])" 2>$null
        if ($v -like '3.12.*') { $py = $c; break }
    }
}
if (-not $py) {
    Warn '没找到 Python 3.12'
    Write-Host '    请先装 Python 3.12（64 位），任选一种：' -ForegroundColor Yellow
    Write-Host '      a) winget install -e --id Python.Python.3.12' -ForegroundColor Yellow
    Write-Host '      b) 官网 https://www.python.org/downloads/release/python-3129/  安装时勾 Add python.exe to PATH' -ForegroundColor Yellow
    Write-Host '      c) 华为镜像 https://mirrors.huaweicloud.com/python/3.12.9/python-3.12.9-amd64.exe' -ForegroundColor Yellow
    Write-Host '    装完重开一个 PowerShell，再跑一次本脚本。' -ForegroundColor Yellow
    exit 1
}
Ok "python: $py"
$ver = & $py -c "import sys;print(sys.version.split()[0])"
Ok "版本: $ver"

if ($CheckOnly) {
    Step '3/5' '（只检查）跳过建环境'
    Step '4/5' '（只检查）跳过装依赖'
    Step '5/5' '（只检查）跳过下模型'
    Write-Host ""
    Write-Host "检查完成。正式安装请去掉 -CheckOnly。" -ForegroundColor Green
    exit 0
}

# ---------- 3. 建虚拟环境 ----------
Step '3/5' '建虚拟环境 .venv'
if (Test-Path "$root\.venv\Scripts\python.exe") {
    Ok '已存在，跳过'
} else {
    & $py -m venv "$root\.venv"
    if ($LASTEXITCODE -ne 0) { throw '建 .venv 失败' }
    Ok '已创建'
}
$vpy = "$root\.venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip -q --index-url $IndexUrl
Ok ('pip {0}' -f (& $vpy -m pip --version).Split(' ')[1])

# ---------- 4. 装依赖 ----------
Step '4/5' '装依赖（约 1.5~2 GB，慢的话十几分钟，别关窗口）'
# torch 先钉死 2.7.1：更高的版本（2.12 等）在部分 Win10 机器上 import 直接崩 c10.dll
Write-Host '    先装 torch 2.7.1（CPU 版，约 200 MB）...'
& $vpy -m pip install "torch==2.7.1" "torchaudio==2.7.1" --index-url $IndexUrl
if ($LASTEXITCODE -ne 0) { throw 'torch 安装失败（换镜像重试：-IndexUrl https://pypi.org/simple）' }
& $vpy -m pip install -e ".[speech]" --index-url $IndexUrl
if ($LASTEXITCODE -ne 0) {
    Warn '依赖安装失败。常见原因与处理：'
    Write-Host '      - 网络断/超时：重跑本脚本，pip 会续传已完成的部分' -ForegroundColor Yellow
    Write-Host '      - torch 版本被抬到 2.12：在本机某些 Win10 上 import 会崩，锁回 2.7.1：' -ForegroundColor Yellow
    Write-Host '        .\.venv\Scripts\python.exe -m pip install "torch==2.7.1" "torchaudio==2.7.1" --index-url ' + $IndexUrl -ForegroundColor Yellow
    exit 1
}
Write-Host '    校验 torch（版本锁 2.7.1）...'
& $vpy -c "import torch;print('torch', torch.__version__)"
if ($LASTEXITCODE -ne 0) {
    Warn 'import torch 失败，按上面的命令锁 2.7.1 再试'
    exit 1
}

# ---------- 5. 预下模型 ----------
if ($NoModels) {
    Step '5/5' '跳过模型预下载（-NoModels）：首次用「分句提取」时程序会自动下'
} else {
    Step '5/5' '预下模型（Paraformer 227MB / ECAPA 89MB / 情绪 230MB，共约 550MB）'
    & $vpy -c "from vocalsep.speech import ensure_paraformer, ensure_ecapa, models_root; from vocalsep.emotion import ensure_sensevoice; m = models_root(); print('模型目录:', m); ensure_paraformer(m, log=print); ensure_ecapa(m, log=print); ensure_sensevoice(m, log=print); print('模型就绪')"
    if ($LASTEXITCODE -ne 0) {
        Warn '模型下载失败（不影响程序启动，首次使用时会自动重试；也可加 -NoModels 跳过）'
    }
}

Write-Host ""
Write-Host '装好了！启动方式：' -ForegroundColor Green
Write-Host '  图形界面：  .\.venv\Scripts\python.exe app.py' -ForegroundColor Green
Write-Host '  命令行：    .\.venv\Scripts\python.exe -m vocalsep split "歌.mp3" -o output' -ForegroundColor Green
Write-Host '  跑测试：    .\.venv\Scripts\python.exe -m pytest -q' -ForegroundColor Green
