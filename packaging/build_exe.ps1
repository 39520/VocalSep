# 打包独立 exe：产物 dist\VocalSep\VocalSep.exe（onedir，整个 dist\VocalSep 文件夹就是程序）
# 用法：powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = 'utf-8'

Write-Host "[1/3] 检查权重 ..."
$ck = Join-Path $env:USERPROFILE '.cache\torch\hub\checkpoints\955717e8-8726e21a.th'
if (-not (Test-Path $ck)) {
    Write-Warning "权重不在 $ck，打包出来的 exe 首次运行需要联网下载（约 80MB）。"
} else {
    Write-Host "      ok: $ck"
}

Write-Host "[2/3] PyInstaller 开始打包（torch 很大，10~30 分钟正常）..."
& "$root\.venv\Scripts\pyinstaller.exe" "$root\packaging\vocalsep.spec" --noconfirm --clean --log-level INFO
if ($LASTEXITCODE -ne 0) { throw "PyInstaller 失败，看日志：%TEMP%\vocalsep_build.log" }

Write-Host "[3/3] 校验产物 ..."
$dist = Join-Path $root 'dist\VocalSep'
$exe = Join-Path $dist 'VocalSep.exe'
if (-not (Test-Path $exe)) { throw "没找到 $exe" }

# 权重放到 exe 同级（app.py 会把它设成 TORCH_HOME），这样换台机器也能离线用
$inner = Join-Path $dist '_internal\torch_home'
if (Test-Path $inner) {
    Move-Item $inner (Join-Path $dist 'torch_home') -Force
    Write-Host "      权重已就位：$dist\torch_home"
}

# soxr_ext.pyd 的导入表写死 msvcp140-<hash>.dll，PyInstaller 会把它放进某个 *.libs 目录，
# 加载器找不到就报 "DLL load failed while importing soxr_ext"。补到 soxr\ 和根目录。
$sx = Join-Path $dist '_internal\soxr'
if (Test-Path $sx) {
    # soxr_ext.pyd 的导入表写死了带哈希的 msvcp140-<hash>.dll 名字；
    # PyInstaller 会把不同哈希的副本放进不同 *.libs 目录，只拷「第一个」会拷错，
    # 所以把找到的全部同名哈希 DLL 都补进 soxr\ 和根目录。
    $needs = Get-ChildItem (Join-Path $dist '_internal') -Recurse -Filter 'msvcp140-*.dll' -ErrorAction SilentlyContinue |
             Sort-Object Name -Unique
    foreach ($need in $needs) {
        Copy-Item $need.FullName $sx -Force
        Copy-Item $need.FullName (Join-Path $dist '_internal') -Force
        Write-Host "      已补 soxr 依赖：$($need.Name)"
    }
}

& $exe --version
Write-Host ""
Write-Host "完成：$exe"
Write-Host "双击 = 图形界面；命令行 = VocalSep.exe separate `"歌.mp3`""
Write-Host ""
Write-Host "注意：若目标机器装了文档加密软件（DLP），未签名 exe 从受保护目录启动时" -ForegroundColor Yellow
Write-Host "      会把部分文件读成密文（表现为模型加载失败，文件大小对不上），" -ForegroundColor Yellow
Write-Host "      导致加载模型失败。请把整个 dist\VocalSep 文件夹复制到 C 盘再运行，例如：" -ForegroundColor Yellow
Write-Host "        Copy-Item -Recurse '$dist' `"`$env:LOCALAPPDATA\VocalSep`"" -ForegroundColor Yellow
