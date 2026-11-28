[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv/Scripts/python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Create the project .venv before building the agent."
}

& $python -m pip show pyinstaller *> $null
if ($LASTEXITCODE -ne 0) {
    & $python -m pip install "pyinstaller>=6.19,<7"
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller installation failed." }
}

$build = Join-Path $root "artifacts/agent_build"
$dist = Join-Path $root "dist"
$staging = Join-Path $build ("stage-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $build | Out-Null
$options = @(
    "--onefile", "--console", "--noupx",
    "--name", "StegaLightAgent",
    "--specpath", $build,
    "--hidden-import", "pystray._win32"
)
foreach ($module in @("torch", "torchvision", "scipy", "cv2", "fastapi", "uvicorn",
                      "steganet_ml", "core_crypto_ecc", "decoder_api", "cinema_engine", "tkinter")) {
    $options += @("--exclude-module", $module)
}
$makespec = Join-Path $root ".venv/Scripts/pyi-makespec.exe"
& $makespec @options (Join-Path $root "run_desktop_agent.py")
if ($LASTEXITCODE -ne 0) { throw "Could not generate the agent spec." }
$spec = Join-Path $build "StegaLightAgent.spec"
# PyInstaller 6.22 double-quotes this option when passed to its CLI.
$template = Get-Content -LiteralPath $spec -Raw
$template = $template -replace '(?m)^([ \t]*)hide_console=None,', '$1hide_console="hide-early",'
if ($template -notmatch 'hide_console=') {
    $template = $template -replace '(?m)^([ \t]*)console=True,', ('$1console=True,' + [Environment]::NewLine + '$1hide_console="hide-early",')
}
if ($template -notmatch 'hide_console="hide-early",') { throw "Could not set the bootloader console policy." }
Set-Content -LiteralPath $spec -Value $template -Encoding utf8
& $python -m PyInstaller --noconfirm --distpath $staging --workpath $build $spec
if ($LASTEXITCODE -ne 0) { throw "StegaLight agent build failed." }

$staged = Join-Path $staging "StegaLightAgent.exe"
New-Item -ItemType Directory -Force -Path $dist | Out-Null
[IO.File]::Copy($staged, (Join-Path $dist "StegaLightAgent.exe"), $true)
Remove-Item -LiteralPath $staged -ErrorAction SilentlyContinue
if (-not (Test-Path -LiteralPath $staged)) {
    Remove-Item -LiteralPath $staging -ErrorAction SilentlyContinue
}
$exe = Get-Item -LiteralPath (Join-Path $dist "StegaLightAgent.exe")
Write-Output ("{0} ({1:N2} MB)" -f $exe.FullName, ($exe.Length / 1e6))
