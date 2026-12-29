param(
    [string]$Python = $env:UHDSTUDIO_PYTHON,
    [switch]$Clean,
    [string]$WorkDir = "",
    [string]$DistDir = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
if (-not $WorkDir) { $WorkDir = "$root\build" }
if (-not $DistDir) { $DistDir = "$root\dist" }

if (-not $Python) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) { throw "Python not found. Pass -Python with a Python 3.11-3.14 interpreter that has requirements installed." }
    $Python = $cmd.Source
}

if ($Clean) {
    foreach ($dir in @("$root\build", "$root\dist", $WorkDir, $DistDir)) {
        if (Test-Path -LiteralPath $dir) { Remove-Item -Recurse -Force -LiteralPath $dir }
    }
}

$ortCheck = @'
import sys
try:
    import onnxruntime as ort
except Exception as exc:
    print(f"ERROR: onnxruntime import failed: {exc}", file=sys.stderr)
    sys.exit(2)
providers = ort.get_available_providers()
print("onnxruntime", ort.__version__, providers)
if "DmlExecutionProvider" not in providers:
    print("ERROR: onnxruntime-directml is required in the build environment (DmlExecutionProvider missing). Run: python -m pip install onnxruntime-directml", file=sys.stderr)
    sys.exit(3)
'@
& $Python -c $ortCheck
if ($LASTEXITCODE -ne 0) { throw "Build environment is missing onnxruntime-directml; install it with: & '$Python' -m pip install 'onnxruntime-directml>=1.24,<2'" }

& $Python tools\make_assets.py
if ($LASTEXITCODE -ne 0) { throw "Asset generation failed" }

Copy-Item -Force "$root\THIRD_PARTY_NOTICES.md" "$root\assets\THIRD_PARTY_NOTICES.md"
New-Item -ItemType Directory -Force -Path $WorkDir, $DistDir | Out-Null

$pyiArgs = @(
    "-m", "PyInstaller",
    "--noconfirm", "--clean",
    "--onedir", "--windowed",
    "--name", "UHDStudio",
    "--icon", "$root\assets\app.ico",
    "--version-file", "$root\tools\version_info.txt",
    "--paths", "$root\src",
    "--workpath", $WorkDir,
    "--distpath", $DistDir,
    "--specpath", $WorkDir,
    "--add-data", "$root\assets;assets",
    "--add-data", "$root\src\uhd_studio\ai_payload;kandinsky_payload",
    "--collect-all", "customtkinter",
    "--collect-all", "tkinterdnd2",
    "--collect-all", "onnxruntime",
    "--hidden-import", "PIL._tkinter_finder",
    "--exclude-module", "matplotlib",
    "--exclude-module", "scipy",
    "--exclude-module", "IPython",
    "$root\launcher.py"
)
& $Python @pyiArgs
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }

$dist = Join-Path $DistDir "UHDStudio"
if (-not (Test-Path "$dist\UHDStudio.exe")) { throw "Build finished but exe was not found" }

# The installer must work on a clean machine: verify the DirectML ONNX Runtime
# payload actually made it into the frozen bundle, not just the build Python.
$ortDll = Get-ChildItem -LiteralPath $dist -Recurse -File -Filter "onnxruntime.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $ortDll) { throw "Frozen build is missing onnxruntime.dll; check onnxruntime-directml collection." }
$ortCapi = $ortDll.DirectoryName
foreach ($name in @("onnxruntime.dll", "DirectML.dll", "onnxruntime_providers_shared.dll", "onnxruntime_pybind11_state.pyd")) {
    $candidate = Join-Path $ortCapi $name
    if (-not (Test-Path -LiteralPath $candidate)) {
        throw "Frozen build is missing onnxruntime component: $candidate"
    }
}
Write-Host "Verified DirectML ONNX Runtime payload: $ortCapi"

Copy-Item -Force "$root\README.md" "$dist\README.md"
Copy-Item -Force "$root\THIRD_PARTY_NOTICES.md" "$dist\THIRD_PARTY_NOTICES.md"
Copy-Item -Force "$root\LICENSE" "$dist\LICENSE.txt"
if (Test-Path "$root\docs") {
    Copy-Item -Recurse -Force "$root\docs" "$dist\docs"
}
& $Python "$root\tools\package_source.py"
if ($LASTEXITCODE -ne 0) { throw "Source packaging failed" }
Write-Host "Build complete: $dist\UHDStudio.exe"
Write-Host "Source archive: $root\release\UHDStudio-<version>-Source.zip"