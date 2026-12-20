param(
    [string]$Version = "1.4.2-beta.1",
    [string]$OutputDirectory = (Join-Path $PSScriptRoot "nuitka-build")
)

$ErrorActionPreference = "Stop"

if ($Version -notmatch '^(?<major>\d+)\.(?<minor>\d+)\.(?<patch>\d+)(?:-[0-9A-Za-z.-]+)?$') {
    throw "Invalid release version: $Version"
}
$fileVersion = "$($Matches.major).$($Matches.minor).$($Matches.patch).0"

$projectRoot = $PSScriptRoot
$repositoryRoot = (Resolve-Path (Join-Path $projectRoot "..\..")).Path
$python = Join-Path $repositoryRoot ".venv\Scripts\python.exe"
$outputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)

if (-not (Test-Path -LiteralPath $python)) {
    throw "Build Python environment not found: $python"
}

$arguments = @(
    "-m", "nuitka",
    "--onefile",
    "--zig",
    "--target-arch=x86_64",
    "--assume-yes-for-downloads",
    "--windows-console-mode=disable",
    "--windows-file-version=$fileVersion",
    "--windows-product-version=$fileVersion",
    "--product-name=VOX-DCS $Version",
    "--output-dir=$outputDirectory",
    "--output-filename=VOX-DCS-Beta.exe",
    "--enable-plugin=tk-inter",
    "--include-data-dir=$(Join-Path $projectRoot 'Wheel_Menu')=Wheel_Menu",
    "--include-data-file=$(Join-Path $projectRoot 'core\custom_commands.json')=core/custom_commands.json",
    "--include-data-file=$(Join-Path $projectRoot 'core\vocabulary.json')=core\vocabulary.json",
    "--include-package=whisper",
    "--include-package-data=whisper",
    "--include-package=faster_whisper",
    "--include-package-data=faster_whisper",
    "--include-package=ctranslate2",
    "--include-package-data=ctranslate2",
    "--include-package=av",
    "--include-package-data=av",
    "--include-package=sherpa_onnx",
    "--include-package=sentencepiece",
    "--include-package=scipy",
    "--include-package-data=customtkinter",
    "--include-package-data=_sounddevice_data",
    "--include-module=_sounddevice",
    (Join-Path $projectRoot "core\main.py")
)

& $python -c "import faster_whisper, ctranslate2, sherpa_onnx, sentencepiece, huggingface_hub" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "ASR build dependencies are missing. Install requirements-faster-whisper.txt and requirements-sherpa-onnx.txt in $python."
}

$zigCache = Join-Path $outputDirectory ("zig-cache-" + [guid]::NewGuid().ToString("N"))
$previousZigGlobalCache = $env:ZIG_GLOBAL_CACHE_DIR
$previousZigLocalCache = $env:ZIG_LOCAL_CACHE_DIR
$previousLdFlags = $env:LDFLAGS
New-Item -ItemType Directory -Path $zigCache -Force | Out-Null
try {
    $env:ZIG_GLOBAL_CACHE_DIR = Join-Path $zigCache "global"
    $env:ZIG_LOCAL_CACHE_DIR = Join-Path $zigCache "local"
    $env:LDFLAGS = "$previousLdFlags -march=x86_64".Trim()
    & $python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Nuitka beta build failed with exit code $LASTEXITCODE."
    }
} finally {
    $env:ZIG_GLOBAL_CACHE_DIR = $previousZigGlobalCache
    $env:ZIG_LOCAL_CACHE_DIR = $previousZigLocalCache
    $env:LDFLAGS = $previousLdFlags
    Remove-Item -LiteralPath $zigCache -Recurse -Force
}

$verifyEmbeddedData = @'
import mmap
import sys
from pathlib import Path

root = Path(sys.argv[1])
checks = (
    (root / "main.build" / "blobs" / "__constant.bin", root / "main.dist" / "main.dll"),
    (root / "main.onefile-build" / "blobs" / "__payload.bin", root / "VOX-DCS-Beta.exe"),
)
for source, target in checks:
    data = source.read_bytes()
    with target.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
        if image.find(data) < 0:
            raise SystemExit(f"Build verification failed: {target} contains stale embedded data from {source}.")
    print(f"Verified embedded data: {target}")
'@
$verifyEmbeddedData | & $python - $outputDirectory
if ($LASTEXITCODE -ne 0) {
    throw "Nuitka beta build verification failed."
}

$exceptionsTemplate = Join-Path $projectRoot "core\voice_exceptions.json"
$exceptionsOutput = Join-Path $outputDirectory "voice_exceptions.json"
if (-not (Test-Path -LiteralPath $exceptionsTemplate)) {
    throw "Voice exceptions template not found: $exceptionsTemplate"
}
if (-not (Test-Path -LiteralPath $exceptionsOutput)) {
    Copy-Item -LiteralPath $exceptionsTemplate -Destination $exceptionsOutput
} else {
    Write-Host "Preserving existing user voice exceptions: $exceptionsOutput"
}

Copy-Item -LiteralPath (Join-Path $projectRoot "Scripts\vox_dcs_notifications.lua") `
    -Destination (Join-Path $outputDirectory "vox_dcs_notifications.lua") -Force
