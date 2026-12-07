$ErrorActionPreference = "Stop"

$projectRoot = $PSScriptRoot
$repositoryRoot = (Resolve-Path (Join-Path $projectRoot "..\..")).Path
$python = Join-Path $repositoryRoot ".venv\Scripts\python.exe"
$outputDirectory = Join-Path $projectRoot "nuitka-build"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Build Python environment not found: $python"
}

$arguments = @(
    "-m", "nuitka",
    "--onefile",
    "--zig",
    "--assume-yes-for-downloads",
    "--windows-console-mode=disable",
    "--output-dir=$outputDirectory",
    "--output-filename=VOX-DCS-Beta.exe",
    "--enable-plugin=tk-inter",
    "--include-data-dir=$(Join-Path $projectRoot 'Wheel_Menu')=Wheel_Menu",
    "--include-data-file=$(Join-Path $projectRoot 'core\custom_commands.json')=core/custom_commands.json",
    "--include-data-file=$(Join-Path $projectRoot 'core\vocabulary.json')=core\vocabulary.json",
    "--include-data-file=$(Join-Path $projectRoot 'core\parakeet_worker.py')=core\parakeet_worker.py",
    "--include-package=whisper",
    "--include-package-data=whisper",
    "--include-package=faster_whisper",
    "--include-package-data=faster_whisper",
    "--include-package=ctranslate2",
    "--include-package-data=ctranslate2",
    "--include-package=av",
    "--include-package-data=av",
    "--include-package=scipy",
    "--include-package-data=customtkinter",
    "--include-package-data=_sounddevice_data",
    "--include-module=_sounddevice",
    (Join-Path $projectRoot "core\main.py")
)

& $python -c "import faster_whisper, ctranslate2" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "faster-whisper is required to build this version. Install it with: `"$python`" -m pip install -r `"$projectRoot\requirements-faster-whisper.txt`""
}

& $python @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Nuitka beta build failed with exit code $LASTEXITCODE."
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
