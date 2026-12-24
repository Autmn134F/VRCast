# Local release preflight. The downloadable models and a tracking user's venv
# must never become part of the downloadable application, even after a test run.
param([Parameter(Mandatory=$true)][string]$BuildPath)
$ErrorActionPreference = "Stop"
$data = Join-Path $BuildPath "VRCast_Data"
$stream = Join-Path $data "StreamingAssets"
$payload = Join-Path $stream "FullBodySidecar"
$required = @("vrcast_fbt.py", "fbt_install.py", "observations.py", "human_skeleton.py",
              "human_pose.py", "human_fit.py", "human_offline.py", "debug_view.py", "MODEL-LICENSE.txt", "requirements.txt")
foreach ($file in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $payload $file) -PathType Leaf)) {
        throw "Missing FullBodySidecar/$file. Rebuild the player from the current checkout."
    }
}
foreach ($entry in Get-ChildItem -LiteralPath $payload -Force) {
    if ($entry.PSIsContainer -or $required -notcontains $entry.Name) {
        throw "Unexpected sidecar payload '$($entry.Name)'. Package a clean build, not the installation you use for tracking."
    }
}
foreach ($path in @((Join-Path $stream "GemXSidecar"), (Join-Path $data "models/FullBody"),
                   (Join-Path $data "models/MediaPipe"), (Join-Path $data "models/GEM-X"))) {
    if (Test-Path -LiteralPath $path) {
        throw "Full-body cache or obsolete sidecar in this build: $path. Package a clean build. No user data was deleted."
    }
}
$python = Join-Path $data "python"
if (Test-Path -LiteralPath $python) {
    foreach ($dir in Get-ChildItem -LiteralPath $python -Directory) {
        if ($dir.Name -match '^(full-body|gem-x)-[0-9]+$') { throw "Do not package a local full-body Python environment: $dir" }
    }
}
