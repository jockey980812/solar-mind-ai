# Install SolarMind AI as a Windows app: Start menu and Desktop shortcuts with the SolarMind icon.
#
#   powershell -ExecutionPolicy Bypass -File install_windows_app.ps1            # install
#   powershell -ExecutionPolicy Bypass -File install_windows_app.ps1 -Uninstall # remove the shortcuts
#
# Needs the project environment set up first (python -m venv .venv; pip install -r requirements.txt;
# pip install -e .), which creates .venv\Scripts\SolarMind.exe. Double-clicking the shortcut starts the
# API and the dashboard in the background and opens SolarMind in its own window; closing the window
# stops everything.
param([switch]$Uninstall)

$root = $PSScriptRoot
$exe = Join-Path $root ".venv\Scripts\SolarMind.exe"
$icon = Join-Path $root "app\assets\solarmind.ico"
$targets = @(
    (Join-Path ([Environment]::GetFolderPath("Programs")) "SolarMind AI.lnk"),
    (Join-Path ([Environment]::GetFolderPath("Desktop")) "SolarMind AI.lnk")
)

if ($Uninstall) {
    foreach ($t in $targets) { if (Test-Path $t) { Remove-Item $t; "Removed $t" } }
    exit 0
}

if (-not (Test-Path $exe)) {
    Write-Error "Missing $exe. Run 'pip install -e .' inside the project's .venv first."
    exit 1
}

$shell = New-Object -ComObject WScript.Shell
foreach ($t in $targets) {
    $lnk = $shell.CreateShortcut($t)
    $lnk.TargetPath = $exe
    $lnk.WorkingDirectory = $root
    $lnk.IconLocation = "$icon,0"
    $lnk.Description = "SolarMind AI: solar forecasting, equipment health and an AI analyst"
    $lnk.Save()
    "Created $t"
}
