# Creates (or refreshes) the Desktop and Start Menu shortcuts for Local Transcriber.
# Safe to re-run at any time, e.g. after moving the install folder.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$pythonw = Join-Path $root '.venv\Scripts\pythonw.exe'
$icon = Join-Path $root 'app\assets\icon.ico'
if (-not (Test-Path $pythonw)) { throw "Python environment not found: $pythonw" }

$shell = New-Object -ComObject WScript.Shell
$targets = @(
    (Join-Path ([Environment]::GetFolderPath('Desktop')) 'Local Transcriber.lnk'),
    (Join-Path ([Environment]::GetFolderPath('Programs')) 'Local Transcriber.lnk')
)
foreach ($path in $targets) {
    $lnk = $shell.CreateShortcut($path)
    $lnk.TargetPath = $pythonw
    $lnk.Arguments = '-m app'
    $lnk.WorkingDirectory = $root
    $lnk.Description = 'Local, private transcription with speaker labels'
    if (Test-Path $icon) { $lnk.IconLocation = "$icon,0" }
    $lnk.Save()
    Write-Output "Shortcut written: $path"
}

# Make .ltproj project files open in the editor when double-clicked.
# Written under HKEY_CURRENT_USER only: no administrator rights, affects this Windows user only.
$opener = Join-Path $PSScriptRoot 'open_project.pyw'
$classes = 'HKCU:\Software\Classes'
$progId = 'LocalTranscriber.Project'
New-Item -Path "$classes\.ltproj" -Force | Out-Null
Set-ItemProperty -Path "$classes\.ltproj" -Name '(Default)' -Value $progId
New-Item -Path "$classes\$progId\DefaultIcon" -Force | Out-Null
New-Item -Path "$classes\$progId\shell\open\command" -Force | Out-Null
Set-ItemProperty -Path "$classes\$progId" -Name '(Default)' -Value 'Local Transcriber project'
if (Test-Path $icon) { Set-ItemProperty -Path "$classes\$progId\DefaultIcon" -Name '(Default)' -Value $icon }
Set-ItemProperty -Path "$classes\$progId\shell\open\command" -Name '(Default)' -Value "`"$pythonw`" `"$opener`" `"%1`""
Write-Output "File type registered: .ltproj opens in the Local Transcriber editor"
