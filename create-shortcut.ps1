$ErrorActionPreference = 'Stop'
$desktopPath = [Environment]::GetFolderPath('DesktopDirectory')
$shortcutPath = Join-Path $desktopPath 'Qwen Dictation.lnk'
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = Join-Path $PSScriptRoot '.venv-desktop\Scripts\pythonw.exe'
$appPath = Join-Path $PSScriptRoot 'app.py'
$shortcut.Arguments = '"' + $appPath + '"'
$shortcut.WorkingDirectory = $PSScriptRoot
$shortcut.Description = 'Record, transcribe and clean up Mandarin and English speech locally'
$shortcut.Save()
Get-Item -LiteralPath $shortcutPath | Select-Object FullName
