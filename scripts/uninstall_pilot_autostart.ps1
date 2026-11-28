[CmdletBinding()]
param(
    [string]$InstallPath = '',
    [string]$TaskName = 'StegaLight Enterprise Protection',
    [switch]$KeepFiles
)

$ErrorActionPreference = 'Stop'
if (-not $InstallPath) {
    $programFilesPath = Join-Path $env:ProgramFiles 'StegaLight'
    if (Test-Path -LiteralPath (Join-Path $programFilesPath 'StegaLightAgent.exe') -PathType Leaf) {
        $InstallPath = $programFilesPath
    } else {
        $InstallPath = Join-Path $env:LOCALAPPDATA 'StegaLight'
    }
}
$task = Get-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction SilentlyContinue
if (-not $task) { return }
$directory = [IO.Path]::GetFullPath($InstallPath)
$exe = Join-Path $directory 'StegaLightAgent.exe'
if (@($task.Actions).Count -ne 1 -or $task.Actions.Execute -ne $exe) {
    throw 'The task action does not match the requested install path.'
}
if ($task.State -eq 'Running') {
    Stop-ScheduledTask -TaskName $TaskName -TaskPath '\'
}
Unregister-ScheduledTask -TaskName $TaskName -TaskPath '\' -Confirm:$false
if (-not $KeepFiles) {
    foreach ($path in @($exe, (Join-Path $directory 'stegalight_agent.json'))) {
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            Remove-Item -LiteralPath $path -Force
        }
    }
}
