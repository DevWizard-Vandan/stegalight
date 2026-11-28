[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$Agent,
    [Parameter(Mandatory)] [string]$Config,
    [string]$InstallPath = (Join-Path $env:LOCALAPPDATA 'StegaLight'),
    [string]$TaskName = 'StegaLight Enterprise Protection',
    [string]$UserId = [Security.Principal.WindowsIdentity]::GetCurrent().Name
)

$ErrorActionPreference = 'Stop'
$sourceExe = (Get-Item -LiteralPath $Agent).FullName
$sourceConfig = (Get-Item -LiteralPath $Config).FullName
$settings = Get-Content -Raw -LiteralPath $sourceConfig | ConvertFrom-Json
if ($null -eq $settings.user_id -or -not $settings.server_url) {
    throw 'The agent configuration must include user_id and server_url.'
}
New-Item -ItemType Directory -Path $InstallPath -Force | Out-Null
$directory = (Get-Item -LiteralPath $InstallPath).FullName
$destinationExe = Join-Path $directory 'StegaLightAgent.exe'
$destinationConfig = Join-Path $directory 'stegalight_agent.json'
$existing = Get-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction SilentlyContinue
if ($existing) {
    if (@($existing.Actions).Count -ne 1 -or $existing.Actions.Execute -ne $destinationExe) {
        throw 'An existing task with that name points to a different action.'
    }
    if ($existing.State -eq 'Running') {
        Stop-ScheduledTask -TaskName $TaskName -TaskPath '\'
    }
}
if ($sourceExe -ne $destinationExe) {
    Copy-Item -LiteralPath $sourceExe -Destination $destinationExe -Force
}
if ($sourceConfig -ne $destinationConfig) {
    Copy-Item -LiteralPath $sourceConfig -Destination $destinationConfig -Force
}
$action = New-ScheduledTaskAction -Execute $destinationExe -Argument '--managed --watchdog' -WorkingDirectory $directory
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $UserId
$principal = New-ScheduledTaskPrincipal -UserId $UserId -LogonType Interactive -RunLevel Limited
$policy = New-ScheduledTaskSettingsSet -Hidden -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName $TaskName -TaskPath '\' -Action $action -Trigger $trigger `
    -Principal $principal -Settings $policy -Description 'StegaLight managed desktop watermark' -Force | Out-Null
