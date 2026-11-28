[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$Agent,
    [Parameter(Mandatory)] [string]$Config,
    [string]$InstallPath = '',
    [string]$TaskName = 'StegaLight Enterprise Protection',
    [string]$UserId = [Security.Principal.WindowsIdentity]::GetCurrent().Name
)

$ErrorActionPreference = 'Stop'
$isElevated = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)
if (-not $InstallPath) {
    if ($isElevated) {
        $InstallPath = Join-Path $env:ProgramFiles 'StegaLight'
    } else {
        $InstallPath = Join-Path $env:LOCALAPPDATA 'StegaLight'
        Write-Warning 'Installing to user-writable %LOCALAPPDATA% because the session is not elevated. Run elevated for Program Files + read-only NTFS ACLs.'
    }
}
$sourceExe = (Get-Item -LiteralPath $Agent).FullName
$sourceConfig = (Get-Item -LiteralPath $Config).FullName
$settings = Get-Content -Raw -LiteralPath $sourceConfig | ConvertFrom-Json
if ($null -eq $settings.user_id -or -not $settings.server_url) {
    throw 'The agent configuration must include user_id and server_url.'
}
$strength = if ($null -ne $settings.strength) { [double]$settings.strength } else { 1.0 }
if ($strength -lt 0.5 -or $strength -gt 10.0) {
    throw 'Managed pilot configuration requires strength between 0.5 and 10.0.'
}
$tileScale = if ($null -ne $settings.tile_scale) { [double]$settings.tile_scale } else { 1.0 }
if ($tileScale -notin @(1.0, 2.0)) {
    throw 'Agent configuration tile_scale must be 1 or 2.'
}
$profile = if ($settings.profile) { [string]$settings.profile } else { 'adaptive' }
if ($profile -notin @('adaptive', 'standard', 'stealth', 'dark_stealth', 'dark-stealth')) {
    throw 'Agent configuration profile must be adaptive, standard, stealth, dark_stealth, or dark-stealth.'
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
if ($isElevated) {
    $null = & icacls.exe $directory /inheritance:r /grant:r 'SYSTEM:(OI)(CI)F' 'Administrators:(OI)(CI)F' 'Users:(OI)(CI)RX'
    if ($LASTEXITCODE -ne 0) { throw "Failed to harden directory ACLs on $directory" }
    $null = & icacls.exe $destinationConfig /inheritance:r /grant:r 'SYSTEM:F' 'Administrators:F' 'Users:R'
    if ($LASTEXITCODE -ne 0) { throw "Failed to harden config ACLs on $destinationConfig" }
}
$cliArgs = "--managed --watchdog --strength $strength --tile-scale $tileScale --profile $profile"
if ($settings.primary_only -eq $true) {
    $cliArgs += ' --primary-only'
}
$action = New-ScheduledTaskAction -Execute $destinationExe -Argument $cliArgs -WorkingDirectory $directory
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $UserId
$principal = New-ScheduledTaskPrincipal -UserId $UserId -LogonType Interactive -RunLevel Limited
$policy = New-ScheduledTaskSettingsSet -Hidden -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName $TaskName -TaskPath '\' -Action $action -Trigger $trigger `
    -Principal $principal -Settings $policy -Description 'StegaLight managed desktop watermark' -Force | Out-Null
