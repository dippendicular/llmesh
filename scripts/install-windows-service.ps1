#Requires -RunAsAdministrator
# Runs LLMesh in the background from startup, as a scheduled task.
# llmesh-service.exe is a console program, and Windows services must answer the Service
# Control Manager, so registering it with New-Service would fail to start.
param(
    [string]$TaskName = "LLMesh",
    [string]$ExePath = "$PSScriptRoot\..\dist\llmesh-service.exe",
    # .env and routing.yaml are read from this folder.
    [string]$WorkingDirectory = "$PSScriptRoot\..",
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$exe = (Resolve-Path -LiteralPath $ExePath).Path
$folder = (Resolve-Path -LiteralPath $WorkingDirectory).Path

$action = New-ScheduledTaskAction -Execute $exe -WorkingDirectory $folder `
    -Argument "serve --host $HostAddress --port $Port"
$trigger = New-ScheduledTaskTrigger -AtStartup
# A low-privilege account. It needs read access to the exe and the working folder.
$principal = New-ScheduledTaskPrincipal -UserId "NT AUTHORITY\LOCAL SERVICE" -LogonType ServiceAccount
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName
Write-Host "Installed $TaskName. Check http://$HostAddress`:$Port/health"
