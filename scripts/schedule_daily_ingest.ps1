# Register (or update) the Windows scheduled task that runs the daily forecast snapshot.
# No administrator rights needed: the task runs as the current user, only while logged on.
# If the PC is off or asleep at the scheduled time, it runs as soon as possible afterwards.
#
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_daily_ingest.ps1
#   Remove:  Unregister-ScheduledTask -TaskPath "\GridSense\" -TaskName ingest_forecasts
param(
    [string]$Time = "09:30"   # local fallback; in the cloud GitHub Actions runs it (Step 7.2)
)

$repo = (Resolve-Path "$PSScriptRoot\..").Path
# uvw.exe = uv without a console window, so nothing pops up on screen.
$uvw = Join-Path (Split-Path (Get-Command uv).Source) "uvw.exe"
$log = Join-Path $env:LOCALAPPDATA "gridsense\daily_ingest.log"

$action = New-ScheduledTaskAction -Execute $uvw `
    -Argument "run python scripts\daily_ingest.py" -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -Daily -At $Time
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 1)

Register-ScheduledTask -TaskPath "\GridSense\" -TaskName "ingest_forecasts" `
    -Action $action -Trigger $trigger -Settings $settings `
    -Description "GridSense: daily weather + provider forecast snapshot (Step 2.6)" -Force | Out-Null

Get-ScheduledTask -TaskPath "\GridSense\" -TaskName "ingest_forecasts" |
    Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime, LastRunTime, LastTaskResult
Write-Host "Log file: $log"
