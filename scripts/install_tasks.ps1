#requires -Version 5.1
<#
.SYNOPSIS
    注册「梁」(liang) 无人值守自动任务的 Windows 任务计划程序计划任务。

.DESCRIPTION
    - daily   : 每个工作日（周一至周五）17:30 运行 `python -m liang.cli auto daily`
    - weekly  : 每周六 09:00 运行 `python -m liang.cli auto weekly`
    - monthly : 每月首个周六 10:00 运行 `python -m liang.cli auto monthly`
    - 纯虚拟资金模拟盘，不会下单、不接券商；任务以当前用户身份运行，仅在数据机本地执行。
    - 使用 -DryRun 只打印将注册的计划任务与命令，不真正创建。
    - 使用 -Remove 删除本脚本注册的三个计划任务。

.PARAMETER DryRun
    仅演示/打印，不修改系统计划任务。

.PARAMETER Remove
    删除本脚本注册的三个计划任务（liang-auto-daily / liang-auto-weekly / liang-auto-monthly）。

.PARAMETER RepoRoot
    liang 仓库根目录，默认取本脚本上一级目录。

.PARAMETER Python
    Python 解释器路径，默认 <RepoRoot>\.venv\Scripts\python.exe。

.PARAMETER Offline
    给自动任务追加 --offline（只用本地数据/合成数据，不联网）。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1 -DryRun
    powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$Remove,
    [string]$RepoRoot = "",
    [string]$Python = "",
    [switch]$Offline
)

$ErrorActionPreference = "Stop"
# 统一输出编码为 UTF-8（避免 Windows PowerShell 5.1 在非 UTF-8 控制台下输出中文乱码）
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch { }

if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
if ([string]::IsNullOrWhiteSpace($Python)) {
    $Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
}
$extra = ""
if ($Offline) { $extra = " --offline" }

$tasks = @(
    @{ Name = "liang-auto-daily";   Kind = "daily";   Schedule = "工作日 17:30"; Detail = "WEEKLY Mon-Fri 17:30" },
    @{ Name = "liang-auto-weekly";  Kind = "weekly";  Schedule = "每周六 09:00"; Detail = "WEEKLY Saturday 09:00" },
    @{ Name = "liang-auto-monthly"; Kind = "monthly"; Schedule = "每月首个周六 10:00"; Detail = "MONTHLY first Saturday 10:00" }
)

function Format-Command([string]$kind) {
    return "`"$Python`" -m liang.cli auto $kind$extra"
}

if ($Remove) {
    foreach ($t in $tasks) {
        if ($DryRun) {
            Write-Output "[dry-run] 将删除计划任务: $($t.Name)"
            continue
        }
        try {
            Unregister-ScheduledTask -TaskName $t.Name -Confirm:$false -ErrorAction Stop
            Write-Output "[liang] 已删除计划任务: $($t.Name)"
        } catch {
            Write-Output "[liang] 计划任务不存在或删除失败（忽略）: $($t.Name)"
        }
    }
    return
}

if ($DryRun) {
    Write-Output "[dry-run] liang 无人值守自动任务（不会真正注册计划任务）"
    Write-Output "  仓库根: $RepoRoot"
    Write-Output "  解释器: $Python"
    Write-Output "  工作目录: $RepoRoot"
    foreach ($t in $tasks) {
        Write-Output ("  - {0}: {1} | {2}" -f $t.Name, $t.Schedule, (Format-Command $t.Kind))
    }
    Write-Output "  运行示例（去掉 -DryRun 即注册）: powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1"
    return
}

if (-not (Test-Path -LiteralPath $Python)) {
    throw "找不到 Python 解释器：$Python（请先准备 .venv 或使用 -Python 指定）"
}

$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 2) -MultipleInstances IgnoreNew

function New-Action([string]$kind) {
    return New-ScheduledTaskAction -Execute $Python -Argument "-m liang.cli auto $kind$extra" -WorkingDirectory $RepoRoot
}

$ok = 0
foreach ($t in $tasks) {
    try {
        $action = New-Action $t.Kind
        if ($t.Kind -eq "daily") {
            $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At 17:30
        } elseif ($t.Kind -eq "weekly") {
            $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday -At 09:00
        } else {
            # 每月首个周六 10:00：Task Scheduler 月度触发器（WeeksOfMonth=First + DaysOfWeek=Saturday）
            $trigger = New-CimInstance -CimClass (Get-CimClass -Namespace root/Microsoft/Windows/TaskScheduler -ClassName MSFT_TaskMonthlyTrigger) -ClientOnly -Property @{
                DaysOfWeek    = "Saturday"
                WeeksOfMonth  = 1
                MonthsOfYear  = "EveryMonth"
                StartBoundary = "2026-01-03T10:00:00"
                Enabled       = $true
            }
        }
        Register-ScheduledTask -TaskName $t.Name -TaskPath "\liang\" -Action $action -Trigger $trigger -Settings $Settings `
            -Description "梁(liang) 自动研究/模拟盘任务（纯虚拟资金，不下单）: $($t.Schedule)" -Force | Out-Null
        $ok += 1
        Write-Output "[liang] 已注册计划任务: \liang\$($t.Name)（$($t.Schedule)） -> $(Format-Command $t.Kind)"
    } catch {
        Write-Output "[liang] 注册失败: $($t.Name)：$($_.Exception.Message)"
    }
}
Write-Output "[liang] 完成：成功 $ok/$($tasks.Count) 个计划任务。查看：Get-ScheduledTask -TaskPath '\liang\'"
if ($ok -lt $tasks.Count) { exit 1 }