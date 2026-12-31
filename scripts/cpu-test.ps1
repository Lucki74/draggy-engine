#requires -Version 7
<#
Compares this engine's answers with llama.cpp on the CPU, for a model that is already on this PC. It was
written for Qwen4-35B-A3B. The report goes to report.md, without the name of your account or of the PC. For
a model with experts, experts.txt beside it says which of them each token used. It holds only numbers.

  ./cpu-test.ps1 D:\models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

It stops at the first error, and after 15 minutes at the latest. What didn't fit into that time is named
in the report. Close other programs before you start: with less free memory than the model needs the test
leaves out a part and says nothing about speed, and with less than half of it doesn't start.
llama.cpp b13648 for the CPU (28 MB) is downloaded once and checked by SHA-256.

  -Model    the model, or the first of its files. All of them have to be in the same folder
  -Engine   draggy-engine.exe. Default: beside this script, else ../target/release
  -Llama    folder of a llama.cpp build, to use instead of downloading it
  -Work     folder for the download and the report. Default: cpu-test in the current folder
  -Minutes  when to stop. Default: 15
  -Reserve  GiB that have to be free on top of the model, or of half of it. Default: 2
#>
param(
    [Parameter(Mandatory)][string]$Model,
    [string]$Engine,
    [string]$Llama,
    [string]$Work = 'cpu-test',
    [double]$Minutes = 15,
    [double]$Reserve = 2
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$watch = [Diagnostics.Stopwatch]::StartNew()
$Work = (New-Item -ItemType Directory -Force $Work).FullName
$reportFile = Join-Path $Work 'report.md'
$engineHome = Join-Path $Work 'engine'
$engineLog = Join-Path $engineHome 'logs/engine.log'
$expertLog = Join-Path $Work 'experts.txt'
# llama.cpp's probabilities go here, up to 130 MB.
$temp = (New-Item -ItemType Directory -Force (Join-Path $Work 'temp')).FullName
Remove-Item $reportFile, $engineLog, $expertLog, (Join-Path $temp 'draggy-parity-*.bin') -ErrorAction Ignore
$report = [Collections.Generic.List[string]]::new()

# The folders that hold what the script was given, longest first.
$folders = @($Engine, $Work, $Model, $Llama, $PSScriptRoot | Where-Object { $_ } |
        ForEach-Object { $_; $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($_) } |
        ForEach-Object { "$(Split-Path $_.TrimEnd('\', '/'))".TrimEnd('\', '/') } | Where-Object { $_ } |
        ForEach-Object { $_; $_ -replace '\\', '/' } | Sort-Object Length -Descending -Unique)

# Leaves only the last part of the paths the script was given, and replaces the home folder, the account and the PC by
# neutral words. Windows also has short names for home folders, such as C:\Users\SOMEON~1.
function Hide-Names($text) {
    foreach ($f in $folders) { $text = $text -replace "(?<![\w.])$([regex]::Escape($f))[\\/]+", '' }
    foreach ($h in $HOME, ($HOME -replace '\\', '/')) { $text = $text -replace [regex]::Escape($h), '~' }
    $text = $text -replace '\b[A-Z]:[\\/]+Users[\\/]+[^\\/\s"]+', '~'
    foreach ($n in @{ user = [Environment]::UserName; pc = [Environment]::MachineName }.GetEnumerator()) {
        if ($n.Value) { $text = $text -replace "(?<!\w)$([regex]::Escape($n.Value))(?!\w)", $n.Key }
    }
    $text
}

# Runs the engine and returns what it printed, or nothing when the time is up. An error ends the test.
function Invoke-Engine($title, $arguments) {
    $left = [int]($Minutes * 60000 - $watch.ElapsedMilliseconds)
    $report.AddRange([string[]]@('', "## $title", ''))
    if ($left -lt 1000) { $report.Add('Not run. The time was up.'); $script:late = $true; return }
    Write-Host "$title, $([math]::Ceiling($left / 60000)) minutes left"
    $start = [Diagnostics.ProcessStartInfo]::new($Engine)
    $arguments | ForEach-Object { $start.ArgumentList.Add($_) }
    $start.RedirectStandardOutput = $start.RedirectStandardError = $true
    $start.StandardOutputEncoding = $start.StandardErrorEncoding = [Text.Encoding]::UTF8
    $start.Environment['DRAGGY_ENGINE_HOME'] = $engineHome
    $start.Environment['DRAGGY_BACKEND'] = 'cpu'
    # bench reads the same few words over and over, which says nothing about the experts of a real text.
    if ($arguments[0] -ne 'bench') { $start.Environment['DRAGGY_EXPERT_LOG'] = $expertLog }
    $start.Environment['TEMP'] = $start.Environment['TMP'] = $temp
    # Without repacking, both programs share the model's pages in memory.
    $start.Environment['DRAGGY_PARITY_ARGS'] = '--no-repack -np 1'
    $before, $began = $watch.Elapsed.TotalSeconds, (Get-Date)
    $process = [Diagnostics.Process]::Start($start)
    try {
        $out, $err = $process.StandardOutput.ReadToEndAsync(), $process.StandardError.ReadToEndAsync()
        $done = $process.WaitForExit($left)
    } finally {
        # Also ends the llama.cpp that the engine started.
        if (-not $process.HasExited) { $process.Kill($true); $process.WaitForExit() }
        # An engine that crashed can't end it, so what it started may still run.
        Get-CimInstance Win32_Process -Filter "ParentProcessId=$($process.Id)" -ErrorAction Ignore |
            Where-Object { $_.Name -like 'llama-*' -and $_.CreationDate -ge $began } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction Ignore }
    }
    $text = Hide-Names "$($out.Result)$($err.Result)".Trim()
    $report.AddRange([string[]]@('```', $text, '```', '', "$([int]($watch.Elapsed.TotalSeconds - $before)) seconds."))
    if (-not $done) { $report.Add('Stopped before its end, because the time was up.'); $script:late = $true; return }
    if ($process.ExitCode -ne 0) {
        $log = Get-Content $engineLog -ErrorAction Ignore | Select-String ' ERROR | WARN ' | Select-Object -Last 3
        throw "$title ended with $($process.ExitCode). $(Hide-Names "$log")"
    }
    $text
}

$failure = $null
$late = $false
try {
    if (-not $Engine) {
        $Engine = $PSScriptRoot, (Join-Path $PSScriptRoot '../target/release') | ForEach-Object { Join-Path $_ 'draggy-engine.exe' } |
            Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $Engine) { throw 'no draggy-engine.exe. Build it with: cargo build --release -p infer-cli' }
    }
    # Full paths from here on, as .NET looks for relative ones in the folder PowerShell started in.
    foreach ($name in 'Engine', 'Model', 'Llama') {
        $given = Get-Variable $name -ValueOnly
        if ($given) { Set-Variable $name (Resolve-Path -LiteralPath $given).ProviderPath }
    }
    $text = $PSScriptRoot, (Join-Path $PSScriptRoot '..') | ForEach-Object { Join-Path $_ 'REFERENCE.md' } | Where-Object { Test-Path $_ } | Select-Object -First 1

    # The engine says how much of the file has to be in memory.
    $facts = Invoke-Engine 'The file' @('info', $Model)
    if ("$facts" -notmatch 'memory plan: weights (\d+) MiB') { throw 'the engine did not say how much memory the model needs' }
    $weights = [double]$Matches[1] / 1024
    $need, $least = ($weights + $Reserve), ($weights / 2 + $Reserve)
    $system = Get-CimInstance Win32_OperatingSystem
    $free = $system.FreePhysicalMemory / 1MB
    $processor = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
    $report.AddRange([string[]]@('', ('{0}, {1:n1} of {2:n1} GiB memory free, {3:n1} needed.' -f $processor.Trim(), $free, ($system.TotalVisibleMemorySize / 1MB), $need)))
    if ($free -lt $least) { throw ('only {0:n1} GiB of memory are free and the test needs {1:n1}. Close other programs and try again.' -f $free, $least) }
    $short = $free -lt $need
    if ($short) {
        $warning = 'The model does not fit into the free memory, so parts of it are read from the disk again and again. Speeds mean nothing, and the piece of text is left out.'
        Write-Host $warning
        $report.AddRange([string[]]@('', $warning))
    }

    if (-not $Llama) {
        $zip = Join-Path $Work 'llama-b13648-bin-win-cpu-x64.zip'
        if (-not (Test-Path $zip)) {
            Write-Host 'downloading llama.cpp'
            Invoke-WebRequest "https://github.com/ggml-org/llama.cpp/releases/download/b13648/$(Split-Path $zip -Leaf)" -OutFile "$zip.part"
            Move-Item "$zip.part" $zip
        }
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne '7edfeb5d798100fd4ef02e4f739df2473acb46821c09a72fcd8cc6e798ba2884') {
            throw 'the llama.cpp download does not match its SHA-256. Delete it and run again.'
        }
        $Llama = Join-Path $Work 'llama-cpu'
        if (-not (Test-Path $Llama)) {
            Remove-Item "$Llama.part" -Recurse -ErrorAction Ignore
            Expand-Archive $zip "$Llama.part"
            Move-Item "$Llama.part" $Llama
        }
    }

    # In a model with experts, a rounding difference can pick another expert, so more is allowed than usual.
    $limit = '0.1'
    $report.AddRange([string[]]@('', "'parity ok' stands for a mean KL of up to $limit here. The usual limit is 0.02."))
    $parity = @('parity', $Model, '--llama-dir', $Llama, '--max-kl', $limit)
    Invoke-Engine 'First tokens' @('run', $Model, '--chat', '-p', 'What is the capital of France?', '-n', '4', '--ctx', '512') | Out-Null
    Invoke-Engine 'Token by token' ($parity + @('--steps', '8')) | Out-Null
    # Qwen4 attends to 2048 chosen tokens, so only a longer prompt shows whether the choice is right.
    $long = (Get-Content $text -Raw) -replace '\s+', ' '
    $long = $long.Substring(0, [math]::Min(12000, $long.Length))
    Invoke-Engine 'A long prompt' ($parity + @('--steps', '1', '-p', $long)) | Out-Null
    if (-not $short) {
        Invoke-Engine 'Speed' @('bench', $Model, '--repeat', '3') | Out-Null
        Invoke-Engine 'A piece of text' ($parity + @('--text', $text, '--pieces', '1')) | Out-Null
        Invoke-Engine 'A longer answer' @('run', $Model, '--chat', '-p', 'Write a Python function that merges two sorted lists, then explain how it works.', '-n', '300', '--ctx', '1024') | Out-Null
    }
} catch {
    $failure = Hide-Names "$_"
    $report.AddRange([string[]]@('', "**Stopped at an error.** $failure"))
} finally {
    Remove-Item (Join-Path $temp 'draggy-parity-*.bin') -ErrorAction Ignore
    $result = if ($failure) { 'Stopped at an error, see the end.' } elseif ($late) { 'Not finished, the time was up. No error until then.' } else { 'No error.' }
    Set-Content $reportFile (@("# Answers on the CPU compared with llama.cpp b13648", '', $result) + $report)
    Write-Host "$result The report is in $reportFile"
}
if ($failure) { Write-Host $failure; exit 1 }
