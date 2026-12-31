#requires -Version 7
<#
Compares this engine's Vulkan graph with llama.cpp on Vulkan and CUDA on an NVIDIA card: prompt
reading, generation, whether the answers match, how long the first start takes, and where the time of
a token goes. Prints a report
in Markdown and keeps it in report.md, and every program's output in results.txt. Neither holds the
name of your account or of the PC.

First it loads the model once and generates four tokens, and goes no further if that fails. It also
stops when the card's driver resets or a program crashes. report.md then holds what was measured until
then, and says why it stopped.

  ./gpu-test.ps1

It takes about ten minutes, plus the downloads on the first run: Llama 3.2 1B Q4_K_M (0.8 GB) and
llama.cpp b13648 for Vulkan and CUDA (0.7 GB), all checked by SHA-256. A later run with the same
-Work folder uses them again. Plug the laptop in and close whatever else uses the card.

  -Engine   draggy-engine.exe. Default: beside this script, else ../target/release
  -Work     folder for downloads and results. Default: gpu-test in the current folder
  -Model, -LlamaVulkan, -LlamaCuda   use these instead of downloading
  -Card     part of the card's name. Default: NVIDIA
  -Rounds   fresh processes per program, taking turns. Default: 5
#>
param(
    [string]$Engine,
    [string]$Work = 'gpu-test',
    [string]$Model,
    [string]$LlamaVulkan,
    [string]$LlamaCuda,
    [string]$Card = 'NVIDIA',
    [int]$Rounds = 5
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$work = (New-Item -ItemType Directory -Force $Work).FullName
$log = Join-Path $work 'results.txt'
Set-Content $log "draggy-engine GPU test, $(Get-Date -Format s)"
$engineLog = Join-Path $work 'engine/logs/engine.log'
$reportFile = Join-Path $work 'report.md'
Remove-Item $engineLog, $reportFile -ErrorAction Ignore

# Runs a block with environment variables that are gone afterwards, also when it fails.
function Use-Environment($values, $block) {
    $before = @{}
    foreach ($name in $values.Keys) {
        $before[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $values[$name])
    }
    try { & $block } finally {
        foreach ($name in $before.Keys) { [Environment]::SetEnvironmentVariable($name, $before[$name]) }
    }
}

# The folders that hold what the script was given, longest first.
$folders = @($Engine, $Work, $Model, $LlamaVulkan, $LlamaCuda, $PSScriptRoot | Where-Object { $_ } |
        ForEach-Object { $_; $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($_) } |
        ForEach-Object { "$(Split-Path $_.TrimEnd('\', '/'))".TrimEnd('\', '/') } | Where-Object { $_ } |
        ForEach-Object { $_; $_ -replace '\\', '/' } | Sort-Object Length -Descending -Unique)

# Full paths from here on, as .NET looks for relative ones in the folder PowerShell started in.
foreach ($name in 'Engine', 'Model', 'LlamaVulkan', 'LlamaCuda') {
    $given = Get-Variable $name -ValueOnly
    if ($given) { Set-Variable $name (Resolve-Path -LiteralPath $given).ProviderPath }
}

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

function Get-Checked($url, $sha) {
    $to = Join-Path $work (Split-Path $url -Leaf)
    if (-not (Test-Path $to)) {
        Write-Host "downloading $(Split-Path $url -Leaf)"
        Invoke-WebRequest $url -OutFile "$to.part"
        Move-Item "$to.part" $to
    }
    if ((Get-FileHash $to -Algorithm SHA256).Hash -ne $sha) { throw "$to does not match its SHA-256. Delete it and run again." }
    $to
}

function Get-Llama($folder, $zips) {
    $to = Join-Path $work $folder
    $files = $zips.GetEnumerator() | ForEach-Object {
        Get-Checked "https://github.com/ggml-org/llama.cpp/releases/download/b13648/$($_.Key)" $_.Value
    }
    if (-not (Test-Path $to)) {
        Remove-Item "$to.part" -Recurse -ErrorAction Ignore
        $files | ForEach-Object { Expand-Archive $_ "$to.part" }
        Move-Item "$to.part" $to
    }
    $to
}

# Runs a program, logs its output and returns it as lines. An error quotes the last of them.
function Invoke-Logged($exe, $arguments) {
    $command = Hide-Names "$(Split-Path $exe -Leaf) $arguments"
    $without = if ($env:DRAGGY_VULKAN_WITHOUT) { " (without $env:DRAGGY_VULKAN_WITHOUT)" }
    Add-Content $log "`n> $command$without"
    # The engine keeps its own log in this folder, with what its check at loading found and the details of errors.
    $out = @(Use-Environment @{ DRAGGY_ENGINE_HOME = Join-Path $work 'engine' } { & $exe @arguments 2>&1 } | ForEach-Object { Hide-Names "$_" })
    Complete-Run $exe $command $out $LASTEXITCODE
    $out
}

# Logs what a program printed. An error quotes the last of it.
function Complete-Run($exe, $command, $out, $code) {
    Add-Content $log $out
    if ($code -ne 0) {
        # Programs end with 1 after an error they understand.
        $script:stop = $code -ne 1 -or "$out $(Get-Content $engineLog -ErrorAction Ignore)" -match 'device has been lost|DeviceLost|DEVICE_LOST'
        $last = @($out | Where-Object { $_.Trim() } | Select-Object -Last 6)
        if ($exe -eq $Engine -and (Test-Path $engineLog)) {
            $last += Get-Content $engineLog | Select-String ' ERROR | WARN ' | Select-Object -Last 2 | ForEach-Object { Hide-Names "engine.log: $_" }
        }
        throw "$command ended with $code. Its last lines:`n$($last -join "`n")"
    }
}

# Starts a program and returns the milliseconds until its first byte of output, and the output.
function Measure-FirstText($exe, $arguments) {
    $command = Hide-Names "$(Split-Path $exe -Leaf) $arguments"
    Add-Content $log "`n> $command"
    $info = [Diagnostics.ProcessStartInfo]::new($exe)
    $arguments | ForEach-Object { $info.ArgumentList.Add($_) }
    $info.RedirectStandardOutput = $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = $info.StandardErrorEncoding = [Text.Encoding]::UTF8
    $info.WorkingDirectory = (Get-Location -PSProvider FileSystem).ProviderPath
    $info.Environment['DRAGGY_ENGINE_HOME'] = Join-Path $work 'engine'
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $process = [Diagnostics.Process]::Start($info)
    $errors = $process.StandardError.ReadToEndAsync()
    $first = $process.StandardOutput.Read()
    $time = $watch.ElapsedMilliseconds
    $text = $(if ($first -ge 0) { [string][char]$first }) + $process.StandardOutput.ReadToEnd()
    $process.WaitForExit()
    Complete-Run $exe $command @("$($errors.Result)`n$text" -split '\r?\n' | ForEach-Object { Hide-Names $_ }) $process.ExitCode
    if (-not $text.Trim()) { throw "$command printed no text, see results.txt" }
    $time, $text.Trim()
}

# Runs a part of the test. When it fails, the report says why, and the other parts still run, unless the card may no
# longer work.
$notes = @()
$stop = $false
function Invoke-Part($block) {
    try { & $block } catch {
        if ($stop) { throw }
        $script:notes += Hide-Names "[$($notes.Count + 1)] $_"
        Write-Host "failed: $($notes[-1])"
        "FAILED [$($notes.Count)]"
    }
}

function Find-Program($folder, $name) {
    (Get-Item (Join-Path $folder "$name.exe"), (Join-Path $folder $name) -ErrorAction Ignore | Select-Object -First 1).FullName ??
        $(throw "no $name in $folder")
}

$speeds = @{ prompt = @{}; generate = @{} }
$answers = @{}
$backends = @{}
$llamaCard = @{}
$details = @()
$base = Join-Path $work 'cpu-logits.bin'
function Get-Middle($values) {
    $s = @($values | Sort-Object)
    ($s[[math]::Floor(($s.Count - 1) / 2)] + $s[[math]::Floor($s.Count / 2)]) / 2
}

# Median and range, or why there is none.
function Format-Values($v) {
    if ($v -is [string]) { return $v }
    if (-not $v) { return 'not measured' }
    $range = $v | Measure-Object -Minimum -Maximum
    '{0:n0} [{1:n0}-{2:n0}]' -f (Get-Middle $v), $range.Minimum, $range.Maximum
}

# The engine as it picks its kernels, then with one choice each about the kernels that read prompts. All of them generate
# with the same kernels. Without 'background' a model counts as loaded only when all kernels are compiled.
$settings = [ordered]@{
    'engine'                        = 'background'
    'engine, 32-bit sums'           = 'background,half-sums'
    'engine, one weight at a time'  = 'background,decode-vector'
    'engine, no workgroup matrices' = 'nv-matrix'
}
# Folders of its two builds, known after the downloads.
$llama = [ordered]@{ 'llama.cpp Vulkan' = ''; 'llama.cpp CUDA' = '' }

# Tokens per second of each repeat.
function Measure-Engine($name, $what, $arguments) {
    $out = Use-Environment @{ DRAGGY_VULKAN_WITHOUT = $settings[$name] } {
        Invoke-Logged $Engine (@('--backend', 'vulkan-graph', 'bench', $Model) + $arguments)
    }
    $backends[$name] = @($out -like 'backend:*')[0]
    if ($backends[$name] -notlike "*$Card*(vulkan-graph)") { throw "the engine did not use its graph on the card: $(@($out)[0]), see results.txt" }
    $out | Select-String "^$what\s.*?([\d.]+) t/s" | ForEach-Object { [double]$_.Matches[0].Groups[1].Value }
}
function Measure-Llama($name, $arguments) {
    $out = Invoke-Logged (Find-Program $llama[$name] 'llama-bench') (@('-m', $Model, '-ngl', '99', '-dev', $llamaCard[$name],
            '-t', '8', '-b', '2048', '-ub', '512', '-o', 'jsonl') + $arguments)
    ($out | Where-Object { $_.StartsWith('{') } | ConvertFrom-Json).samples_ts
}

# Milliseconds until the first token of a prompt of 512, and until the engine has closed. 'driver-cache' makes the driver
# compile every kernel again.
function Measure-Start($without) {
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $out = Use-Environment @{ DRAGGY_VULKAN_WITHOUT = $without } {
        Invoke-Logged $Engine @('--backend', 'vulkan-graph', 'bench', $Model, '--prompt-len', '512', '-n', '1')
    }
    $all = $watch.ElapsedMilliseconds
    $first = $out | Select-String '^first token (\d+) ms' | ForEach-Object { [int]$_.Matches[0].Groups[1].Value }
    if (-not $first) { throw 'the engine did not say when its first token came, see results.txt' }
    $first, $all
}
# Milliseconds llama.cpp runs for one prompt of 512.
function Measure-LlamaRun($build, $variables) {
    $watch = [Diagnostics.Stopwatch]::StartNew()
    Use-Environment $variables { Measure-Llama $build @('-p', '512', '-n', '0', '-r', '1', '--no-warmup') } | Out-Null
    $watch.ElapsedMilliseconds
}

$failure = $null
try {
    if (-not $Engine) {
        $places = $PSScriptRoot, (Join-Path $PSScriptRoot '../target/release')
        $Engine = $places | ForEach-Object { Join-Path $_ 'draggy-engine.exe' } | Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $Engine) { throw 'no draggy-engine.exe. Build it with: cargo build --release -p infer-cli' }
    }
    # Any long text will do for comparing answers.
    $text = $PSScriptRoot, (Join-Path $PSScriptRoot '..') | ForEach-Object { Join-Path $_ 'REFERENCE.md' } | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $Model) {
        $Model = Get-Checked 'https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf' `
            '6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83'
    }
    if (Get-Command nvidia-smi -ErrorAction Ignore) {
        $smiLine = Invoke-Logged 'nvidia-smi' @('--query-gpu=name,driver_version,memory.total,memory.used,power.limit,utilization.gpu', '--format=csv,noheader')
        Write-Host "card: $smiLine"
    }
    Write-Host 'first tokens'
    try { Measure-Engine 'engine' 'generate' @('--prompt-len', '16', '-n', '4') | Out-Null } catch {
        throw "The engine cannot load the model on this card and generate four tokens, so nothing else ran. $_"
    }
    if (-not $LlamaVulkan) {
        $LlamaVulkan = Get-Llama 'llama-vulkan' @{
            'llama-b13648-bin-win-vulkan-x64.zip' = '8d78e8d9f352b2a8b0899708bc61d3d44d77652357522029ce97d579ecbc84ed'
        }
    }
    if (-not $LlamaCuda) {
        $LlamaCuda = Get-Llama 'llama-cuda' @{
            'llama-b13648-bin-win-cuda-13.5-x64.zip'    = '0e0f5e8658d235afa950ca86774822cd43b9e38a0a852bfdc18ce2e5a25dd5cc'
            'cudart-llama-bin-win-cuda-13.5-x64.zip'    = 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
        }
    }
    $llama['llama.cpp Vulkan'] = $LlamaVulkan
    $llama['llama.cpp CUDA'] = $LlamaCuda
    foreach ($name in $llama.Keys) {
        $devices = Invoke-Logged (Find-Program $llama[$name] 'llama-bench') @('--list-devices')
        $found = $devices | Select-String "^\s+(\w+): .*$([regex]::Escape($Card))" | Select-Object -First 1
        if (-not $found) { throw "$name does not see a card named $Card, see results.txt" }
        $llamaCard[$name] = $found.Matches[0].Groups[1].Value
    }

    # The first start on a PC, when the driver has none of the kernels in its cache.
    Write-Host 'first start'
    $before = @(Get-Content $engineLog -ErrorAction Ignore).Count
    $starts = [ordered]@{
        'engine, first start'                                      = 'driver-cache'
        'engine, first start, no workgroup matrices'               = 'driver-cache,nv-matrix'
        'engine, first start, waiting for all kernels'             = 'driver-cache,background'
        'engine, kernels in the cache'                             = ''
        'engine, kernels in the cache, no workgroup matrices'      = 'nv-matrix'
        'engine, kernels in the cache, one file handle'            = 'own-handles'
    }
    $details += '', 'Milliseconds until the first token of a prompt of 512, median of 3 and range, and until the program has closed:', ''
    foreach ($name in $starts.Keys) {
        $known = @(Get-Content $engineLog -ErrorAction Ignore).Count
        $line = Invoke-Part {
            $runs = if ($name -like '*waiting*') { 1 } else { 3 }
            $times = @(1..$runs | ForEach-Object { , (Measure-Start $starts[$name]) })
            $first = @($times | ForEach-Object { $_[0] })
            '{0:n0} [{1:n0}-{2:n0}], closed after {3:n0}' -f (Get-Middle $first), ($first | Measure-Object -Minimum).Minimum, ($first | Measure-Object -Maximum).Maximum, (Get-Middle @($times | ForEach-Object { $_[1] }))
        }
        $details += "- ${name}: $line"
        # Where that time goes, as the median of the same runs.
        $details += Get-Content $engineLog -ErrorAction Ignore | Select-Object -Skip $known | Select-String 'start: (\d+) ms (until .*)' |
            ForEach-Object { , $_.Matches[0].Groups[1, 2].Value } | Group-Object { $_[1] } |
            ForEach-Object { [pscustomobject]@{ Ms = Get-Middle @($_.Group | ForEach-Object { [int]$_[0] }); What = $_.Name } } |
            Sort-Object Ms | ForEach-Object { "  - $('{0:n0}' -f $_.Ms) ms $($_.What)" }
    }
    # llama.cpp cannot be told to compile again. These settings give it kernels that this PC may never have seen, so
    # the first run compiles them and the others show how long the same takes with a warm cache.
    $name = @($llama.Keys)[0]
    foreach ($variables in @{}, @{ GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR = '1' }, @{ GGML_VK_SPIRV_OPT = '1' }) {
        $line = Invoke-Part { $times = 1..3 | ForEach-Object { '{0:n0}' -f (Measure-LlamaRun $name $variables) }; "$($times -join ', then ')" }
        $details += "- $name, whole run$(if ($variables.Count) { " with $($variables.Keys)=1, which makes its first run compile if this PC never ran it" }): $line"
    }
    $lines = @(Get-Content $engineLog -ErrorAction Ignore | Select-Object -Skip $before | Select-String 'compiled .*|kernels: \d+ ms until .*' | ForEach-Object { $_.Matches[0].Value })
    $details += @('', 'What the engine compiled in these runs, and how long each kernel over 100 ms took:', '```') + $lines + '```'

    # The same for every program: a new process gets the same text and continues it, and the clock stops at the first
    # text it prints. llama.cpp first runs the model once without need, unless told not to.
    Write-Host 'from start to first text'
    $prompt = (Get-Content $text -Raw) -replace '[\s`*|#<>"]+', ' '
    $prompt = $prompt.Substring(0, [math]::Min(2300, $prompt.Length))
    $common = @('-n', '8', '--temp', '0', '-p', $prompt)
    $programs = [ordered]@{ 'engine' = $Engine, (@('--backend', 'vulkan-graph', 'run', $Model) + $common) }
    foreach ($name in $llama.Keys) {
        $arguments = @('-m', $Model, '-ngl', '99', '-dev', $llamaCard[$name], '-t', '8', '-c', '4096', '-no-cnv', '--no-display-prompt', '--simple-io') + $common
        $exe = Find-Program $llama[$name] 'llama-completion'
        $programs["$name, no warm-up"] = $exe, ($arguments + '--no-warmup')
        $programs[$name] = $exe, $arguments
    }
    $times, $texts, $names = @{}, @{}, @($programs.Keys)
    for ($round = 1; $round -le $Rounds; $round++) {
        foreach ($name in $names) {
            if ($times[$name] -is [string]) { continue }
            $run = Invoke-Part { Measure-FirstText $programs[$name][0] $programs[$name][1] }
            if ($run -is [string]) { $times[$name] = $run; continue }
            $times[$name] = @($times[$name] | Where-Object { $_ }) + $run[0]
            $texts[$name] = $run[1]
        }
        [array]::Reverse($names)
    }
    $details += '', 'Milliseconds from starting the program to the first text after the same prompt of about 500 tokens:', ''
    foreach ($name in $programs.Keys) {
        $same = if (-not $texts[$name] -or $name -eq 'engine') { '' } elseif ($texts[$name] -ceq $texts['engine']) { ', same text as the engine' } else { ', other text than the engine' }
        $details += "- ${name}: $(Format-Values $times[$name])$same"
    }

    # A card needs a while at full load to reach its clock, so the first half of the prompts and the first generation
    # don't count. Both programs generate from the start of the context.
    $jobs = foreach ($name in $settings.Keys) {
        , @('prompt', $name, { Measure-Engine $args[0] 'prompt' @('--prompt-len', '512', '-n', '1', '--repeat', '24') | Select-Object -Last 12 })
        if ($name -eq 'engine') { , @('generate', $name, { Measure-Engine $args[0] 'generate' @('--prompt-len', '1', '-n', '128', '--repeat', '4') | Select-Object -Last 3 }) }
    }
    $jobs += foreach ($name in $llama.Keys) {
        , @('prompt', $name, { Measure-Llama $args[0] @('-p', '512', '-n', '0', '-r', '24') | Select-Object -Last 12 })
        , @('generate', $name, { Measure-Llama $args[0] @('-p', '0', '-n', '128', '-r', '4') | Select-Object -Last 3 })
    }
    for ($round = 1; $round -le $Rounds; $round++) {
        Write-Host "speed, round $round of $Rounds"
        # Every other round goes backwards, so a card that gets slower as it warms up favors nobody.
        if ($round % 2 -eq 0) { [array]::Reverse($jobs) }
        foreach ($job in $jobs) {
            $what, $name, $measure = $job
            if ("$($speeds[$what][$name])" -like 'FAILED*') { continue }
            $speed = Invoke-Part { Get-Middle (& $measure $name) }
            $speeds[$what][$name] = if ($speed -is [string]) { $speed } else { @($speeds[$what][$name] | Where-Object { $_ }) + $speed }
        }
    }

    foreach ($name in $settings.Keys) {
        Write-Host "answers, $name"
        $answers[$name] = Invoke-Part {
            Use-Environment @{ DRAGGY_VULKAN_WITHOUT = $settings[$name] } {
                $common = @('--backend', 'vulkan-graph', 'parity', $Model, '--llama-dir', $LlamaVulkan)
                $steps = (Invoke-Logged $Engine $common) -match '^greedy agreement' -replace '^greedy agreement (.*?)\s+mean KL.*', '$1'
                $long = Invoke-Logged $Engine ($common + @('--text', $text, '--pieces', '4'))
                $read = '^(batched|one by one)\s+(\d+) tokens\s+same top choice (\S+)\s+mean KL (\S+).*'
                "$steps; $(($long -match $read -replace $read, '$1 $3 of $2, KL $4') -join '; ')"
            }
        }
    }
    # How far llama.cpp on the card is from llama.cpp on the CPU, for the same tokens.
    $perplexity = { param($name, $arguments) Invoke-Logged (Find-Program $llama[$name] 'llama-perplexity') (@('-m', $Model, '-c', '512', '--chunks', '4', '--kl-divergence-base', $base) + $arguments) }
    $first = @($llama.Keys)[0]
    $made = Invoke-Part { & $perplexity $first @('-f', $text, '-ngl', '0', '--device', 'none') | Out-Null }
    foreach ($name in $llama.Keys) {
        if ($made) { $answers[$name] = $made; continue }
        Write-Host "answers, $name"
        $answers[$name] = Invoke-Part {
            $out = & $perplexity $name @('--kl-divergence', '-ngl', '99', '--device', $llamaCard[$name])
            $same = ($out -match '^Same top p') -replace '.*?([\d.]+) .*', '$1'
            $kl = ($out -match '^Mean\s+KLD') -replace '.*?([\d.]+) .*', '$1'
            "batched $('{0:n2}' -f [double]"$same")% of 1020, KL $kl"
        }
    }

    # Where the time goes: the clocks while generating, the time the GPU works, and the time of each kernel.
    Write-Host 'clocks'
    if (Get-Command nvidia-smi -ErrorAction Ignore) {
        $details += '', 'Clocks while generating, median of several samples a second (state, core MHz, memory MHz, watts, % busy):', ''
        $runs = [ordered]@{ 'engine' = { Measure-Engine 'engine' 'generate' @('--prompt-len', '1', '-n', '512', '--repeat', '3') } }
        foreach ($name in $llama.Keys) { $runs[$name] = { Measure-Llama $name @('-p', '0', '-n', '512', '-r', '3') } }
        foreach ($name in $runs.Keys) {
            $smi = Start-ThreadJob {
                while ($true) {
                    nvidia-smi '--query-gpu=pstate,clocks.sm,clocks.mem,power.draw,utilization.gpu' '--format=csv,noheader,nounits'
                    Start-Sleep -Milliseconds 100
                }
            }
            try { $speed = Invoke-Part { Get-Middle (& $runs[$name]) } } finally { Stop-Job $smi }
            $lines = @(Receive-Job $smi -ErrorAction SilentlyContinue)
            Remove-Job $smi
            $samples = $lines | ForEach-Object { , ($_ -split ',\s*') } | Where-Object { $_.Count -eq 5 -and $_[4] -match '^\d' -and [int]$_[4] -gt 50 }
            Add-Content $log (@("`nclocks, $name") + $lines)
            $state = ($samples | ForEach-Object { $_[0] } | Group-Object | Sort-Object Count | Select-Object -Last 1).Name
            $middle = 1..4 | ForEach-Object { $i = $_; $v = $samples | ForEach-Object { $_[$i] -as [double] }; if ($v) { '{0:n0}' -f (Get-Middle $v) } else { '?' } }
            $details += "- ${name}: $state, $($middle -join ', ') at $(if ($speed -is [string]) { $speed } else { '{0:n0}' -f $speed }) tokens/s"
        }
    }
    Write-Host 'time per kernel'
    foreach ($name in 'engine', 'engine, one weight at a time') {
        $lines = Invoke-Part {
            $out = Use-Environment @{ DRAGGY_VULKAN_WITHOUT = $settings[$name] } {
                Invoke-Logged $Engine @('--backend', 'vulkan-graph', 'bench', $Model, '--prompt-len', '512', '-n', '64', '--repeat', '4', '--times', '--kernels')
            }
            $out[[array]::FindIndex([string[]]$out, [Predicate[string]] { $args[0] -match '^new prompt length: ' })..($out.Count - 1)]
        }
        $details += @('', "Time per kernel, $name, prompt of 512 and one generated token after it:", '```') + $lines + '```'
    }
    foreach ($run in @('prompt of 512', '-p', '512', '-n', '0', '-r', '24'), @('one generated token', '-p', '0', '-n', '64', '-r', '1')) {
        $lines = Invoke-Part {
            $out = Use-Environment @{ GGML_VK_PERF_LOGGER = '1' } {
                Invoke-Logged (Find-Program $LlamaVulkan 'llama-bench') (@('-m', $Model, '-ngl', '99', '-dev', $llamaCard[$first], '-ub', '512') + $run[1..($run.Count - 1)])
            }
            # One list per submitted batch. The first half may not have run at full clock.
            $lists = @()
            foreach ($line in $out) {
                if ($line -match '^Vulkan Timings') { $lists += , [ordered]@{} }
                elseif ($lists -and $line -match '^(.+): (\d+) x [\d.]+ us = ([\d.]+) us') { $lists[-1]["$($Matches[2]) x $($Matches[1])"] = [double]$Matches[3] / 1000 }
                elseif ($lists -and $line -match '^Total time: ([\d.]+) us') { $lists[-1]['all'] = [double]$Matches[1] / 1000 }
            }
            $kept = @($lists | Select-Object -Last ([math]::Ceiling($lists.Count / 2)))
            foreach ($key in $kept[-1].Keys) { '{0,9:n3} ms {1}' -f (Get-Middle @($kept | ForEach-Object { $_[$key] } | Where-Object { $null -ne $_ })), $key }
        }
        $details += @('', "Time per kernel, $first, $($run[0]):", '```') + $lines + '```'
    }
} catch {
    $failure = $_
} finally {
    Remove-Item $base -ErrorAction Ignore
    $table = @()
    if ($failure) { $table += '**Stopped before the end.** What was not measured is named as such.', '', '```', (Hide-Names "$failure"), '```', '' }
    if ($stop) { $table += 'The card was lost or a program crashed, so nothing more ran on it. Restart the PC before you try again.', '' }
    $table += '| | prompt 512, tokens/s | generation, tokens/s | same answers as llama.cpp on the CPU |', '| --- | --- | --- | --- |'
    foreach ($name in @($settings.Keys) + @($llama.Keys)) {
        $generation = if ($name -in @($settings.Keys)[1..9]) { 'as engine' } else { Format-Values $speeds.generate[$name] }
        $table += "| $name | $(Format-Values $speeds.prompt[$name]) | $generation | $($answers[$name] ?? 'not measured') |"
    }
    $table += '', "Medians of up to $Rounds round(s), and their range."
    if ($notes) { $table += @('', '```') + $notes + '```' }
    $table += ''
    foreach ($name in $llama.Keys) {
        $ratio = {
            param($what, $of)
            $a, $b = $speeds[$what][$of], $speeds[$what][$name]
            if ($a -and $b -and $a -isnot [string] -and $b -isnot [string]) { '{0:n2}' -f ((Get-Middle $a) / (Get-Middle $b)) } else { 'not measured' }
        }
        foreach ($of in $settings.Keys) {
            $generation = if ($of -eq 'engine') { ", generation $(& $ratio 'generate' $of)" }
            $table += "- $of / ${name}: prompt $(& $ratio 'prompt' $of)$generation"
        }
    }
    $table += ''
    $table += $settings.Keys | Where-Object { $backends[$_] } | ForEach-Object { "- ${_}: $($backends[$_] -replace '^backend: ')" }
    # The check at loading compares the kernels with the CPU and leaves out those that compute wrongly.
    $table += '', 'Largest differences the check at loading found, relative to the right values:', ''
    $engineLines = @(Get-Content $engineLog -ErrorAction Ignore)
    $checks = $engineLines | Select-String 'check: (.+?) differs by at most ([^\s,]+) .* (\d+) NaN' | ForEach-Object {
        $name, $most, $nans = $_.Matches[0].Groups[1, 2, 3].Value
        $most = [double]($most -replace 'inf', 'Infinity')
        [pscustomobject]@{ Name = $name; Kind = $name -replace ' \d+x\d+| to the cache$| plus residual$'; Most = $most; Wrong = $most -gt 0.05 -or $nans -ne '0' }
    }
    $table += $checks | Group-Object Kind | ForEach-Object { "- $($_.Name): $(($_.Group.Most | Measure-Object -Maximum).Maximum)" }
    $table += $checks | Where-Object Wrong | Group-Object Name | ForEach-Object { "- wrong: $($_.Name)" }
    $table += '', 'Milliseconds at loading, first and median. Drivers keep compiled kernels, so only the first run of all compiles them:', ''
    $table += $engineLines | Select-String '(?:kernels|load): (\d+) ms ((?:to|for) .*)' | ForEach-Object { , $_.Matches[0].Groups[1, 2].Value } |
        Group-Object { $_[1] } | ForEach-Object { $ms = @($_.Group | ForEach-Object { [int]$_[0] }); "- $($_.Name): $($ms[0]), $(Get-Middle $ms)" }
    $table += '', 'What the driver offers:', ''
    $table += $engineLines | Select-String 'workgroup matrices (fit|do not fit): .*' | ForEach-Object { "- $($_.Matches[0].Value)" } | Select-Object -Unique
    $table += $engineLines | Select-String ' WARN (.*)' | ForEach-Object { Hide-Names "- $($_.Matches[0].Groups[1].Value)" } | Select-Object -Unique
    $report = @("card: $smiLine", '') + $table + $details
    Set-Content $reportFile $report
    Write-Host ''
    $report
    Write-Host "`nThis report is also in $reportFile, and everything the programs printed in results.txt beside it."
}
if ($failure) {
    Write-Host "`nThe test stopped before the end: $(Hide-Names "$failure")"
    exit 1
}
