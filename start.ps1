#requires -Version 7
<#
Builds draggy-engine in release mode and starts it.

Usage: ./start.ps1 [--backend cpu|cuda|vulkan|vulkan-graph|auto] [--no-build] [engine args...]

Everything else goes to the engine unchanged. With no engine args it runs `chat`.

  ./start.ps1                                   chat with the first model in the library
  ./start.ps1 --backend auto                    pick the best GPU backend
  ./start.ps1 chat .local/models/smollm2-Q8_0.gguf --plain
  ./start.ps1 run .local/models/smollm2-Q8_0.gguf -p "Hello" -n 32
  ./start.ps1 probe
#>
$ErrorActionPreference = 'Stop'

$backend = $null
$build = $true
$engineArgs = [System.Collections.Generic.List[string]]::new()
for ($i = 0; $i -lt $args.Count; $i++) {
    switch ($args[$i]) {
        '--backend' {
            if (++$i -ge $args.Count) { throw '--backend needs a value' }
            $backend = $args[$i]
        }
        '--no-build' { $build = $false }
        default { $engineArgs.Add([string]$args[$i]) }
    }
}
if ($backend -and $backend -notin 'cpu', 'cuda', 'vulkan', 'vulkan-graph', 'auto' -and $backend -notmatch '^((cuda|vulkan):\d+|vulkan-graph:.+)$') {
    throw "Invalid backend '$backend'. Use cpu, cuda, vulkan, vulkan-graph or auto, or add a card as in cuda:N, vulkan:N and vulkan-graph:N. vulkan-graph also takes a part of the card's name."
}

# The folder and PATH belong to the whole PowerShell session, so they go back to what they were.
$path = $env:PATH
Push-Location $PSScriptRoot
try {
    $cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
    if (($env:PATH -split [IO.Path]::PathSeparator) -notcontains $cargoBin) {
        $env:PATH += "$([IO.Path]::PathSeparator)$cargoBin"
    }

    if ($build) {
        if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
            throw 'cargo not found. Install Rust from https://rustup.rs'
        }
        cargo build --release -p infer-cli
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    $exe = Join-Path $PSScriptRoot 'target\release\draggy-engine.exe'
    if (-not (Test-Path $exe)) {
        throw "Binary not found at $exe. Run without --no-build."
    }

    if ($engineArgs.Count -eq 0) { $engineArgs.Add('chat') }
    if ($backend) { $engineArgs.InsertRange(0, [string[]]('--backend', $backend)) }

    if ($MyInvocation.ExpectingInput) {
        $input | & $exe @engineArgs
    } else {
        & $exe @engineArgs
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
    $env:PATH = $path
}
