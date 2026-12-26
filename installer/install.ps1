<#
Installs bytx for the current Windows user, or upgrades it in place, and never
touches the library (~\bytx). bytx-setup.exe (setup.iss) runs this. By hand:

    powershell -ExecutionPolicy Bypass -File install.ps1 [-WithOllama]

Users have Windows PowerShell 5.1. It needs this file's UTF-8 BOM to read the
Bangla text, and the BOM is why `irm ... | iex` can't run it.
#>
param(
    [string]$Package = 'bytx-transcribe',  # or the path of a wheel, to test one
    [switch]$WithOllama,
    [switch]$NoPause  # bytx-setup.exe shows the failure in its own window
)

$ErrorActionPreference = 'Stop'
$log = "$env:TEMP\bytx-install.log"
Start-Transcript $log | Out-Null
# uv prints paths as UTF-8; the default code page garbles a Bangla user name.
[Console]::OutputEncoding = [Text.Encoding]::UTF8

# Installers put their folder on PATH in the registry, which a running process doesn't see.
function Update-Path {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' +
        [Environment]::GetEnvironmentVariable('Path', 'User')
}

try {
    # Upgrading files that are in use would leave a half-installed bytx.
    if (Get-Process bytx -ErrorAction SilentlyContinue) { throw 'bytx is running. Close its window first.' }

    Update-Path
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        # In its own process, because this script calls `exit` when it fails.
        powershell -NoProfile -ExecutionPolicy Bypass -Command `
            "[Net.ServicePointManager]::SecurityProtocol = 'Tls12'; irm https://astral.sh/uv/install.ps1 | iex"
        if ($LASTEXITCODE -ne 0) { throw "Installing uv failed (exit code $LASTEXITCODE)" }
        Update-Path
    }

    $spec = $Package
    if ((Get-Command nvidia-smi -ErrorAction SilentlyContinue) -and (nvidia-smi -L | Select-String '^GPU ')) {
        $spec = "${Package}[gpu]"
    }
    uv tool install --upgrade --python 3.12 $spec
    if ($LASTEXITCODE -ne 0) { throw "Installing $spec failed (exit code $LASTEXITCODE)" }
    $bytx = Join-Path (uv tool dir --bin) 'bytx.exe'

    if ($WithOllama) {
        if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
            # Downloads OllamaSetup.exe, checks its signature and runs it silently.
            [Net.ServicePointManager]::SecurityProtocol = 'Tls12'
            irm https://ollama.com/install.ps1 | iex
            Update-Path
        }
        # `ollama list` starts Ollama if needed. `bytx setup` skips the Q&A models while it isn't answering.
        # Don't pipe it: the server it starts would hold the pipe open and this script would never end.
        foreach ($try in 1..12) {
            ollama list
            if ($LASTEXITCODE -eq 0) { break }
            Start-Sleep 5
        }
        if ($LASTEXITCODE -ne 0) { throw 'Ollama did not start' }
    }

    # The pipe puts its messages in the log; the download progress still goes straight to the window.
    & $bytx setup | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "bytx setup failed (exit code $LASTEXITCODE)" }

    # Not WScript.Shell: it can't store a path with Bangla letters. This API edits a file that exists.
    $shell = New-Object -ComObject Shell.Application
    foreach ($folder in 'Desktop', 'Programs') {
        $dir = [Environment]::GetFolderPath($folder)
        New-Item -Force "$dir\bytx.lnk" | Out-Null
        $link = $shell.NameSpace($dir).ParseName('bytx.lnk').GetLink
        $link.Path = $bytx
        $link.Arguments = 'serve'
        $link.Save()
    }
    Write-Host "`nbytx ইনস্টল হয়েছে। / bytx is installed." -ForegroundColor Green
} catch {
    Write-Host "`n$_" -ForegroundColor Red
    Write-Host "bytx ইনস্টল করা যায়নি। ইন্টারনেট দেখে আবার চেষ্টা করুন। কারণ লেখা আছে এখানে: $log" -ForegroundColor Red
    Write-Host "bytx was not installed. Check your internet connection and try again. Details: $log" -ForegroundColor Red
    Stop-Transcript | Out-Null
    if (-not $NoPause) {
        Write-Host "`nবন্ধ করতে যেকোনো কী চাপুন / Press any key to close"
        [void][Console]::ReadKey($true)
    }
    exit 1
}
Stop-Transcript | Out-Null
