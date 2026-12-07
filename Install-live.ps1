param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Avoid an implicit Store install while merely probing launcher registrations.
Remove-Item Env:PYLAUNCHER_ALLOW_INSTALL -ErrorAction SilentlyContinue
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$probe = "import sys, sysconfig, tkinter, venv, ensurepip; assert sys.implementation.name=='cpython' and (3,11)<=sys.version_info[:2]<=(3,13) and sysconfig.get_platform()=='win-amd64' and not sysconfig.get_config_var('Py_GIL_DISABLED'); tkinter.Tcl(); print(sys.executable)"

function Test-Python($command, [string[]]$options) {
    try {
        $found = & $command @options -I -c $probe 2>$null
        if ($LASTEXITCODE -eq 0 -and $found -and (Test-Path -LiteralPath $found -PathType Leaf)) {
            return $found
        }
    } catch { }
}

function Find-Python {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    foreach ($minor in 13,12,11) {
        if ($launcher) {
            $found = Test-Python $launcher.Source @("-3.$minor")
            if ($found) { return $found }
        }
        foreach ($base in $env:LOCALAPPDATA, $env:ProgramFiles) {
            if (-not $base) { continue }
            foreach ($folder in "Programs\Python\Python3$minor", "Python3$minor", "Python\pythoncore-3.$minor-64") {
                $candidate = Join-Path $base "$folder\python.exe"
                if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                    $found = Test-Python $candidate
                    if ($found) { return $found }
                }
            }
        }
    }
    foreach ($command in Get-Command python.exe -All -ErrorAction SilentlyContinue) {
        if ($command.Source -like '*\Microsoft\WindowsApps\python.exe') { continue }
        $found = Test-Python $command.Source
        if ($found) { return $found }
    }
}

try {
    if (Test-Path -LiteralPath $venvPython) {
        $python = Test-Python $venvPython
        if (-not $python) { throw 'Existing .venv is incompatible. Rename .venv and run Install-live.cmd again.' }
    } else {
        $python = Find-Python
    }
    if ($CheckOnly) {
        if ($python) { Write-Host "Compatible runtime: $python"; exit 0 }
        Write-Host 'No compatible CPython 3.11-3.13 x64 with Tcl/Tk found.'
        exit 2
    }
    if (-not $python) {
        $manual = 'Install Python 3.13 x64 with Tcl/Tk from https://www.python.org/downloads/windows/ and run Install-live.cmd again.'
        if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) { throw $manual }
        Write-Host 'This app needs Python 3.11-3.13 x64. Installing Python 3.13 for the current user via winget.'
        & winget.exe install --exact --id Python.Python.3.13 --source winget --scope user --architecture x64 --accept-source-agreements --accept-package-agreements
        if ($LASTEXITCODE -ne 0) { throw "winget failed (exit $LASTEXITCODE). $manual" }
        $python = Find-Python
        if (-not $python) { throw "Python is not yet visible. Reopen Install-live.cmd. $manual" }
    }
    Write-Host "Using $python"
    if (-not (Test-Path -LiteralPath $venvPython)) {
        & $python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the project virtual environment.' }
    }
    & $venvPython -m pip install --only-binary=:all: -r requirements-live.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check the pip output above.' }
    & $venvPython setup_model.py
    if ($LASTEXITCODE -ne 0) { throw 'Model installation failed. See the message above, then retry.' }
    Write-Host 'Ready. Run Start-live.cmd.'
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
