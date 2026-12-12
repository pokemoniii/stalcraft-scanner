# STALCRAFT SCANNER Windows Installer
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$installDir = "C:\stalcraft-scanner"
$zipPath = "$env:TEMP\stalcraft-scanner.zip"
$extractTmp = "$env:TEMP\stalcraft-scanner-extract"

function Find-WorkingPython {
    $candidates = @()

    $globPaths = @(
        "C:\Python3*\python.exe",
        "C:\Program Files\Python3*\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe"
    )
    foreach ($pattern in $globPaths) {
        $found = Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
        foreach ($f in $found) { $candidates += $f.FullName }
    }

    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -and ($cmd.Source -notlike "*WindowsApps*")) {
        $candidates += $cmd.Source
    }

    foreach ($exe in ($candidates | Select-Object -Unique)) {
        try {
            $ok = & $exe -c "import sys; print('OK' if sys.version_info >= (3, 10) else 'OLD')" 2>$null
            if ($ok -eq "OK") {
                return $exe
            }
        } catch {}
    }
    return $null
}

Write-Host "=== STALCRAFT SCANNER Installer ===" -ForegroundColor Cyan

# 1. Check or install Python 3.12
$py = Find-WorkingPython
if (-not $py) {
    Write-Host "[1/5] Python 3.10+ not found. Downloading Python 3.12.8 from python.org..." -ForegroundColor Yellow
    $pyInstaller = "$env:TEMP\python-3.12.8-amd64.exe"
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe" -OutFile $pyInstaller
    Write-Host "Installing Python 3.12.8 to C:\Python312 (~30 sec)..." -ForegroundColor Yellow
    $proc = Start-Process -FilePath $pyInstaller -ArgumentList "/quiet InstallAllUsers=0 TargetDir=C:\Python312 PrependPath=1 Include_pip=1 Include_test=0" -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        throw "Python installer failed with exit code $($proc.ExitCode)."
    }
    $py = Find-WorkingPython
    if (-not $py) {
        throw "Python installed, but python.exe was not found. Restart PowerShell and retry."
    }
}
Write-Host "[1/5] Using Python: $py" -ForegroundColor Green

# 2. Download repository archive from GitHub
Write-Host "[2/5] Downloading STALCRAFT SCANNER from GitHub..." -ForegroundColor Yellow
Invoke-WebRequest -Uri "https://github.com/pokemoniii/stalcraft-scanner/archive/refs/heads/main.zip" -OutFile $zipPath

if (Test-Path $extractTmp) { Remove-Item $extractTmp -Recurse -Force }
Expand-Archive -Path $zipPath -DestinationPath $extractTmp -Force

if (-not (Test-Path $installDir)) {
    New-Item -ItemType Directory -Path $installDir -Force | Out-Null
}
Copy-Item -Path "$extractTmp\stalcraft-scanner-main\*" -Destination $installDir -Recurse -Force
Set-Location $installDir
Write-Host "[2/5] Extracted to $installDir" -ForegroundColor Green

# 3. Create virtual environment
$venvPy = Join-Path $installDir ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "[3/5] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    & $py -m venv .venv
}
if (-not (Test-Path $venvPy)) {
    throw "Failed to create .venv."
}
Write-Host "[3/5] Virtual environment ready." -ForegroundColor Green

# 4. Install dependencies
Write-Host "[4/5] Installing dependencies (first run takes 1-3 minutes)..." -ForegroundColor Yellow
& $venvPy -m pip install --upgrade pip
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "NVIDIA GPU detected - installing PyTorch with CUDA support..." -ForegroundColor Cyan
    & $venvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
}
& $venvPy -m pip install -r requirements.txt
Write-Host "[4/5] Dependencies installed." -ForegroundColor Green

# 5. Launch application
Write-Host "[5/5] Launching STALCRAFT SCANNER..." -ForegroundColor Green
& $venvPy main.py
