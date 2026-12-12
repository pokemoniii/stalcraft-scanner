$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$installDir = "C:\stalcraft-scanner"
$zipPath = "$env:TEMP\stalcraft-scanner.zip"
$extractTmp = "$env:TEMP\stalcraft-scanner-extract"

function Find-WorkingPython {
    $candidates = @()

    # 1. Явные пути установки
    $globPaths = @(
        "C:\Python3*\python.exe",
        "C:\Program Files\Python3*\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe"
    )
    foreach ($pattern in $globPaths) {
        $found = Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
        foreach ($f in $found) { $candidates += $f.FullName }
    }

    # 2. Из PATH (исключая заглушку Microsoft Store WindowsApps)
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

Write-Host "=== Установка STALCRAFT SCANNER ===" -ForegroundColor Cyan

# 1. Проверка / установка Python 3.12
$py = Find-WorkingPython
if (-not $py) {
    Write-Host "[1/5] Рабочий Python 3.10+ не найден. Скачиваю Python 3.12.8 с python.org..." -ForegroundColor Yellow
    $pyInstaller = "$env:TEMP\python-3.12.8-amd64.exe"
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe" -OutFile $pyInstaller
    Write-Host "Устанавливаю Python 3.12.8 в C:\Python312 (это займёт ~30 сек)..." -ForegroundColor Yellow
    $proc = Start-Process -FilePath $pyInstaller -ArgumentList "/quiet InstallAllUsers=0 TargetDir=C:\Python312 PrependPath=1 Include_pip=1 Include_test=0" -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        throw "Не удалось установить Python (код выхода: $($proc.ExitCode))."
    }
    $py = Find-WorkingPython
    if (-not $py) {
        throw "Python установился, но python.exe не найден. Перезапустите PowerShell и повторите."
    }
}
Write-Host "[1/5] Используется Python: $py" -ForegroundColor Green

# 2. Скачивание проекта с GitHub
Write-Host "[2/5] Скачиваю STALCRAFT SCANNER с GitHub..." -ForegroundColor Yellow
Invoke-WebRequest -Uri "https://github.com/pokemoniii/stalcraft-scanner/archive/refs/heads/main.zip" -OutFile $zipPath

if (Test-Path $extractTmp) { Remove-Item $extractTmp -Recurse -Force }
Expand-Archive -Path $zipPath -DestinationPath $extractTmp -Force

if (-not (Test-Path $installDir)) {
    New-Item -ItemType Directory -Path $installDir -Force | Out-Null
}
# Копируем файлы поверх (сохраняя существующую .venv, если она уже есть)
Copy-Item -Path "$extractTmp\stalcraft-scanner-main\*" -Destination $installDir -Recurse -Force
Set-Location $installDir
Write-Host "[2/5] Проект распакован в $installDir" -ForegroundColor Green

# 3. Создание виртуального окружения
$venvPy = Join-Path $installDir ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "[3/5] Создаю виртуальное окружение .venv..." -ForegroundColor Yellow
    & $py -m venv .venv
}
if (-not (Test-Path $venvPy)) {
    throw "Не удалось создать виртуальное окружение .venv."
}
Write-Host "[3/5] Виртуальное окружение готово." -ForegroundColor Green

# 4. Установка зависимостей
Write-Host "[4/5] Устанавливаю зависимости (при первом запуске займёт 1-3 минуты)..." -ForegroundColor Yellow
& $venvPy -m pip install --upgrade pip
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "Обнаружена видеокарта NVIDIA — ставлю PyTorch с поддержкой CUDA..." -ForegroundColor Cyan
    & $venvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
}
& $venvPy -m pip install -r requirements.txt
Write-Host "[4/5] Зависимости установлены." -ForegroundColor Green

# 5. Запуск приложения
Write-Host "[5/5] Запускаю STALCRAFT SCANNER..." -ForegroundColor Green
& $venvPy main.py
