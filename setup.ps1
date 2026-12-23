param([string]$PythonExe)

$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$([IO.Path]::GetFileName($Program)) exited with code $LASTEXITCODE. See the message above."
    }
}

function Find-Program {
    param([string]$Name, [string]$InstallHint)
    $command = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $command) { throw "$InstallHint Open a new PowerShell window after installing it." }
    return $command.Source
}

function Test-LocalOllama {
    $request = [Net.WebRequest]::Create('http://127.0.0.1:11434/api/version')
    $request.Proxy = $null
    $request.Timeout = 1500
    try {
        $response = $request.GetResponse()
        try { return $response.StatusCode -eq [Net.HttpStatusCode]::OK }
        finally { $response.Dispose() }
    } catch [Net.WebException] {
        return $false
    }
}

Push-Location -LiteralPath $PSScriptRoot
$previousOllamaHost = $env:OLLAMA_HOST
$previousNoCloud = $env:OLLAMA_NO_CLOUD
$previousHfTelemetry = $env:HF_HUB_DISABLE_TELEMETRY
$previousHfXet = $env:HF_HUB_DISABLE_XET
try {
    $venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $pythonCheck = "import platform, sys; sys.exit(0 if sys.version_info[:2] == (3, 11) and platform.machine().upper() == 'AMD64' else 'Use 64-bit Python 3.11 on Windows.')"
    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        $prefix = @()
        if ($PythonExe) {
            $basePython = (Get-Command $PythonExe -CommandType Application).Source
        } elseif (Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue) {
            $basePython = Find-Program 'py.exe' 'Install 64-bit Python 3.11.'
            $prefix = @('-3.11')
        } else {
            $basePython = Find-Program 'python.exe' 'Install 64-bit Python 3.11 or pass its path with -PythonExe.'
        }
        Invoke-Checked $basePython ($prefix + @('-c', $pythonCheck))
    }
    $node = Find-Program 'node.exe' 'Install Node.js 24 LTS.'
    $npm = Find-Program 'npm.cmd' 'Install Node.js 24 LTS with npm.'
    $ollama = Find-Program 'ollama.exe' 'Install Ollama for Windows.'
    Invoke-Checked $node @('-e', "const [major, minor] = process.versions.node.split('.').map(Number); if (!(major === 20 && minor >= 19 || major === 22 && minor >= 12 || major >= 23)) { console.error('Install Node.js 24 LTS for the Vite build.'); process.exit(1); }")

    if (-not (Test-Path -LiteralPath '.env' -PathType Leaf)) {
        Copy-Item -LiteralPath '.env.example' -Destination '.env'
    }
    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        Write-Host 'Creating the Python virtual environment'
        Invoke-Checked $basePython ($prefix + @('-m', 'venv', '.venv'))
    }
    Invoke-Checked $venvPython @('-c', $pythonCheck)
    Write-Host 'Installing pinned Python dependencies'
    Invoke-Checked $venvPython @('-m', 'ensurepip', '--upgrade')
    Invoke-Checked $venvPython @('-m', 'pip', 'install', '--disable-pip-version-check', '--only-binary=:all:', '-r', 'requirements.txt')

    Write-Host 'Building the React app'
    Invoke-Checked $npm @('ci', '--prefix', 'frontend', '--include=dev', '--no-audit', '--no-fund')
    Invoke-Checked $npm @('run', 'build', '--prefix', 'frontend')

    $modelCheck = @'
from backend.config import load_settings
from backend.generation.ollama import is_cloud_model
settings = load_settings()
name = settings.ollama_model.strip()
if settings.llm_provider != 'ollama' or not name or is_cloud_model(name):
    raise SystemExit('Set LLM_PROVIDER=ollama and choose a local OLLAMA_MODEL in .env.')
print(name)
'@
    $model = Invoke-Checked $venvPython @('-c', $modelCheck)
    if ($model -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_.:/-]*$') {
        throw 'OLLAMA_MODEL must be a local model name in .env.'
    }
    $env:HF_HUB_DISABLE_TELEMETRY = '1'
    $env:HF_HUB_DISABLE_XET = '1'
    Write-Host 'Downloading the three pinned CPU models'
    foreach ($module in @('backend.indexing.embeddings', 'backend.retrieval.reranker', 'backend.verification.nli')) {
        Invoke-Checked $venvPython @('-m', $module)
    }

    $env:OLLAMA_HOST = '127.0.0.1:11434'
    $env:OLLAMA_NO_CLOUD = '1'
    if (-not (Test-LocalOllama)) {
        Write-Host 'Starting Ollama on the loopback interface'
        $server = Start-Process -FilePath $ollama -ArgumentList 'serve' -WindowStyle Hidden -PassThru
        for ($attempt = 0; $attempt -lt 40; $attempt++) {
            if ($server.HasExited -or (Test-LocalOllama)) { break }
            Start-Sleep -Milliseconds 250
        }
        if (-not (Test-LocalOllama)) { throw 'Ollama did not start. Open Ollama for Windows and run setup again.' }
    }
    Write-Host "Downloading the local Ollama model $model"
    Invoke-Checked $ollama @('pull', $model)
    Write-Host 'Setup complete. Run .\start.bat and open http://localhost:8000/.'
} finally {
    $env:OLLAMA_HOST = $previousOllamaHost
    $env:OLLAMA_NO_CLOUD = $previousNoCloud
    $env:HF_HUB_DISABLE_TELEMETRY = $previousHfTelemetry
    $env:HF_HUB_DISABLE_XET = $previousHfXet
    Pop-Location
}
