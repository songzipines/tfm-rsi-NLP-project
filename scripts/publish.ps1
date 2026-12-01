# Run from PowerShell: .\scripts\publish.ps1
# Creates a PUBLIC repository and pushes the prepared main branch.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$repoName = 'tfm-rsi-NLP-project'

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw 'GitHub CLI is required. Install it with: winget install --id GitHub.cli'
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'Git is required. Install Git for Windows first.'
}

# This request confirms both network access and the actual authenticated account.
$account = & gh api user --jq .login
if ($LASTEXITCODE -ne 0 -or -not $account) {
    throw 'Cannot reach GitHub with this login. Check the network, run gh auth login --hostname github.com --git-protocol https --web, then rerun this script.'
}
$account = $account.Trim()
$repoFullName = "$account/$repoName"
Write-Host "Publishing PUBLIC repository: $repoFullName"

if (-not (Test-Path -LiteralPath (Join-Path $projectRoot '.git'))) {
    throw 'The prepared local Git repository is missing.'
}
$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0) { throw 'Cannot read Git status.' }
if ($dirty) { throw 'There are uncommitted changes. Review and commit them before publishing.' }

# Bind Git to the same GitHub CLI login; do not put a token in the remote URL.
& gh auth setup-git --hostname github.com
if ($LASTEXITCODE -ne 0) { throw 'GitHub Git authentication setup failed.' }
$savedErrorPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    $repoInfoJson = & gh api "repos/$repoFullName" 2>$null
    $repoExists = $LASTEXITCODE -eq 0
} finally {
    $ErrorActionPreference = $savedErrorPreference
}
if ($repoExists) {
    $repoInfo = $repoInfoJson | ConvertFrom-Json
    if ($repoInfo.private) {
        throw 'An existing private repository has this name. This script will not change its visibility.'
    }
    Write-Host 'The public repository already exists; continuing with a normal push.'
} else {
    & gh repo create $repoFullName --public --description 'NLP course project: TFM pipeline optimization with LLMs and RSI; includes TabArena v0.1 and TALENT dataset-250115.'
    if ($LASTEXITCODE -ne 0) { throw 'Repository creation failed. No push was attempted.' }
}

$remoteUrl = "https://github.com/$repoFullName.git"
$remoteNames = @(& git remote)
if ($LASTEXITCODE -ne 0) { throw 'Cannot read Git remotes.' }
if ($remoteNames -contains 'origin') {
    $currentRemote = & git remote get-url origin
    if ($LASTEXITCODE -ne 0) { throw 'Cannot read the origin URL.' }
    if ($currentRemote.Trim() -ne $remoteUrl) {
        throw "Existing origin differs from $remoteUrl. Review it before continuing."
    }
} else {
    & git remote add origin $remoteUrl
    if ($LASTEXITCODE -ne 0) { throw 'Could not add the origin remote.' }
}

& git -c core.longpaths=true push --set-upstream origin main
if ($LASTEXITCODE -ne 0) {
    throw 'Push failed. This script never force-pushes; after resolving the reported error, rerun it.'
}

# Fetch the newly published branch and compare exact commit identities.
& git fetch origin main
if ($LASTEXITCODE -ne 0) { throw 'Push completed, but remote verification failed.' }
$localHead = & git rev-parse HEAD
$remoteHead = & git rev-parse origin/main
if ($localHead -ne $remoteHead) { throw 'Local and remote main commits differ.' }

Write-Host "Repository: https://github.com/$repoFullName"
Write-Host "Download ZIP: https://github.com/$repoFullName/archive/refs/heads/main.zip"
Write-Host 'Publish verified: remote main matches the prepared local commit.'
