# Push this project to GitHub (PowerShell).
#
# Prerequisites:
#   1) Install Git: https://git-scm.com/download/win  (restart terminal after install)
#   2) Create repo on GitHub if needed (can be empty): https://github.com/new
#   3) Sign in when prompted (Git Credential Manager or PAT)
#
# Usage:
#   cd c:\Users\hites\news_sentiment_project\news_sentiment_engine
#   powershell -ExecutionPolicy Bypass -File .\scripts\push_to_github.ps1

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

$RemoteUrl = "https://github.com/Hitesh-59/News-Sentiment-Engine-.git"

if (Test-Path ".env") {
    Write-Host "OK: .env is ignored by git (.gitignore) and will not be uploaded." -ForegroundColor Green
}

function Invoke-Git {
    $g = Get-Command git -ErrorAction SilentlyContinue
    if ($g) { & git @args; return }
    $exe = "C:\Program Files\Git\bin\git.exe"
    if (Test-Path $exe) { & $exe @args; return }
    throw "Git not found. Install Git for Windows and restart PowerShell."
}

if (-not (Test-Path ".git")) {
    Write-Host "Initializing repository..."
    Invoke-Git init
    Invoke-Git branch -M main
}

Invoke-Git add -A
$changes = Invoke-Git status --porcelain
if ([string]::IsNullOrWhiteSpace($changes)) {
    Write-Host "Nothing to commit (already clean)." -ForegroundColor Yellow
} else {
    Invoke-Git commit -m "Initial commit: News Sentiment Trading Signal Engine"
}

$remotes = Invoke-Git remote
if ($remotes -match "origin") {
    Invoke-Git remote set-url origin $RemoteUrl
} else {
    Invoke-Git remote add origin $RemoteUrl
}

Write-Host ""
Write-Host "Pushing to: $RemoteUrl" -ForegroundColor Cyan
Write-Host "Complete GitHub sign-in if a window or prompt appears." -ForegroundColor Cyan
Invoke-Git push -u origin main

Write-Host "Done." -ForegroundColor Green
