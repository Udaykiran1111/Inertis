# Turns on the tracked commit check in .githooks for this clone. Run once: powershell -ExecutionPolicy Bypass -File scripts\install_hooks.ps1
Set-Location (Join-Path $PSScriptRoot "..")
git config core.hooksPath .githooks
if ((git config core.hooksPath) -eq ".githooks") { "Commit check is on." } else { "Could not turn on the commit check."; exit 1 }
