[CmdletBinding()]
param()

$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$safePath = $repo.Replace('\', '/')
$gitArgs = @('--no-optional-locks', '-c', "safe.directory=$safePath", '-C', $repo)
$script:failureCount = 0

function Show-Check([bool]$Passed, [string]$Name) {
    if ($Passed) {
        Write-Output "PASS $Name"
    } else {
        $script:failureCount++
        Write-Output "FAIL $Name"
    }
}

function Test-NoKey([string]$Patterns, [string]$Tree = '', [switch]$Index) {
    $grepArgs = @('grep', '--quiet', '--text', '--extended-regexp', '--ignore-case', '-f', $Patterns)
    if ($Index) { $grepArgs += '--cached' }
    if ($Tree) { $grepArgs += $Tree }
    & git @gitArgs @grepArgs -- 1>$null 2>$null
    return $LASTEXITCODE -eq 1
}

function Test-ReadmeLinks([string]$Markdown) {
    $outsideFences = [regex]::Replace($Markdown, '(?ms)^ {0,3}(`{3,}|~{3,})[^\r\n]*\r?\n.*?^ {0,3}\1[ \t]*\r?$', '')
    $inline = @'
\][ \t]*\([ \t]*(?:<(?<target>[^>\r\n]+)>|(?<target>(?:\\[()]|[^\\\s()]|\([^()\r\n]*\))+))(?:[ \t]+(?:"[^"\r\n]*"|'[^'\r\n]*'|\([^\r\n)]*\)))?[ \t]*\)
'@
    $reference = '(?m)^ {0,3}\[[^\]\r\n]+\]:[ \t]*(?:<(?<target>[^>]+)>|(?<target>[^\s]+))'
    foreach ($pattern in @($inline, $reference)) {
        foreach ($match in [regex]::Matches($outsideFences, $pattern)) {
            $target = $match.Groups['target'].Value
            if ($target -match '^(?:[a-z][a-z0-9+.-]*:|//|#)') { continue }
            $relative = [uri]::UnescapeDataString(($target -split '[#?]', 2)[0]) -replace '\\([()])', '$1'
            $relative = $relative.TrimStart('/')
            if ($relative -and -not (Test-Path -LiteralPath (Join-Path $repo $relative))) { return $false }
        }
    }
    return $true
}

Push-Location -LiteralPath $repo
try {
    $changes = @(& git @gitArgs status --porcelain --untracked-files=all 2>$null)
    Show-Check ($LASTEXITCODE -eq 0 -and $changes.Count -eq 0) 'Git working tree is clean'

    $tracked = @(& git @gitArgs ls-files -- '.env' ':(glob)**/.env' ':(glob)data/cache*' ':(glob)data/cache*/**' 2>$null)
    Show-Check ($LASTEXITCODE -eq 0 -and $tracked.Count -eq 0) '.env and data/cache* are untracked'

    $scratch = Join-Path $repo '.cache'
    New-Item -ItemType Directory -Force -Path $scratch | Out-Null
    $patternFile = Join-Path $scratch ('submission-patterns-' + [guid]::NewGuid().ToString('N'))
    $patternText = @'
(^|[^[:alnum:]_-])gsk_[[:alnum:]_-]{20,}
(^|[^[:alnum:]_-])AIza[[:alnum:]_-]{30,}
(^|[^[:alnum:]_-])sk-[[:alnum:]_-]{20,}
(^|[^[:alnum:]_])api_key[[:space:]]*=[[:space:]]*("[^"]+"|'[^']+')
'@
    try {
        [System.IO.File]::WriteAllText($patternFile, $patternText.Replace("`r`n", "`n") + "`n", [System.Text.Encoding]::ASCII)
        $worktreeSafe = Test-NoKey $patternFile
        $indexSafe = Test-NoKey $patternFile -Index
        Show-Check ($worktreeSafe -and $indexSafe) 'No API-key patterns in tracked files'

        $commits = @(& git @gitArgs rev-list --all --reflog HEAD 2>$null)
        $historySafe = $LASTEXITCODE -eq 0 -and $commits.Count -gt 0
        foreach ($commit in $commits) {
            if (-not (Test-NoKey $patternFile $commit)) {
                $historySafe = $false
                break
            }
        }
        Show-Check $historySafe 'No API-key patterns in Git history'
    } finally {
        Remove-Item -LiteralPath $patternFile -ErrorAction SilentlyContinue
    }

    $python = Join-Path $repo '.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        $python = (Get-Command python -ErrorAction SilentlyContinue).Source
    }
    $testEnv = @{
        NEUROROUTE_MOCK = '1'
        HF_HUB_OFFLINE = '1'
        TRANSFORMERS_OFFLINE = '1'
        PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
        MPLCONFIGDIR = (Join-Path $scratch 'matplotlib')
    }
    $previous = @{}
    foreach ($name in $testEnv.Keys) {
        $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $testEnv[$name], 'Process')
    }
    try {
        if ($python) {
            $testTemp = Join-Path $scratch ('pytest-submission-' + [guid]::NewGuid().ToString('N'))
            & $python -X utf8 -B -m pytest -q -p no:cacheprovider --basetemp $testTemp 1>$null 2>$null
            Show-Check ($LASTEXITCODE -eq 0) 'pytest passes offline'
            & $python -m ruff check --no-cache . 1>$null 2>$null
            Show-Check ($LASTEXITCODE -eq 0) 'Ruff passes'
        } else {
            Show-Check $false 'pytest passes offline (Python unavailable)'
            Show-Check $false 'Ruff passes (Python unavailable)'
        }
    } finally {
        foreach ($name in $previous.Keys) {
            [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
        }
    }

    $required = @(
        'README.md', 'LICENSE', 'docs/results_table.md',
        'results/summary.csv', 'results/summary.md',
        'results/document-routing-2026-12-08/summary.csv',
        'results/document-routing-2026-12-08/summary.md',
        'results/demo-query-live.jsonl', 'results/demo-document-trace.json',
        'results/demo-tricky-trace.json'
    )
    $missing = @($required | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
    Show-Check ($missing.Count -eq 0) 'Documentation, summaries, and replay traces exist'
    $hasReadme = Test-Path -LiteralPath 'README.md' -PathType Leaf
    [string]$readme = if ($hasReadme) { Get-Content -LiteralPath 'README.md' -Raw -Encoding UTF8 } else { '' }
    Show-Check ($hasReadme -and -not $readme.Contains('VERIFY BEFORE SUBMITTING')) 'README license fields are verified'
    Show-Check ($hasReadme -and (Test-ReadmeLinks $readme)) 'README relative links resolve'
} finally {
    Pop-Location
}

if ($script:failureCount -gt 0) { exit 1 }
exit 0
