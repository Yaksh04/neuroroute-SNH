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

function Test-NoKey([string]$Patterns, [string]$Tree = '', [switch]$Index, [switch]$Perl, [string[]]$Pathspec = @()) {
    $regexMode = if ($Perl) { '--perl-regexp' } else { '--extended-regexp' }
    $grepArgs = @('grep', '--quiet', '--text', $regexMode, '--ignore-case', '-f', $Patterns)
    if ($Index) { $grepArgs += '--cached' }
    if ($Tree) { $grepArgs += $Tree }
    & git @gitArgs @grepArgs -- @Pathspec 1>$null 2>$null
    return $LASTEXITCODE -eq 1
}

function Write-ExemptKeyWarnings([string]$Patterns, [string[]]$Pathspec) {
    $seen = @{}
    foreach ($index in @($false, $true)) {
        $grepArgs = @('grep', '--line-number', '--only-matching', '--null', '--text', '--perl-regexp', '--ignore-case', '-f', $Patterns)
        if ($index) { $grepArgs += '--cached' }
        # The lookahead in the pattern verifies the value while matching only the field name.
        $hits = @(& git @gitArgs @grepArgs -- @Pathspec 2>$null)
        foreach ($hit in $hits) {
            if ($hit -match '^([^\x00]+)\x00([0-9]+)\x00api_key$') {
                $location = '{0}:{1}' -f $Matches[1], $Matches[2]
                if (-not $seen.ContainsKey($location)) {
                    $seen[$location] = $true
                    Write-Output "WARN API-key literal in exempt test path $location"
                }
            }
        }
    }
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
    $patternId = [guid]::NewGuid().ToString('N')
    $providerPatterns = Join-Path $scratch "submission-provider-patterns-$patternId"
    $literalPattern = Join-Path $scratch "submission-literal-pattern-$patternId"
    $providerPatternText = @'
(^|[^[:alnum:]_-])gsk_[[:alnum:]_-]{20,}
(^|[^[:alnum:]_-])AIza[[:alnum:]_-]{30,}
(^|[^[:alnum:]_-])sk-[[:alnum:]_-]{20,}
'@
    $literalPatternText = @'
\bapi_key(?=[[:space:]]*=[[:space:]]*("[^"]+"|'[^']+'))
'@
    $testPaths = @(':(top,icase,glob)tests/**', ':(top,icase)*fixture*', ':(top,icase)*mock*')
    $sourcePaths = @($testPaths | ForEach-Object { $_.Replace(':(top,', ':(top,exclude,') })
    try {
        [System.IO.File]::WriteAllText($providerPatterns, $providerPatternText.Replace("`r`n", "`n") + "`n", [System.Text.Encoding]::ASCII)
        [System.IO.File]::WriteAllText($literalPattern, $literalPatternText + "`n", [System.Text.Encoding]::ASCII)
        $worktreeSafe = Test-NoKey $providerPatterns
        $indexSafe = Test-NoKey $providerPatterns -Index
        $sourceWorktreeSafe = Test-NoKey $literalPattern -Perl -Pathspec $sourcePaths
        $sourceIndexSafe = Test-NoKey $literalPattern -Index -Perl -Pathspec $sourcePaths
        Show-Check ($worktreeSafe -and $indexSafe -and $sourceWorktreeSafe -and $sourceIndexSafe) 'No API-key patterns in tracked files'
        Write-ExemptKeyWarnings $literalPattern $testPaths

        $commits = @(& git @gitArgs rev-list --all --reflog HEAD 2>$null)
        $historySafe = $LASTEXITCODE -eq 0 -and $commits.Count -gt 0
        foreach ($commit in $commits) {
            $providersSafe = Test-NoKey $providerPatterns $commit
            $sourceSafe = Test-NoKey $literalPattern $commit -Perl -Pathspec $sourcePaths
            if (-not ($providersSafe -and $sourceSafe)) {
                $historySafe = $false
            }
        }
        Show-Check $historySafe 'No API-key patterns in Git history'
    } finally {
        Remove-Item -LiteralPath $providerPatterns, $literalPattern -ErrorAction SilentlyContinue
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
