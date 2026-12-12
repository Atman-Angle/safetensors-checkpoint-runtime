# PowerShell 7 on x64 Actions runners. Install outside the checkout.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$version = '1.0.0-rc1%2B3c0520448'
$env:MOON_HOME = Join-Path $env:RUNNER_TEMP 'moonbit'
$bin = Join-Path $env:MOON_HOME 'bin'
$lib = Join-Path $env:MOON_HOME 'lib'
New-Item -ItemType Directory -Path $lib | Out-Null

function Install-MoonArchive($relative, $hash, $destination) {
    $archive = Join-Path $env:RUNNER_TEMP (Split-Path $relative -Leaf)
    Invoke-WebRequest "https://cli.moonbitlang.com/$relative" -OutFile $archive -MaximumRetryCount 2
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $hash) {
        throw "SHA-256 mismatch for $relative"
    }
    tar -xf $archive -C $destination
}

if ($IsWindows) {
    Install-MoonArchive "binaries/$version/moonbit-windows-x86_64.zip" 6F2D0B32A2327DECBCEE14B39BD037C831AB055B6FAF5BB9D1AFE5DB28FDA0AB $env:MOON_HOME
    Install-MoonArchive "cores/core-$version.zip" 77E1B9C73A9ABA7BFA7A5C06687BA7AB2335305C8328E168BDC25D9F6237A08C $lib
} else {
    Install-MoonArchive "binaries/$version/moonbit-linux-x86_64.tar.gz" 113527A9037FE12E463E6AC1E7698116BF703730243096328E4AC7E2774307C0 $env:MOON_HOME
    Install-MoonArchive "cores/core-$version.tar.gz" A3F7D82F1195E28AD9AAD7B9B8B4CBCA490CBF8146B306A376EA3BEBA4173751 $lib
    Get-ChildItem -LiteralPath $bin -File | ForEach-Object { chmod +x $_.FullName }
    chmod +x "$bin/internal/tcc"
}
$env:PATH = $bin + [IO.Path]::PathSeparator + $env:PATH
moon -C "$lib/core" bundle --warn-list -a --all
moon -C "$lib/core" bundle --warn-list -a --target wasm-gc
"MOON_HOME=$env:MOON_HOME" >> $env:GITHUB_ENV
$bin >> $env:GITHUB_PATH
