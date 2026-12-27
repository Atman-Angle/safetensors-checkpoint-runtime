# PowerShell 7 on x64 Actions runners. Install outside the checkout.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$version = '1.0.0-rc3%2B59b6157b9'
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
    Install-MoonArchive "binaries/$version/moonbit-windows-x86_64.zip" 185E2D51D0E8F64FBD08B78927F5F3EF10C88B7207ADCB3771ECD3222EDAE1B2 $env:MOON_HOME
    Install-MoonArchive "cores/core-$version.zip" C296C4CC51AD9F683C655687C7675AF5AEE628D781F499FE08B64330D9DC01FF $lib
} else {
    Install-MoonArchive "binaries/$version/moonbit-linux-x86_64.tar.gz" 578DAE6DFA7ABB5D2A3E7C5072457DAEACFEB0AE025623A987A576D43CC10E74 $env:MOON_HOME
    Install-MoonArchive "cores/core-$version.tar.gz" 29B5DEB23D0DEEE17DFAC59F71A68E74DF41D5C6FC3A94A8029A50404C88C5E8 $lib
    Get-ChildItem -LiteralPath $bin -File | ForEach-Object { chmod +x $_.FullName }
    chmod +x "$bin/internal/tcc"
}
$env:PATH = $bin + [IO.Path]::PathSeparator + $env:PATH
moon -C "$lib/core" bundle --warn-list -a --all
moon -C "$lib/core" bundle --warn-list -a --target wasm-gc
"MOON_HOME=$env:MOON_HOME" >> $env:GITHUB_ENV
$bin >> $env:GITHUB_PATH
