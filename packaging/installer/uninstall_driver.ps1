<#
.SYNOPSIS
    Cleanly removes ONLY the LPSCam PlayStation 4 Camera WinUSB driver package
    (legacy_pscam_device.inf) and its local code-signing certificate from Windows.
.DESCRIPTION
    Locale-agnostic pnputil parser (works on English, Portuguese, and all Windows languages).
    Never removes WinUSB.sys or third-party device drivers.
#>
param(
    [string]$LogPath = (Join-Path $env:ProgramData 'LegacySensor\Logs\driver_uninstall.log')
)

$ErrorActionPreference = 'Stop'

$CertSubject = 'CN=Legacy PSCam Sensor Local Driver Signer'
$InfName     = 'legacy_pscam_device.inf'

function Write-Log([string]$Level, [string]$Message) {
    $ts = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
    $line = "[$ts] [$Level] $Message"
    Write-Host $line
    try {
        $dir = Split-Path -Path $LogPath -Parent
        if ($dir -and -not (Test-Path -LiteralPath $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
        }
        Add-Content -LiteralPath $LogPath -Value $line -Encoding UTF8
    } catch {}
}

try {
    $pnpExe = Join-Path $env:SystemRoot 'System32\pnputil.exe'
    $rawLines = & $pnpExe /enum-drivers 2>&1

    # Locale-agnostic block parser: capture any oemXX.inf and check if block references legacy_pscam_device.inf
    $currentOem = $null
    $matchedOems = New-Object System.Collections.Generic.List[string]
    $infPattern = [regex]::Escape($InfName)

    foreach ($lineObj in $rawLines) {
        $line = [string]$lineObj
        if ([string]::IsNullOrWhiteSpace($line)) {
            $currentOem = $null
            continue
        }
        if ($line -match '\b(oem\d+\.inf)\b') {
            $currentOem = $Matches[1].ToLowerInvariant()
            continue
        }
        if ($currentOem -and ($line -match "(?i)\b$infPattern\b")) {
            if (-not $matchedOems.Contains($currentOem)) {
                $matchedOems.Add($currentOem)
            }
        }
    }

    if ($matchedOems.Count -eq 0) {
        Write-Log 'INFO' "No published $InfName packages found in Windows DriverStore."
    } else {
        foreach ($oem in $matchedOems) {
            Write-Log 'INFO' "Removing driver package $oem ($InfName)..."
            $out = (& $pnpExe /delete-driver $oem /uninstall 2>&1 | Out-String).Trim()
            $rc = $LASTEXITCODE
            Write-Log 'INFO' "pnputil /delete-driver $oem exit=$rc output=$out"
        }
    }

    Write-Log 'INFO' "Removing local driver signer certificates ($CertSubject)..."
    foreach ($store in @('Cert:\LocalMachine\My', 'Cert:\LocalMachine\Root', 'Cert:\LocalMachine\TrustedPublisher')) {
        Get-ChildItem -Path $store -ErrorAction SilentlyContinue |
            Where-Object { $_.Subject -eq $CertSubject } |
            ForEach-Object {
                # The private key goes too (only the My store can hold one)
                if ($store -like '*\My') { Remove-Item -Path "$store\$($_.Thumbprint)" -DeleteKey -Force -ErrorAction SilentlyContinue }
                else { Remove-Item -Path "$store\$($_.Thumbprint)" -Force -ErrorAction SilentlyContinue }
            }
    }

    Write-Log 'INFO' 'LPSCam WinUSB driver cleanup completed.'
    exit 0
} catch {
    Write-Log 'ERROR' $_.Exception.Message
    exit 1
}
