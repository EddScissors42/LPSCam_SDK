<#
.SYNOPSIS
    Installs the PlayStation 4 Camera WinUSB driver (legacy_pscam_device.inf) and
    stages the SHA-256 verified OV580 firmware.bin for LPSCam SDK.
.DESCRIPTION
    Designed to run elevated inside the LPSCam SDK Inno Setup Windows Installer
    (no Python or Qt runtime required, so "Driver Only" installs work standalone).
    Never modifies Secure Boot, Driver Signature Enforcement, or Test Signing.
#>
param(
    [string]$InfPath = (Join-Path $PSScriptRoot 'legacy_pscam_device.inf'),
    [switch]$SkipFirmware,
    [string]$LogPath = (Join-Path $env:ProgramData 'LegacySensor\Logs\driver_install.log')
)

$ErrorActionPreference = 'Stop'

$CertSubject    = 'CN=Legacy PSCam Sensor Local Driver Signer'
$InfName        = 'legacy_pscam_device.inf'
$CatName        = 'legacy_pscam_device.cat'
$FirmwareSize   = 68032
$FirmwareSha256 = '09513d1068b9b5e23b09e03bca5640ed4d01830b034b9802395006b14a927b01'
$FirmwareUrls   = @(
    'https://raw.githubusercontent.com/psxdev/OrbisEyeCam/master/bin/firmware.bin',
    'https://raw.githubusercontent.com/Hackinside/PS4-CAMERA-DRIVERS/master/firmware.bin'
)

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

function Get-BytesSha256Hex([byte[]]$Data) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $hash = $sha.ComputeHash($Data)
        return ([System.BitConverter]::ToString($hash)).Replace('-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
}

function Test-FirmwareBytes([byte[]]$Data) {
    if ($null -eq $Data -or $Data.Length -ne $FirmwareSize) {
        return $false
    }
    return (Get-BytesSha256Hex $Data) -eq $FirmwareSha256
}

function Copy-InfWithCatalog([string]$SourceInf, [string]$DestInf, [string]$CatalogFile) {
    $lines = Get-Content -LiteralPath $SourceInf -Encoding UTF8
    $out = New-Object System.Collections.Generic.List[string]
    $inVersion = $false
    $injected = $false

    foreach ($line in $lines) {
        $trimmed = $line.Trim()
        if ($trimmed.StartsWith('[') -and $trimmed.EndsWith(']')) {
            if ($inVersion -and -not $injected) {
                $out.Add("CatalogFile = $CatalogFile")
                $injected = $true
            }
            $inVersion = ($trimmed.ToLowerInvariant() -eq '[version]')
        }
        if ($inVersion -and $trimmed.ToLowerInvariant().StartsWith('catalogfile')) {
            continue
        }
        $out.Add($line)
        if ($inVersion -and -not $injected -and $trimmed.ToLowerInvariant().StartsWith('provider')) {
            $out.Add("CatalogFile = $CatalogFile")
            $injected = $true
        }
    }
    if (-not $injected) {
        $out.Insert(1, "CatalogFile = $CatalogFile")
    }
    [System.IO.File]::WriteAllText($DestInf, (($out -join "`r`n") + "`r`n"), [System.Text.Encoding]::ASCII)
}

$script:FirmwareReady = $true

function Ensure-FirmwareCached {
    $fwDir = Join-Path $env:ProgramData 'LegacySensor\Firmware'
    $primaryFw = Join-Path $fwDir 'firmware.bin'

    if (Test-Path -LiteralPath $primaryFw) {
        try {
            $existing = [System.IO.File]::ReadAllBytes($primaryFw)
            if (Test-FirmwareBytes $existing) {
                Write-Log 'INFO' "Verified OV580 firmware already cached at $primaryFw."
                return
            }
        } catch {}
    }

    # Check compatible local cache before downloading
    $compatFw = Join-Path $env:ProgramData 'PSCam4Win\firmware.bin'
    if (Test-Path -LiteralPath $compatFw) {
        try {
            $compatBytes = [System.IO.File]::ReadAllBytes($compatFw)
            if (Test-FirmwareBytes $compatBytes) {
                New-Item -ItemType Directory -Path $fwDir -Force | Out-Null
                [System.IO.File]::WriteAllBytes($primaryFw, $compatBytes)
                Write-Log 'INFO' "Copied verified OV580 firmware from $compatFw to $primaryFw."
                return
            }
        } catch {}
    }

    try {
        [System.Net.ServicePointManager]::SecurityProtocol = (
            [System.Net.ServicePointManager]::SecurityProtocol -bor [System.Net.SecurityProtocolType]::Tls12
        )
    } catch {}

    foreach ($url in $FirmwareUrls) {
        $wc = $null
        try {
            Write-Log 'INFO' "Downloading OV580 firmware from $url..."
            $wc = New-Object System.Net.WebClient
            $wc.Headers.Add('User-Agent', 'LPSCamSDK-Installer/1.0')
            $bytes = $wc.DownloadData($url)
            if (Test-FirmwareBytes $bytes) {
                New-Item -ItemType Directory -Path $fwDir -Force | Out-Null
                $tmpPath = "$primaryFw.tmp"
                [System.IO.File]::WriteAllBytes($tmpPath, $bytes)
                Move-Item -LiteralPath $tmpPath -Destination $primaryFw -Force
                Write-Log 'INFO' "Verified OV580 firmware staged at $primaryFw (SHA-256 OK)."
                return
            } else {
                Write-Log 'WARN' "Downloaded blob from $url failed SHA-256/size verification; rejected."
            }
        } catch {
            Write-Log 'WARN' "Firmware download failed from $url : $($_.Exception.Message)"
        } finally {
            if ($wc) { $wc.Dispose() }
        }
    }

    $script:FirmwareReady = $false
    Write-Log 'WARN' 'Could not download OV580 firmware (offline?). The driver is installed; open LPSCam Preview once with internet, or run Setup again.'
}

$WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ("lpscam_sdk_drv_" + [System.Guid]::NewGuid().ToString('N'))
$CertThumb = $null

try {
    if (-not (Test-Path -LiteralPath $InfPath)) {
        throw "Driver INF file not found at: $InfPath"
    }

    $PkgDir = Join-Path $WorkDir 'pkg'
    New-Item -ItemType Directory -Path $PkgDir -Force | Out-Null

    $StagedInf = Join-Path $PkgDir $InfName
    $CatPath   = Join-Path $PkgDir $CatName

    Write-Log 'INFO' "Staging WinUSB INF from $InfPath..."
    Copy-InfWithCatalog -SourceInf $InfPath -DestInf $StagedInf -CatalogFile $CatName

    Write-Log 'INFO' 'Creating temporary local code-signing certificate...'
    $cert = New-SelfSignedCertificate `
        -Subject $CertSubject `
        -Type CodeSigningCert `
        -KeyAlgorithm RSA `
        -KeyLength 2048 `
        -HashAlgorithm SHA256 `
        -CertStoreLocation 'Cert:\LocalMachine\My' `
        -NotAfter (Get-Date).AddYears(5)
    $CertThumb = $cert.Thumbprint

    $cerPath = Join-Path $WorkDir 'local_driver_signer.cer'
    Export-Certificate -Cert $cert -FilePath $cerPath -Force | Out-Null
    Import-Certificate -FilePath $cerPath -CertStoreLocation 'Cert:\LocalMachine\Root' | Out-Null
    Import-Certificate -FilePath $cerPath -CertStoreLocation 'Cert:\LocalMachine\TrustedPublisher' | Out-Null

    Write-Log 'INFO' 'Generating and signing Windows security catalog (v2.0)...'
    New-FileCatalog -Path $PkgDir -CatalogFilePath $CatPath -CatalogVersion 2.0 | Out-Null
    $sig = Set-AuthenticodeSignature -FilePath $CatPath -Certificate $cert -HashAlgorithm SHA256
    if ($sig.Status -ne 'Valid') {
        throw "Catalog signature validation failed: $($sig.Status) ($($sig.StatusMessage))"
    }

    # Immediately discard temporary private key before invoking pnputil
    if ($CertThumb) {
        Remove-Item "Cert:\LocalMachine\My\$CertThumb" -DeleteKey -Force -ErrorAction SilentlyContinue
        $CertThumb = $null
    }

    Write-Log 'INFO' 'Registering signed WinUSB driver via pnputil.exe...'
    $pnpExe = Join-Path $env:SystemRoot 'System32\pnputil.exe'
    $pnpOut = (& $pnpExe /add-driver "$StagedInf" /install 2>&1 | Out-String).Trim()
    $pnpCode = $LASTEXITCODE
    Write-Log 'INFO' "pnputil exit code=$pnpCode output=$pnpOut"

    if ($pnpCode -notin @(0, 259, 3010)) {
        throw "pnputil /add-driver failed with exit code $pnpCode : $pnpOut"
    }

    Write-Log 'INFO' 'Rescanning USB devices (PnP)...'
    & $pnpExe /scan-devices 2>&1 | Out-Null

    if (-not $SkipFirmware) {
        Ensure-FirmwareCached
    }

    Write-Log 'INFO' 'PlayStation 4 Camera WinUSB driver installation completed successfully.'
    if (-not $script:FirmwareReady) { exit 2 }   # Setup tells the user
    exit 0
} catch {
    Write-Log 'ERROR' $_.Exception.Message
    exit 1
} finally {
    if ($CertThumb) {
        Remove-Item "Cert:\LocalMachine\My\$CertThumb" -DeleteKey -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path -LiteralPath $WorkDir) {
        Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
