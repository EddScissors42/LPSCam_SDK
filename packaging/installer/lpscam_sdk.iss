; ============================================================================
; LPSCam SDK — Official Windows Installer (Inno Setup 6)
; Kinect-for-Windows-SDK-style modular setup:
;   - PlayStation 4 Camera WinUSB Driver & OV580 Firmware (Required / Standalone)
;   - LPSCam Camera Viewer (Optional fast-launch Qt 6 live preview app)
;   - Python Developer SDK (Optional lpscam_sdk library, examples & LPSCAM_SDK_DIR)
; ============================================================================

#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif
#ifndef ViewerDistDir
  #define ViewerDistDir "..\..\dist\LPSCamViewer"
#endif
#ifndef SdkStageDir
  #define SdkStageDir "..\..\build\sdk_stage"
#endif
#ifndef ArtDir
  #define ArtDir "..\..\build\installer_art"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

#define MyAppName "LPSCam SDK"
#define MyAppPublisher "LegacyPSCam"
#define MyAppURL "https://github.com/EddScissors42/LPSCam_SDK"
#define MyViewerExe "LPSCamViewer.exe"

[Setup]
AppId={{8E3C6F2A-7B41-4D9E-A5C2-94E7F1084B31}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
DisableProgramGroupPage=auto
LicenseFile=..\..\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename=LPSCamSDK-Setup-v{#MyAppVersion}
SetupIconFile=..\..\assets\icons\app_icon.ico
UninstallDisplayName={#MyAppName}
UninstallDisplayIcon={app}\driver\app_icon.ico
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
WizardResizable=no
WizardImageStretch=yes
WizardImageFile={#ArtDir}\wizard_sidebar_100.bmp,{#ArtDir}\wizard_sidebar_150.bmp,{#ArtDir}\wizard_sidebar_200.bmp
WizardSmallImageFile={#ArtDir}\wizard_small_100.bmp,{#ArtDir}\wizard_small_150.bmp,{#ArtDir}\wizard_small_200.bmp
ChangesEnvironment=yes
CloseApplications=yes
RestartApplications=no
Compression=lzma2/ultra64
SolidCompression=yes
MinVersion=10.0

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "brazilianportuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"

[Types]
Name: "standard"; Description: "Standard Installation (Driver + Camera Viewer)"
Name: "driveronly"; Description: "Driver Only (Minimal — For Games like Legacy Lab)"
Name: "full"; Description: "Complete Installation (Driver + Camera Viewer + Developer SDK)"
Name: "custom"; Description: "Custom Installation"; Flags: iscustom

[Components]
Name: "driver"; Description: "PlayStation 4 Camera WinUSB Driver & OV580 Firmware"; Types: standard driveronly full custom; Flags: fixed
Name: "viewer"; Description: "LPSCam Camera Viewer (Live 60 FPS Preview & Driver Status)"; Types: standard full
Name: "sdk"; Description: "Python Developer SDK (lpscam_sdk library, examples & LPSCAM_SDK_DIR)"; Types: full

[Tasks]
Name: "desktopicon"; Description: "Create a Desktop shortcut for LPSCam Camera Viewer"; GroupDescription: "Shortcuts:"; Components: viewer; Flags: unchecked
Name: "sdk_env"; Description: "Set LPSCAM_SDK_DIR system environment variable"; GroupDescription: "Developer Environment:"; Components: sdk

[Files]
; Core Driver & Firmware Scripts (always installed; works standalone for "Driver Only")
Source: "..\..\assets\driver\legacy_pscam_device.inf"; DestDir: "{app}\driver"; Components: driver; Flags: ignoreversion
Source: "install_driver.ps1"; DestDir: "{app}\driver"; Components: driver; Flags: ignoreversion
Source: "uninstall_driver.ps1"; DestDir: "{app}\driver"; Components: driver; Flags: ignoreversion
Source: "..\..\assets\icons\app_icon.ico"; DestDir: "{app}\driver"; Components: driver; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Components: driver; Flags: ignoreversion

; Optional Component: LPSCam Camera Viewer (--onedir fast-launch build)
Source: "{#ViewerDistDir}\*"; DestDir: "{app}\Viewer"; Components: viewer; Flags: ignoreversion recursesubdirs createallsubdirs

; Optional Component: Python Developer SDK & Examples
Source: "{#SdkStageDir}\*"; DestDir: "{app}\SDK"; Components: sdk; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\LPSCam Camera Viewer"; Filename: "{app}\Viewer\{#MyViewerExe}"; WorkingDir: "{app}\Viewer"; Components: viewer
Name: "{group}\LPSCam SDK Folder"; Filename: "{app}\SDK"; Components: sdk
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\LPSCam Camera Viewer"; Filename: "{app}\Viewer\{#MyViewerExe}"; WorkingDir: "{app}\Viewer"; Components: viewer; Tasks: desktopicon

[Registry]
Root: HKLM; Subkey: "SYSTEM\CurrentControlSet\Control\Session Manager\Environment"; ValueType: string; ValueName: "LPSCAM_SDK_DIR"; ValueData: "{app}"; Components: sdk; Tasks: sdk_env; Flags: preservestringtype uninsdeletevalue

[Run]
; Install WinUSB driver and stage verified OV580 firmware inside the installer's elevated context (0 extra UAC prompts)
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\driver\install_driver.ps1"" -InfPath ""{app}\driver\legacy_pscam_device.inf"""; StatusMsg: "Installing PlayStation 4 Camera WinUSB driver and verifying firmware..."; Components: driver; Flags: runhidden waituntilterminated

; Optional post-install launch of LPSCam Camera Viewer directly on live Camera Preview (non-elevated user token)
Filename: "{app}\Viewer\{#MyViewerExe}"; Parameters: "--preview"; Description: "Open LPSCam Camera Preview now"; Components: viewer; Flags: nowait postinstall skipifsilent runasoriginaluser

[Code]
var
  ShouldRemoveDriverOnUninstall: Boolean;

function InitializeUninstall(): Boolean;
begin
  Result := True;
  ShouldRemoveDriverOnUninstall := False;

  if UninstallSilent then
  begin
    ShouldRemoveDriverOnUninstall := (ExpandConstant('{param:REMOVEDRIVER|0}') = '1');
  end
  else
  begin
    ShouldRemoveDriverOnUninstall := (
      MsgBox(
        'Do you also want to remove the PlayStation 4 Camera WinUSB driver from Windows?' + #13#10 + #13#10 +
        'Choose Yes for a complete cleanup, or No if you still want games like Legacy Lab to use your camera.',
        mbConfirmation,
        MB_YESNO or MB_DEFBUTTON1
      ) = IDYES
    );
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  PsExe: String;
  UninstallScript: String;
  ResultCode: Integer;
begin
  if (CurUninstallStep = usUninstall) and ShouldRemoveDriverOnUninstall then
  begin
    UninstallScript := ExpandConstant('{app}\driver\uninstall_driver.ps1');
    if FileExists(UninstallScript) then
    begin
      PsExe := ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe');
      Exec(
        PsExe,
        '-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + UninstallScript + '"',
        '',
        SW_HIDE,
        ewWaitUntilTerminated,
        ResultCode
      );
    end;
  end;
end;
