; ============================================================================
; LPSCam SDK — Official Windows Installer (Inno Setup 6.3 or newer)
; Direct all-in-one setup (English only, no component selection page):
;   - Microsoft Visual C++ x64 Redistributable (needed by onnxruntime.dll; run only when missing/older)
;   - PlayStation 4 Camera WinUSB Driver & OV580 Firmware
;   - LPSCamMonitor Windows Service + LPSCamService + System32\PSCam.dll
;   - LPSCam Preview (fast-launch Qt 6 live 60 FPS preview app)
;   - Developer SDK (C lpscam.h / PSCam.lib, Python lpscam_sdk & examples)
; ============================================================================

; The Pascal script below uses ExecAndCaptureOutput / TExecOutput, which Inno Setup added in 6.3.0
#if Ver < EncodeVer(6,3,0)
  #error LPSCam SDK Setup needs Inno Setup 6.3.0 or newer (ExecAndCaptureOutput)
#endif

#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif
#ifndef NativeDir
  #define NativeDir "..\..\build\native"
#endif
#ifndef OnnxRuntimeDir
  #define OnnxRuntimeDir "..\..\build\onnx_runtime"
#endif
#ifndef VcRedistDir
  #define VcRedistDir "..\..\build\vc_redist"
#endif
; Keep in step with packaging/fetch_vc_redist.py (build_installer.py passes these with /D).
#ifndef VcRedistVersion
  #define VcRedistVersion "14.52.37025.0"
#endif
#ifndef VcRuntimeMinMajor
  #define VcRuntimeMinMajor 14
#endif
#ifndef VcRuntimeMinMinor
  #define VcRuntimeMinMinor 44
#endif
#ifndef VcRuntimeMinBld
  #define VcRuntimeMinBld 0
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
ShowLanguageDialog=no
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
WizardImageStretch=yes
WizardImageFile={#ArtDir}\wizard_sidebar_100.bmp,{#ArtDir}\wizard_sidebar_150.bmp,{#ArtDir}\wizard_sidebar_200.bmp
WizardSmallImageFile={#ArtDir}\wizard_small_100.bmp,{#ArtDir}\wizard_small_150.bmp,{#ArtDir}\wizard_small_200.bmp
ChangesEnvironment=yes
CloseApplications=yes
RestartApplications=no
Compression=lzma2/max
LZMANumBlockThreads=4
SolidCompression=yes
MinVersion=10.0

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a Desktop shortcut for LPSCam Preview"; GroupDescription: "Additional Shortcuts:"; Flags: unchecked

[Files]
; Microsoft Visual C++ x64 Redistributable: extracted to {tmp} and run from PrepareToInstall only when needed
Source: "{#VcRedistDir}\VC_redist.x64.exe"; Flags: dontcopy noencryption

; Core Driver & Firmware Scripts
Source: "..\..\assets\driver\legacy_pscam_device.inf"; DestDir: "{app}\driver"; Flags: ignoreversion
Source: "install_driver.ps1"; DestDir: "{app}\driver"; Flags: ignoreversion
Source: "uninstall_driver.ps1"; DestDir: "{app}\driver"; Flags: ignoreversion
Source: "..\..\assets\icons\app_icon.ico"; DestDir: "{app}\driver"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

; Native Runtime Service (LPSCamMonitor + LPSCamService), Client DLL (Runtime\ + System32\) & ONNX Runtime (DirectML/CPU)
Source: "{#NativeDir}\LPSCamMonitor.exe"; DestDir: "{app}\Runtime"; Flags: ignoreversion
Source: "{#NativeDir}\LPSCamService.exe"; DestDir: "{app}\Runtime"; Flags: ignoreversion
Source: "{#NativeDir}\PSCam.dll"; DestDir: "{app}\Runtime"; Flags: ignoreversion
Source: "{#NativeDir}\PSCam.dll"; DestDir: "{sys}"; Flags: replacesameversion restartreplace uninsrestartdelete
Source: "{#OnnxRuntimeDir}\onnxruntime.dll"; DestDir: "{app}\Runtime"; Flags: ignoreversion
Source: "{#OnnxRuntimeDir}\DirectML.dll"; DestDir: "{app}\Runtime"; Flags: ignoreversion
Source: "{#OnnxRuntimeDir}\LICENSE_onnxruntime.txt"; DestDir: "{app}\Runtime"; Flags: ignoreversion
Source: "{#OnnxRuntimeDir}\models\pose_landmark_full.onnx"; DestDir: "{app}\Runtime\models"; Flags: ignoreversion
Source: "{#OnnxRuntimeDir}\models\pose_detection.onnx"; DestDir: "{app}\Runtime\models"; Flags: ignoreversion
Source: "NOTICE_models.txt"; DestDir: "{app}\Runtime\models"; DestName: "NOTICE.txt"; Flags: ignoreversion

; LPSCam Preview (--onedir fast-launch build)
Source: "{#ViewerDistDir}\*"; DestDir: "{app}\Viewer"; Flags: ignoreversion recursesubdirs createallsubdirs

; Developer SDK (C headers/lib + Python lpscam_sdk + Examples)
Source: "{#SdkStageDir}\*"; DestDir: "{app}\SDK"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; Names the client DLL had before PSCam.dll / PSCam.lib
Type: files; Name: "{sys}\LPSCam.dll"
Type: files; Name: "{app}\Runtime\LPSCam.dll"
Type: files; Name: "{app}\SDK\lib\LPSCam.lib"
Type: files; Name: "{sys}\PSCamera10.dll"
Type: files; Name: "{app}\Runtime\PSCamera10.dll"
Type: files; Name: "{app}\SDK\lib\PSCamera10.lib"
; Libraries of the previous Preview: another Python or NumPy version uses other file names
Type: filesandordirs; Name: "{app}\Viewer\_internal"
; Shortcuts from the old "LPSCam Camera Viewer" name
Type: files; Name: "{group}\LPSCam Camera Viewer.lnk"
Type: files; Name: "{autodesktop}\LPSCam Camera Viewer.lnk"

[Icons]
Name: "{group}\LPSCam Preview"; Filename: "{app}\Viewer\{#MyViewerExe}"; WorkingDir: "{app}\Viewer"
Name: "{group}\LPSCam SDK Folder"; Filename: "{app}\SDK"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\LPSCam Preview"; Filename: "{app}\Viewer\{#MyViewerExe}"; WorkingDir: "{app}\Viewer"; Tasks: desktopicon

[Registry]
Root: HKLM; Subkey: "SYSTEM\CurrentControlSet\Control\Session Manager\Environment"; ValueType: string; ValueName: "LPSCAM_SDK_DIR"; ValueData: "{app}"; Flags: preservestringtype uninsdeletevalue

[Run]
; The driver and the service are installed by InstallDriverAndService below, which checks their results

; Optional post-install launch of LPSCam Preview directly on live Camera Preview (non-elevated user token)
Filename: "{app}\Viewer\{#MyViewerExe}"; Parameters: "--preview"; Description: "Open LPSCam Preview now"; Flags: nowait postinstall skipifsilent runasoriginaluser

[Code]
var
  ShouldRemoveDriverOnUninstall: Boolean;
  VCRedistNeedsRestart: Boolean;
  ServiceStopped: Boolean;   { Setup stopped LPSCamMonitor and has not started it again yet }

const
  VCRuntimeKey = 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64';

{ True when this registry view holds a VC++ v14 x64 runtime at least {#VcRuntimeMinMajor}.{#VcRuntimeMinMinor}.{#VcRuntimeMinBld}. }
function VCRuntimeKeyIsCurrent(RootKey: Integer): Boolean;
var
  Installed, Major, Minor, Bld: Cardinal;
begin
  Result := False;
  if not RegQueryDWordValue(RootKey, VCRuntimeKey, 'Installed', Installed) then Exit;
  if Installed <> 1 then Exit;
  if not RegQueryDWordValue(RootKey, VCRuntimeKey, 'Major', Major) then Exit;
  if not RegQueryDWordValue(RootKey, VCRuntimeKey, 'Minor', Minor) then Exit;
  if not RegQueryDWordValue(RootKey, VCRuntimeKey, 'Bld', Bld) then Exit;
  Log(Format('VC++ x64 runtime registered: %d.%d.%d', [Major, Minor, Bld]));
  if Major <> {#VcRuntimeMinMajor} then
    Result := Major > {#VcRuntimeMinMajor}
  else if Minor <> {#VcRuntimeMinMinor} then
    Result := Minor > {#VcRuntimeMinMinor}
  else
    Result := Bld >= {#VcRuntimeMinBld};
end;

{ onnxruntime.dll imports MSVCP140, MSVCP140_1, VCRUNTIME140 and VCRUNTIME140_1 from System32. }
function VCRuntimeIsCurrent(): Boolean;
begin
  Result := (VCRuntimeKeyIsCurrent(HKLM64) or VCRuntimeKeyIsCurrent(HKLM32))
    and FileExists(ExpandConstant('{sys}\msvcp140.dll'))
    and FileExists(ExpandConstant('{sys}\msvcp140_1.dll'))
    and FileExists(ExpandConstant('{sys}\vcruntime140.dll'))
    and FileExists(ExpandConstant('{sys}\vcruntime140_1.dll'));
end;

{ Runs the bundled VC_redist.x64.exe silently when needed. Returns '' on success, else the error to show. }
function InstallVCRedistIfNeeded(): String;
var
  RedistExe: String;
  ResultCode: Integer;
begin
  Result := '';
  if VCRuntimeIsCurrent() then
  begin
    Log('VC++ x64 runtime is current; VC_redist.x64.exe not needed.');
    Exit;
  end;

  ExtractTemporaryFile('VC_redist.x64.exe');
  RedistExe := ExpandConstant('{tmp}\VC_redist.x64.exe');
  Log('Installing Microsoft Visual C++ x64 Redistributable {#VcRedistVersion}...');
  if not Exec(RedistExe, '/install /quiet /norestart', '', SW_HIDE, ewWaitUntilTerminated, ResultCode) then
  begin
    Result := 'Could not start the Microsoft Visual C++ x64 Redistributable installer: ' +
      SysErrorMessage(ResultCode) + #13#10#13#10 +
      'Install it from https://aka.ms/vc14/vc_redist.x64.exe and run LPSCam SDK Setup again.';
    Exit;
  end;

  Log(Format('VC_redist.x64.exe exit code: %d', [ResultCode]));
  case ResultCode of
    0, 1638: ; { 1638 = a newer version is already installed }
    3010: VCRedistNeedsRestart := True;
  else
    Result := Format(
      'The Microsoft Visual C++ x64 Redistributable {#VcRedistVersion} failed to install (exit code %d). ' +
      'Body tracking needs it.' + #13#10#13#10 +
      'Install it from https://aka.ms/vc14/vc_redist.x64.exe and run LPSCam SDK Setup again.', [ResultCode]);
  end;
end;

{ VC_redist.x64.exe exit code 3010: ask for a restart on the finish page. }
function NeedRestart(): Boolean;
begin
  Result := VCRedistNeedsRestart;
end;

{ After the files are in place: driver + firmware, then the LPSCamMonitor service. Returns '' or what went wrong. }
function InstallDriverAndService(): String;
var
  PsExe, Params: String;
  ResultCode: Integer;
begin
  Result := '';

  WizardForm.StatusLabel.Caption := 'Installing PlayStation 4 Camera WinUSB driver and verifying firmware...';
  PsExe := ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe');
  Params := '-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "' +
    ExpandConstant('{app}\driver\install_driver.ps1') + '" -InfPath "' +
    ExpandConstant('{app}\driver\legacy_pscam_device.inf') + '"';
  if not Exec(PsExe, Params, '', SW_HIDE, ewWaitUntilTerminated, ResultCode) then
    ResultCode := 1;
  Log(Format('install_driver.ps1 exit code %d', [ResultCode]));
  if ResultCode = 2 then
    Result := Result + '- The camera firmware could not be downloaded. Connect to the internet and open LPSCam Preview once.' + #13#10
  else if ResultCode <> 0 then
    Result := Result + '- The camera driver could not be installed. Details: ' +
      ExpandConstant('{commonappdata}\LegacySensor\Logs\driver_install.log') + #13#10;

  WizardForm.StatusLabel.Caption := 'Starting LPSCam background monitor service...';
  if not Exec(ExpandConstant('{app}\Runtime\LPSCamMonitor.exe'), '--install-service', '', SW_HIDE,
      ewWaitUntilTerminated, ResultCode) then
    ResultCode := 1;
  Log(Format('LPSCamMonitor --install-service exit code %d', [ResultCode]));
  if ResultCode = 0 then
    ServiceStopped := False
  else
    Result := Result + '- The LPSCam background service did not start. Restart Windows; if games still cannot find the ' +
      'sensor, run this Setup again.' + #13#10;
end;

{ Loads onnxruntime.dll the way the service does. Returns '' or why body tracking cannot start. }
function CheckBodyTracking(): String;
var
  ServiceExe: String;
  ResultCode: Integer;
  Output: TExecOutput;
begin
  Result := '';
  if VCRedistNeedsRestart then
  begin
    Log('Skipping LPSCamService --check-runtime: the VC++ runtime update finishes after the restart.');
    Exit;
  end;
  ServiceExe := ExpandConstant('{app}\Runtime\LPSCamService.exe');
  if not ExecAndCaptureOutput(ServiceExe, '--check-runtime', ExpandConstant('{app}\Runtime'),
      SW_HIDE, ewWaitUntilTerminated, ResultCode, Output) then
  begin
    Log('Could not run LPSCamService --check-runtime: ' + SysErrorMessage(ResultCode));
    Exit;
  end;
  if GetArrayLength(Output.StdOut) > 0 then
    Result := Output.StdOut[0];
  Log(Format('LPSCamService --check-runtime exit code %d: %s', [ResultCode, Result]));
  if ResultCode = 0 then
    Result := ''
  else
    Result := '- Camera video is installed, but body tracking cannot start on this PC: ' + Result + #13#10;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Problems: String;
begin
  if CurStep <> ssPostInstall then Exit;
  Problems := InstallDriverAndService();
  Problems := Problems + CheckBodyTracking();
  if Problems <> '' then
    SuppressibleMsgBox('LPSCam SDK was copied to this PC, but something needs attention:' + #13#10#13#10 + Problems,
      mbError, MB_OK, IDOK);
end;

{ Setup cancelled or failed after it stopped the service: start it again, whatever version is on disk. }
procedure DeinitializeSetup();
var
  ResultCode: Integer;
begin
  if not ServiceStopped then Exit;
  Exec(ExpandConstant('{sys}\sc.exe'), 'start LPSCamMonitor', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Log(Format('Setup ended before the service was updated; sc start exit code %d', [ResultCode]));
end;

{ The finish page shows no sidebar art: hide the bitmap and let the text use the full page width. }
procedure CurPageChanged(CurPageID: Integer);
var
  Margin: Integer;
begin
  if CurPageID = wpFinished then
  begin
    WizardForm.WizardBitmapImage2.Visible := False;
    Margin := ScaleX(24);
    WizardForm.FinishedHeadingLabel.Left := Margin;
    WizardForm.FinishedHeadingLabel.Width := WizardForm.FinishedPage.ClientWidth - 2 * Margin;
    WizardForm.FinishedLabel.Left := Margin;
    WizardForm.FinishedLabel.Width := WizardForm.FinishedPage.ClientWidth - 2 * Margin;
    WizardForm.RunList.Left := Margin;
    WizardForm.RunList.Width := WizardForm.FinishedPage.ClientWidth - 2 * Margin;
    WizardForm.YesRadio.Left := Margin;
    WizardForm.NoRadio.Left := Margin;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  ResultCode: Integer;
begin
  Result := '';
  { Stop the service (it holds the Runtime files) without deleting it: its settings, such as the Environment value,
    survive the update. The new LPSCamMonitor.exe does it, because an installed old one has no --stop-service. }
  ExtractTemporaryFile('LPSCamMonitor.exe');
  if Exec(ExpandConstant('{tmp}\LPSCamMonitor.exe'), '--stop-service', '', SW_HIDE, ewWaitUntilTerminated, ResultCode) then
  begin
    Log(Format('LPSCamMonitor --stop-service exit code %d', [ResultCode]));
    if ResultCode <> 3 then   { 3 = not installed }
      ServiceStopped := True;
  end;

  { After the service is stopped (it may hold the old runtime loaded through onnxruntime.dll). When this fails, Setup
    ends here and DeinitializeSetup starts the old service again. }
  Result := InstallVCRedistIfNeeded();
end;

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
        'Do you also want to remove the PlayStation 4 Camera WinUSB driver from Windows?' + #13#10#13#10 +
        'Answer No if you also use Legacy PSCam Sensor: it needs the same driver.',
        mbConfirmation,
        MB_YESNO or MB_DEFBUTTON2
      ) = IDYES
    );
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  MonitorExe: String;
  PsExe: String;
  UninstallScript: String;
  ResultCode: Integer;
begin
  if CurUninstallStep = usUninstall then
  begin
    { Always stop and unregister LPSCamMonitor (and child LPSCamService) before deleting files }
    MonitorExe := ExpandConstant('{app}\Runtime\LPSCamMonitor.exe');
    if FileExists(MonitorExe) then
    begin
      Exec(MonitorExe, '--uninstall-service', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
    end;

    if ShouldRemoveDriverOnUninstall then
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
end;
