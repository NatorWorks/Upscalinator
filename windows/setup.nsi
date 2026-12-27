Unicode true
!include MUI2.nsh
!include x64.nsh
!include WinVer.nsh
Name "${NAME}"
OutFile "${OUT}"
InstallDir "$PROGRAMFILES64\${NAME}"
InstallDirRegKey HKLM "Software\${NAME}" "Dir"
RequestExecutionLevel admin
SetCompressor /SOLID lzma
SetCompressorDictSize 64
ManifestDPIAware true
!define MUI_ICON "${ICO}"
!define MUI_UNICON "${ICO}"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_FUNCTION Starten
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "${SRC}\LICENSE.txt"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "German"
!insertmacro MUI_LANGUAGE "English"
LangString TWin ${LANG_GERMAN} "${NAME} braucht Windows 10 oder 11 (64 Bit)."
LangString TWin ${LANG_ENGLISH} "${NAME} needs Windows 10 or 11 (64 bit)."
LangString TOld ${LANG_GERMAN} "Die vorhandene Version konnte nicht entfernt werden. Bitte ${NAME} schließen und erneut versuchen."
LangString TOld ${LANG_ENGLISH} "The existing version could not be removed. Please close ${NAME} and try again."
LangString TMain ${LANG_GERMAN} "Programm (erforderlich)"
LangString TMain ${LANG_ENGLISH} "Program (required)"
LangString TDesk ${LANG_GERMAN} "Verknüpfung auf dem Desktop"
LangString TDesk ${LANG_ENGLISH} "Desktop shortcut"
VIProductVersion "${VERSION}.0"
VIAddVersionKey /LANG=${LANG_GERMAN} "ProductName" "${NAME}"
VIAddVersionKey /LANG=${LANG_GERMAN} "CompanyName" "Sascha Pape"
VIAddVersionKey /LANG=${LANG_GERMAN} "FileDescription" "${NAME} Setup"
VIAddVersionKey /LANG=${LANG_GERMAN} "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=${LANG_GERMAN} "LegalCopyright" "(c) 2026 Sascha Pape, GPL 3"
!define UK "Software\Microsoft\Windows\CurrentVersion\Uninstall\${NAME}"
Function Starten
  ; ohne Administratorrechte starten
  Exec '"$WINDIR\explorer.exe" "$INSTDIR\${NAME}.exe"'
FunctionEnd
Function .onInit
  ${IfNot} ${RunningX64}
  ${OrIfNot} ${AtLeastWin10}
    MessageBox MB_ICONSTOP "$(TWin)" /SD IDOK
    Abort
  ${EndIf}
  SetRegView 64
FunctionEnd
Function un.onInit
  SetRegView 64
FunctionEnd
!macro Entfernen
  ; nur die selbst angelegten Unterordner, nie den ganzen gewaehlten Ordner
  RMDir /r "$INSTDIR\Lib"
  RMDir /r "$INSTDIR\DLLs"
  RMDir /r "$INSTDIR\app"
  RMDir /r "$INSTDIR\lizenzen"
!macroend
Section "$(TMain)" S1
  SectionIn RO
  SetShellVarContext all
  ClearErrors
  ${If} ${FileExists} "$INSTDIR\${NAME}.exe"
    Delete "$INSTDIR\${NAME}.exe"
    ${If} ${Errors}
      MessageBox MB_ICONSTOP "$(TOld)" /SD IDOK
      Abort
    ${EndIf}
    !insertmacro Entfernen
  ${EndIf}
  SetOutPath "$INSTDIR"
  File /r "${SRC}\*.*"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateShortCut "$SMPROGRAMS\${NAME}.lnk" "$INSTDIR\${NAME}.exe"
  WriteRegStr HKLM "Software\${NAME}" "Dir" "$INSTDIR"
  WriteRegStr HKLM "${UK}" "DisplayName" "${NAME}"
  WriteRegStr HKLM "${UK}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKLM "${UK}" "Publisher" "Sascha Pape"
  WriteRegStr HKLM "${UK}" "URLInfoAbout" "https://github.com/NatorWorks/${NAME}"
  WriteRegStr HKLM "${UK}" "DisplayIcon" "$INSTDIR\${NAME}.exe"
  WriteRegStr HKLM "${UK}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKLM "${UK}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKLM "${UK}" "QuietUninstallString" '"$INSTDIR\Uninstall.exe" /S'
  WriteRegDWORD HKLM "${UK}" "NoModify" 1
  WriteRegDWORD HKLM "${UK}" "NoRepair" 1
  WriteRegDWORD HKLM "${UK}" "EstimatedSize" ${KB}
  WriteRegStr HKLM "Software\Classes\Applications\${NAME}.exe" "FriendlyAppName" "${NAME}"
  WriteRegStr HKLM "Software\Classes\Applications\${NAME}.exe\shell\open\command" "" '"$INSTDIR\${NAME}.exe" "%1"'
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
SectionEnd
Section "$(TDesk)" S2
  SetShellVarContext all
  CreateShortCut "$DESKTOP\${NAME}.lnk" "$INSTDIR\${NAME}.exe"
SectionEnd
Section "Uninstall"
  SetShellVarContext all
  ClearErrors
  Delete "$INSTDIR\${NAME}.exe"
  ${If} ${Errors}
    MessageBox MB_ICONSTOP "$(TOld)" /SD IDOK
    Abort
  ${EndIf}
  !insertmacro Entfernen
  Delete "$INSTDIR\python3.dll"
  Delete "$INSTDIR\python312.dll"
  Delete "$INSTDIR\vcruntime140.dll"
  Delete "$INSTDIR\vcruntime140_1.dll"
  Delete "$INSTDIR\msvcp140*.dll"
  Delete "$INSTDIR\concrt140.dll"
  Delete "$INSTDIR\LICENSE.txt"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  Delete "$SMPROGRAMS\${NAME}.lnk"
  Delete "$DESKTOP\${NAME}.lnk"
  DeleteRegKey HKLM "${UK}"
  DeleteRegKey HKLM "Software\${NAME}"
  DeleteRegKey HKLM "Software\Classes\Applications\${NAME}.exe"
SectionEnd
