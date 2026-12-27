/* Copyright (C) 2026 Sascha Pape, GPL-3.0
   Startprogramm: laedt Python aus dem Programmordner und startet das Programm.
   Mit einem Python-Schalter als erstem Wort (-m, -c, ...) verhaelt es sich wie python.exe; so starten die Hilfsprozesse. */
#include <windows.h>
#include <shellapi.h>
#include <stdlib.h>
#include <wchar.h>
typedef int (*PyMain)(int, wchar_t **);
int WINAPI WinMain(HINSTANCE hi, HINSTANCE hp, LPSTR cl, int sh) {
    static wchar_t exe[32768], dir[32768], dll[32800]; int n, i, k = 0, py = 0; (void)hi; (void)hp; (void)cl; (void)sh;
    static const wchar_t *sw[] = {L"-m", L"-c", L"-I", L"-X", L"-E", L"-EsBP", L"-s", L"-B", L"-u", L"-W", L"-P"};
    GetModuleFileNameW(NULL, exe, 32767); wcscpy(dir, exe); wchar_t *p = wcsrchr(dir, L'\\'); if (p) *p = 0;
    SetDllDirectoryW(dir); wcscpy(dll, dir); wcscat(dll, L"\\python312.dll");
    /* eine fremde Python-Einrichtung auf dem Rechner darf nicht hineinwirken */
    SetEnvironmentVariableW(L"PYTHONHOME", NULL); SetEnvironmentVariableW(L"PYTHONPATH", NULL); SetEnvironmentVariableW(L"PYTHONSTARTUP", NULL);
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1"); SetEnvironmentVariableW(L"PYTHONDONTWRITEBYTECODE", L"1"); SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    SetEnvironmentVariableW(L"QT_PLUGIN_PATH", NULL); SetEnvironmentVariableW(L"QT_QPA_PLATFORM_PLUGIN_PATH", NULL);
    HMODULE h = LoadLibraryExW(dll, NULL, LOAD_WITH_ALTERED_SEARCH_PATH); PyMain f = h ? (PyMain)(void *)GetProcAddress(h, "Py_Main") : NULL;
    if (!f) { MessageBoxW(NULL, L"Das Programm ist unvollst\u00e4ndig installiert. Bitte neu installieren.\n\nThe installation is incomplete. Please reinstall.", TEXT(NAME), MB_ICONERROR); return 1; }
    wchar_t **a = CommandLineToArgvW(GetCommandLineW(), &n), **b = calloc(n + 8, sizeof(*b));
    if (n > 1) for (i = 0; i < (int)(sizeof sw / sizeof *sw); i++) if (!wcscmp(a[1], sw[i])) py = 1;
    b[k++] = exe; b[k++] = L"-X"; b[k++] = L"utf8";
    if (!py) { b[k++] = L"-m"; b[k++] = TEXT(PAKET); }
    for (i = 1; i < n; i++) b[k++] = a[i];
    return f(k, b);
}
