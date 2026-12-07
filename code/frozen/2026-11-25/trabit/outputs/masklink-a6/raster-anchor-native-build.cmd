@echo off
setlocal
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /W4 /O2 /MD /LD "%~dp0raster-anchor-native.c" /link /OUT:raster-anchor-native.dll
