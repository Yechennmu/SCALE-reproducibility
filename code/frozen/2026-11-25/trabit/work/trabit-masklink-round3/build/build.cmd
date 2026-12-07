@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && cl /nologo /O2 /fp:precise /std:c++17 /MD /LD "C:\Users\chenye\Documents\Codex\2026-11-25\trabit\outputs\trabit-masklink-round3\stencil.cpp" /link /OUT:"C:\Users\chenye\Documents\Codex\2026-11-25\trabit\outputs\trabit-masklink-round3\stencil.dll" /IMPLIB:stencil.lib
