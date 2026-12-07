from pathlib import Path
import os, subprocess
here=Path(__file__).resolve().parent
work=here.parents[1]/'work/trabit-masklink-round3/build'
work.mkdir(exist_ok=True)
vc=Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
cmd=f'call "{vc}" && cl /nologo /O2 /fp:precise /std:c++17 /MD /LD "{here / "stencil.cpp"}" /link /OUT:"{here / "stencil.dll"}" /IMPLIB:stencil.lib'
(work/'build.cmd').write_text('@echo off\n'+cmd+'\n')
subprocess.run(['cmd','/c','build.cmd'],cwd=work,check=True)
