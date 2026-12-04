@echo off
rem Build targets in a SYCL build dir with the oneAPI 2026.0 + VS 2022 Build Tools environment.
rem   build.cmd <build-dir> <target> [target...]
set "VS2022INSTALLDIR=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
call "C:\Program Files (x86)\Intel\oneAPI\2026.0\oneapi-vars.bat" >nul 2>&1
if "%JOBS%"=="" set JOBS=8
set BDIR=%1
shift
set TARGETS=
:loop
if "%1"=="" goto run
set TARGETS=%TARGETS% %1
shift
goto loop
:run
cmake --build %BDIR% --target %TARGETS% -j %JOBS%
