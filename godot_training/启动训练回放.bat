@echo off
setlocal
set "GODOT_REPLAY_EXE=E:\codex-zyk\blender\godot\Godot_v4.8-stable_win64.exe"
if not exist "%GODOT_REPLAY_EXE%" (
    echo Godot executable not found. Open project.godot in your Godot installation.
    pause
    exit /b 1
)
start "" "%GODOT_REPLAY_EXE%" --path "%~dp0." --log-file "%~dp0replay.log"
