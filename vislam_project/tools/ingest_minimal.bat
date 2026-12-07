@echo off
REM Import the minimal recording set (loop1, loop2, repeat1, dim2) in place.
REM Each folder keeps its raw OpenCamera files; video.mp4, frames.csv, gyro.csv, accel.csv and meta.json are added beside them.
REM The .mp4 is named explicitly so a later re-import cannot pick up video.mp4 by mistake.
REM Run from the project folder:  tools\ingest_minimal.bat
cd /d "%~dp0.."
python run.py ingest data\loop1\VID_20261206_231121.mp4 --name loop1 --experiment "closed loop"
python run.py ingest data\loop2\VID_20261206_231307.mp4 --name loop2 --experiment "closed loop"
python run.py ingest data\repeat1\VID_20261206_231733.mp4 --name repeat1 --experiment "repeat run"
python run.py ingest data\dim2\VID_20261206_232031.mp4 --name dim2 --experiment "difficult condition"
