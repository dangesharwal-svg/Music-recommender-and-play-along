@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt || goto end
if not exist genre.pkl if exist genres_original python train_genre.py
if not exist mood.pkl if exist MEMD_audio python train_mood.py
python -m streamlit run app.py
:end
pause
