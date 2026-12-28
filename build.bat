py -3.11 -m venv .venv && call .venv\Scripts\activate && pip install -r requirements.txt pyinstaller && python -m pytest tests -k "not samples" && pyinstaller --noconfirm --onefile --windowed --name LaserNestingPro main.py
pause
