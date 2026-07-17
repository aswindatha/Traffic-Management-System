
title Traffic Detection System
color 0A
python -m venv venv
echo =======================================
echo        Starting Virtual Environment    
echo =======================================
call venv\Scripts\activate
echo [✔] Virtual Environment Activated
echo.
pip install numpy>=1.21.0
pip install pandas>=1.3.0
pip install matplotlib>=3.4.0
pip install pygame>=2.0.0
pip install pytest>=6.2.0
pip install python-dotenv>=0.19.0
pip install opencv-python
pip install ultralytics

echo =======================================
echo          Starting Application         
echo =======================================
python main.py
echo [✔] Application Running...
