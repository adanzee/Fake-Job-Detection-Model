@echo off
echo ========================================
echo      Fake Job Detection Setup
echo ========================================

if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

echo Activating virtual environment...
call venv\Scripts\activate

echo Installing dependencies...
pip install -r requirements.txt

echo.
echo ========================================
echo      Ready to Run!
echo ========================================
echo 1. Make sure 'fake_job_postings.csv' is in the 'data' folder.
echo 2. Run 'python src/eda_report.py' for visualizations.
echo 3. Run 'python src/tfidf_model.py' to train the local model.
echo 4. Train DistilBERT on Colab and put files in 'models/distilbert_fake_job_model'.
echo 5. Run 'python app.py' to start the GUI.
echo.
cmd /k
