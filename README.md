
# Fake Job Detection

A Python-based model that predicts whether a job posting is fake or genuine. Users input the job **title**, **skills**, **description**, and **salary**, and the model classifies the posting as fake or not.

## Features

- Detects fake job postings based on user-provided details.
- Utilizes a combination of **pre-trained DistilBERT** and a **TF-IDF + Logistic Regression** base model.
- Provides fast predictions for individual job postings.

## Technologies Used

- Python
- pandas, numpy, matplotlib, seaborn
- Machine Learning Models: DistilBERT (pre-trained), TF-IDF + Logistic Regression

## Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>


2. Install required packages:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main script and follow the prompts to enter job details:

```bash
python app.py
```

The model will output whether the job posting is **fake** or **genuine**.

## License

This project does not currently include a license.

```
