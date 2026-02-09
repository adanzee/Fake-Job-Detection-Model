import gradio as gr
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from hybrid_model import HybridFakeJobDetector

# Initialize Model
model_dir = os.path.join(os.path.dirname(__file__), 'models')
detector = HybridFakeJobDetector(model_dir)

def analyze_job(title, company, description, requirements, benefits):
    # Combine text
    full_text = f"{title} {company} {description} {requirements} {benefits}"
    
    # Predict
    result = detector.predict(full_text)
    
    # Format output
    prediction = result['Prediction']
    confidence = result['Hybrid Probability']
    
    # Create a nice message
    if prediction == "FAKE":
        msg = f"⚠️ WARNING: This job posting appears to be FRAUDULENT ({confidence:.1%} confidence)."
    else:
        msg = f"✅ This job posting appears to be REAL ({1-confidence:.1%} confidence)."
        
    return msg, result

# Gradio Interface
with gr.Blocks() as app:
    gr.Markdown("# 🕵️‍♂️ Fake Job Detection System")
    gr.Markdown("Enter job details below to check if a job posting is real or fake.")
    
    with gr.Row():
        with gr.Column():
            title = gr.Textbox(label="Job Title", placeholder="e.g. Data Entry Clerk")
            company = gr.Textbox(label="Company Profile", placeholder="e.g. We are a leading tech company...")
            description = gr.Textbox(label="Job Description", lines=5, placeholder="e.g. We are looking for...")
            requirements = gr.Textbox(label="Skills Required", lines=3, placeholder="e.g. High school diploma...")
            salary = gr.Textbox(label="Salary", lines=3, placeholder="e.g. $50,000 - $75,000...")
            emp_type = gr.Textbox(label="Employment Type", lines=3, placeholder="e.g. Full-time, Part-time, Contract...")
            submit_btn = gr.Button("Analyze Job", variant="primary")
            
        with gr.Column():
            output_msg = gr.Textbox(label="Result", interactive=False)
            output_json = gr.JSON(label="Detailed Probabilities")
            
    submit_btn.click(analyze_job, inputs=[title, company, description, requirements, emp_type], outputs=[output_msg, output_json])

if __name__ == "__main__":
    app.launch(theme=gr.themes.Soft())
