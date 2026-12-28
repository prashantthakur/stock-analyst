"""Chat UI for the stock analyst. Run with: python app.py

All agent logic lives in agents/orchestrator.py; this file only builds the UI.
"""
import gradio as gr
from dotenv import load_dotenv

from agents.orchestrator import respond
load_dotenv()

demo = gr.ChatInterface(
    fn=respond,
    title="Stock Analyst",
    description="Ask a question, or ask for a review of a stock, for example: 'review GALAPREC'.",
)

if __name__ == "__main__":
    demo.launch()
