# Agentic AI Demo

A small Streamlit app that demonstrates how an AI agent can reason about a prompt, decide whether to use a tool, and return a final answer.

## What this project shows
This demo focuses on the core idea behind agentic AI:
- observe the user request
- decide what action is needed
- use a tool if helpful
- respond clearly and confidently

## Features
- Simple and clean web interface
- Example prompts for quick testing
- Demo tool for simulated search behavior
- Easy to run locally

## Setup
1. Generate your API key here
    [API](https://platform.openai.com/home)
2. Create and activate a virtual environment
3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file and add your OpenAI API key:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```
5. Start the app:
   ```bash
   streamlit run app.py
   ```
