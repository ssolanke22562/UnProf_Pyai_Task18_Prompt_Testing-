# 🚀 Prompt Testing & Optimization CLI Tool

An interactive, high-performance command-line utility built in Python to benchmark, analyze, and optimize **10 different prompt engineering strategies** on any task. It supports execution on **Google Gemini** and **Groq** APIs, evaluates response quality concurrently using an **LLM-as-a-judge**, and generates comprehensive Markdown insight reports.

---

## ✨ Key Features

*   **10 Prompting Strategies**: Pre-engineered to test Naive, System Prompting, Few-Shot, Chain-of-Thought (CoT), combinations, low/high temperature configurations, role-play personas, JSON output constraints, and deconstructed multi-step prompts.
*   **Dynamic Custom Task Tester**: Select the built-in demo or enter a custom task description and dataset; the tool will use a **meta-prompting pipeline** to dynamically generate the 10 prompt variants for your custom task.
*   **Dual LLM-Provider Support**: Supports Gemini (via `google-genai`) and Groq (via `groq` SDK) with robust fallback mechanisms.
*   **LLM-as-a-Judge Scorer**: Concurrently evaluates each generated response across 4 core dimensions (Clarity, Accuracy, Adherence to constraints, and Conciseness) on a scale of 1-10.
*   **Offline Mock Demo Mode**: Includes a fully-functional `--demo` flag that bypasses API consumption, executing all parallel pipelines with mock data to showcase the tool.
*   **Automatic Exporting**: Generates and saves a detailed Markdown analysis report summarizing metrics, score grids, strengths, weaknesses, and prompt-by-prompt diffs.

---

## 📂 Project Structure

*   `cli.py`: Main interactive terminal driver managing inputs, thread pools, tables, and export flows.
*   `llm_client.py`: Unified API client wrappers for Google Gemini, Groq, and the offline `MockClient`.
*   `prompt_generator.py`: Houses pre-built default prompt strategies and the dynamic meta-prompt generator.
*   `evaluator.py`: Orchestrates LLM-as-a-judge scoring, individual justifications, and the final comparative meta-analysis.
*   `.env.example` / `.env`: Key and model configurations.

---

## ⚡ The 10 Prompting Strategies Evaluated

1.  **Naive Prompt**: Simple instruction with no formatting guidelines (baseline).
2.  **System Prompted**: Instructs the model to embody a professional analyst persona.
3.  **Few-Shot Prompting**: Provides two concrete input-output examples to enforce visual layout.
4.  **Chain-of-Thought (CoT)**: Instructs the model to think step-by-step before delivering the result.
5.  **System + Few-Shot + CoT**: Combines system instructions, formatting examples, and logical reasoning.
6.  **Low Temp (0.0)**: Evaluates the combined prompt with low temperature for maximum determinism.
7.  **High Temp (1.0)**: Evaluates the combined prompt with high temperature for creativity and variance.
8.  **Role-Play Persona**: Employs a stylized, highly sarcastic QA Auditor persona to test tone alignment.
9.  **JSON Constraints**: Enforces strict structured output conforming to a JSON schema.
10. **Multi-Step Deconstructed**: Breaks the task down into three distinct, sequential sub-actions.

---

## 🚀 Setup & Installation

### 1. Install Dependencies
Make sure you have Python 3.9+ installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Keys
Create a `.env` file in the root directory (based on `.env.example`):
```env
# Gemini configuration
GEMINI_API_KEY="your_gemini_api_key"
GEMINI_MODEL="gemini-2.5-flash"

# Groq configuration
GROQ_API_KEY="your_groq_api_key"
GROQ_MODEL="llama-3.3-70b-versatile"
```

---

## 💻 Usage

### Interactive Mode
Launch the full interactive wizard to test prompts on either the default demo or your custom task:
```bash
python cli.py
```

### Automated Mock Demo Mode
Run the tool instantly offline using mock responses to see the dashboard, metrics table, and report generation in action without consuming tokens:
```bash
python cli.py --demo
```
This generates a local report file matching the pattern `prompt_testing_report_*.md`.
