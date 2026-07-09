import json
import re
from typing import List, Dict, Any, Tuple
from llm_client import BaseLLMClient, LLMResponse
from prompt_generator import PromptVariant

class EvaluationResult:
    """Represents the evaluator's scores and feedback for a single prompt response."""
    def __init__(
        self,
        clarity_score: float,
        accuracy_score: float,
        adherence_score: float,
        conciseness_score: float,
        strengths: List[str],
        weaknesses: List[str],
        justification: str
    ):
        self.clarity_score = clarity_score
        self.accuracy_score = accuracy_score
        self.adherence_score = adherence_score
        self.conciseness_score = conciseness_score
        self.strengths = strengths
        self.weaknesses = weaknesses
        self.justification = justification
        
        # Calculate overall score as simple average of the 4 dimensions
        self.overall_score = round(
            (clarity_score + accuracy_score + adherence_score + conciseness_score) / 4.0, 
            2
        )

def evaluate_response(
    task: str,
    input_data: str,
    variant: PromptVariant,
    response_text: str,
    client: BaseLLMClient
) -> EvaluationResult:
    """Evaluates a single response using the LLM client as a judge."""
    
    # If the generation itself failed, return a failure evaluation
    if not response_text or response_text.startswith("Gemini API Error:") or response_text.startswith("Groq API Error:"):
        return EvaluationResult(
            clarity_score=1.0,
            accuracy_score=1.0,
            adherence_score=1.0,
            conciseness_score=1.0,
            strengths=[],
            weaknesses=["Generation failed or returned an error."],
            justification=f"Model failed to generate response: {response_text}"
        )

    eval_prompt = f"""You are an expert AI response auditor and quality engineer. Your job is to evaluate an LLM's response to a specific prompt on a task.

Target Task Description:
{task}

Input Data/Context:
{input_data}

Prompt Variant Name: {variant.name}
Prompt Variant Strategy: {variant.description}
System Instruction Used: {variant.system_instruction or 'None'}
Prompt Text Used:
[START PROMPT]
{variant.prompt_text}
[END PROMPT]

LLM Response Under Evaluation:
[START RESPONSE]
{response_text}
[END RESPONSE]

Evaluate the LLM response on a scale of 1.0 to 10.0 across 4 dimensions:
1. Clarity & Structure: Is the output structured well, organized, and easy to parse?
2. Accuracy & Completeness: Did the model capture all relevant details from the Input Data and avoid hallucination or omissions?
3. Instruction & Style Adherence: Did the model follow formatting, system instructions, thinking tags (like <thinking> if requested), JSON schemas, or tone/persona constraints specified? For example, if it was JSON Constraints, did it output valid JSON? If it was Role-Play Persona, did it take on that exact persona?
4. Conciseness & Value: Is the output direct and free of unnecessary fluff or redundant sentences?

You MUST respond ONLY with a valid JSON object matching the following structure. Do not wrap in markdown code blocks.
{{
  "clarity_score": number,
  "accuracy_score": number,
  "adherence_score": number,
  "conciseness_score": number,
  "strengths": [string],
  "weaknesses": [string],
  "justification": string
}}
"""

    try:
        response = client.generate(
            prompt=eval_prompt,
            system_instruction="You are a data parsing pipeline. You only output raw, valid JSON. Do not include markdown code block formatting (such as ```json ... ```).",
            temperature=0.2,
            json_mode=True
        )
        
        if not response.success:
            raise RuntimeError(response.error)
            
        clean_text = response.text.strip()
        if clean_text.startswith("```"):
            clean_text = re.sub(r"^```[a-zA-Z]*\n", "", clean_text)
            clean_text = re.sub(r"\n```$", "", clean_text)
            clean_text = clean_text.strip()
            
        data = json.loads(clean_text)
        
        return EvaluationResult(
            clarity_score=float(data.get("clarity_score", 1.0)),
            accuracy_score=float(data.get("accuracy_score", 1.0)),
            adherence_score=float(data.get("adherence_score", 1.0)),
            conciseness_score=float(data.get("conciseness_score", 1.0)),
            strengths=list(data.get("strengths", [])),
            weaknesses=list(data.get("weaknesses", [])),
            justification=str(data.get("justification", ""))
        )
    except Exception as e:
        return EvaluationResult(
            clarity_score=1.0,
            accuracy_score=1.0,
            adherence_score=1.0,
            conciseness_score=1.0,
            strengths=[],
            weaknesses=[f"Evaluation parsing failed: {str(e)}"],
            justification=f"Unable to parse judge's response. Raw output: {response.text if 'response' in locals() else 'None'}"
        )

def generate_meta_analysis(
    task: str,
    results: List[Tuple[PromptVariant, LLMResponse, EvaluationResult]],
    client: BaseLLMClient
) -> str:
    """Generates a final comparative analysis report comparing all 10 variants."""
    
    summary_data = []
    for variant, response_obj, eval_res in results:
        summary_data.append({
            "id": variant.id,
            "name": variant.name,
            "description": variant.description,
            "temperature": variant.temperature,
            "execution_time_seconds": round(response_obj.execution_time, 2) if hasattr(response_obj, 'execution_time') else 0.0,
            "overall_score": eval_res.overall_score,
            "scores": {
                "clarity": eval_res.clarity_score,
                "accuracy": eval_res.accuracy_score,
                "adherence": eval_res.adherence_score,
                "conciseness": eval_res.conciseness_score
            },
            "strengths": eval_res.strengths,
            "weaknesses": eval_res.weaknesses
        })
        
    analysis_prompt = f"""You are a senior AI research scientist specializing in prompt engineering and LLM evaluation.
Your task is to analyze the performance results of 10 different prompting strategies tested on the same task.

Task:
{task}

Here is the JSON dataset containing the evaluation metrics, strengths, and weaknesses for all 10 prompting variants:
[START DATASET]
{json.dumps(summary_data, indent=2)}
[END DATASET]

Write a highly detailed, professional, and insightful analysis report in Markdown.
Your report MUST include:
1. Executive Summary: What was the task, which prompt performed best (and its overall score), and a summary of the key findings.
2. Comparative Analysis of Core Techniques:
   - System Prompting: How did System Prompted (ID 2) compare to Naive Prompting (ID 1)?
   - Few-Shot Prompting: How did Few-Shot (ID 3) affect formatting and accuracy?
   - Chain-of-Thought (CoT): Did CoT (ID 4) increase reasoning clarity? Was there a quality bump?
   - Combined Techniques: Did System + Few-Shot + CoT (ID 5) perform best? Explain why the combination works.
3. Impact of Temperature:
   - Compare Low Temp (0.0 - ID 6), Medium Temp (0.7 - ID 5), and High Temp (1.0 - ID 7).
   - Detail the differences in determinism, accuracy, adherence, and formatting.
4. Role-Play & Constraints:
   - Analyze Role-Play Persona (ID 8) and JSON Constraints (ID 9). Did the model follow JSON schema perfectly? Did it embody the persona correctly, and did the persona distract from data accuracy?
   - Analyze Multi-Step Deconstructed (ID 10) vs other structured formats.
5. Key Takeaways & Recommendations: Clear, actionable guidelines on how to prompt for similar tasks in the future.

Make the report look extremely polished, professional, and visually appealing using clear Markdown headings, bullet points, and tables.
"""

    response = client.generate(
        prompt=analysis_prompt,
        system_instruction="You are an expert prompt engineering analyst. Write a clean, comprehensive Markdown report analyzing prompt test data.",
        temperature=0.3
    )
    
    if response.success:
        return response.text
    else:
        return f"Error generating meta-analysis: {response.error}"
