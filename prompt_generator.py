import json
import re
from typing import List, Optional, Dict, Any
from llm_client import BaseLLMClient

class PromptVariant:
    """Represents a prompting strategy configuration."""
    def __init__(
        self,
        variant_id: int,
        name: str,
        description: str,
        system_instruction: Optional[str],
        prompt_text: str,
        temperature: float,
        json_mode: bool = False
    ):
        self.id = variant_id
        self.name = name
        self.description = description
        self.system_instruction = system_instruction
        self.prompt_text = prompt_text
        self.temperature = temperature
        self.json_mode = json_mode

# Default task inputs
DEFAULT_INPUT_TICKET = """
Subject: Extremely frustrated - Order #98231 has NOT arrived and your support chat is useless!

Hi,
I am writing because I'm absolutely furious. I ordered the Premium Ergonomic Desk Chair (Order #98231) on June 25th for my new home office, and it was supposed to arrive by July 2nd. Today is July 9th, and I still haven't received anything! 

I tried using your automated chat helper, but it just kept looping and telling me to check the tracking number. Well, I checked the tracking number (TX-88271-AA) and it just says "Label Created" at your warehouse. It hasn't even been picked up by the courier! 

I need this chair by tomorrow because I have a major remote client presentation and my current chair is broken. If it can't get here by tomorrow, I want to cancel the order immediately and get a full refund of $349.99. Plus, I want someone to contact me at s.rogers@email.com or call me at 555-0199 as soon as possible. 

This is my first time buying from your company, and if this isn't resolved today, it will be my last.

Regards,
Sarah Rogers
"""

DEFAULT_TASK_DESCRIPTION = (
    "Extract customer information (name, contact details), order details (order ID, "
    "tracking number, price), analyze customer sentiment, prioritize the ticket, "
    "and recommend immediate operations action items."
)

def get_default_prompt_variants() -> List[PromptVariant]:
    """Generates the 10 predefined prompt variants for the default customer support task."""
    
    # Define parts for building prompts
    few_shot_examples = """
[Example 1]
Ticket:
Subject: Question about shipping price
Hi, I want to buy the leather notebook ($25) but shipping says $15. Is that correct? Can it be lower? My email is john@email.com.

Analysis:
Client Name: John
Order ID: N/A
Tracking Number: N/A
Email: john@email.com
Phone: N/A
Order Cost: $25.00
Key Issue: Shipping cost is high ($15) and user wants a discount.
Sentiment: Neutral
Priority: Low
Recommended Action Items:
- Respond to John explaining standard shipping rates.
- Offer a discount code or free shipping if order exceeds $50.

[Example 2]
Ticket:
Subject: Cancel Order #12345
Please cancel order 12345 immediately. I bought the wrong size. Phone: 555-9876.

Analysis:
Client Name: N/A
Order ID: #12345
Tracking Number: N/A
Email: N/A
Phone: 555-9876
Order Cost: N/A
Key Issue: Customer bought wrong size and wants to cancel order #12345.
Sentiment: Neutral
Priority: Medium
Recommended Action Items:
- Cancel order #12345 in the backend system.
- Call the customer at 555-9876 to confirm cancellation and offer assistance with reordering the correct size.
"""

    cot_guidelines = """
To analyze the ticket, you must think step-by-step:
1. Identify the user's name and any contact channels mentioned.
2. Search for order details: order items, IDs, shipping/tracking numbers, prices.
3. Observe the customer's choice of words, exclamation marks, and capitalization to evaluate their emotional state (sentiment).
4. Evaluate priority based on deadlines, cancellation threats, and severity of support failure.
5. Create a list of concrete action items.
"""

    p5_prompt = f"""Analyze the support ticket below. Use the analysis steps and examples provided to format your final output.

{cot_guidelines}

{few_shot_examples}

Ticket:
{DEFAULT_INPUT_TICKET}

Analysis:"""

    return [
        PromptVariant(
            variant_id=1,
            name="Naive Prompt",
            description="Simple request without structure, rules, or system guidelines. Tests baseline performance.",
            system_instruction=None,
            prompt_text=f"Read this support email and tell me the client name, what order they have, their email and phone number, order price, the issue they are facing, the sentiment of the email, the priority, and what actions we should take:\n\n{DEFAULT_INPUT_TICKET}",
            temperature=0.7
        ),
        PromptVariant(
            variant_id=2,
            name="System Prompted",
            description="Uses system instructions to establish a professional analyst persona and set a tone.",
            system_instruction="You are a professional customer support analyst. Your role is to analyze incoming support tickets and extract key metadata accurately. Maintain an objective, helpful tone.",
            prompt_text=f"Analyze the following support ticket and extract the client name, order ID, tracking number, email, phone number, order cost, key issue, sentiment, priority (low/medium/high), and recommended action items.\n\nTicket:\n{DEFAULT_INPUT_TICKET}",
            temperature=0.7
        ),
        PromptVariant(
            variant_id=3,
            name="Few-Shot Prompting",
            description="Provides two concrete examples of input tickets and expected outputs to guide response structure.",
            system_instruction=None,
            prompt_text=f"Analyze the support ticket and extract information. Follow the format of the examples below:\n\n{few_shot_examples}\n\nTicket:\n{DEFAULT_INPUT_TICKET}\n\nAnalysis:",
            temperature=0.7
        ),
        PromptVariant(
            variant_id=4,
            name="Chain-of-Thought (CoT)",
            description="Instructs the model to output its step-by-step thinking inside a <thinking> tag before providing the output.",
            system_instruction=None,
            prompt_text=f"Analyze the support ticket below. Before writing the final summary, think step-by-step. First, identify the user's name and contact information. Second, look for order details like ID, tracking number, and price. Third, analyze the sentiment of their language. Fourth, determine urgency and priority based on deadlines. Write your step-by-step thinking process in a '<thinking>' section first, then provide the final structured extraction.\n\nTicket:\n{DEFAULT_INPUT_TICKET}",
            temperature=0.7
        ),
        PromptVariant(
            variant_id=5,
            name="System + Few-Shot + CoT",
            description="Combines system role-definition, input-output examples, and step-by-step instructions. Often the highest-performing setup.",
            system_instruction="You are a senior customer operations analyst. Your goal is to process tickets with high precision using structured step-by-step analysis and examples.",
            prompt_text=p5_prompt,
            temperature=0.7
        ),
        PromptVariant(
            variant_id=6,
            name="Low Temp (0.0)",
            description="Uses the System + Few-Shot + CoT layout at temperature 0.0 to test deterministic extraction quality.",
            system_instruction="You are a senior customer operations analyst. Your goal is to process tickets with high precision using structured step-by-step analysis and examples.",
            prompt_text=p5_prompt,
            temperature=0.0
        ),
        PromptVariant(
            variant_id=7,
            name="High Temp (1.0)",
            description="Uses the System + Few-Shot + CoT layout at temperature 1.0 to test creative variations and potential hallucination.",
            system_instruction="You are a senior customer operations analyst. Your goal is to process tickets with high precision using structured step-by-step analysis and examples.",
            prompt_text=p5_prompt,
            temperature=1.0
        ),
        PromptVariant(
            variant_id=8,
            name="Role-Play Persona",
            description="Assigns a highly specific, stylistic persona (Sarcastic QA Auditor) to test tone alignment.",
            system_instruction="You are a highly sarcastic, cynical QA engineer who hates bad software, buggy tools, and poor support systems. Analyze this customer ticket, pointing out exactly how stupid the company's automated systems look. Keep the tone dry and mocking.",
            prompt_text=f"Analyze this support ticket and extract the client info, order info, and details, adding your cynical commentary on why the system failed them.\n\nTicket:\n{DEFAULT_INPUT_TICKET}",
            temperature=0.7
        ),
        PromptVariant(
            variant_id=9,
            name="JSON Constraints",
            description="Forces the model to output strict valid JSON. Tests structured format compliance.",
            system_instruction="You are a data parsing pipeline. You must ONLY output valid JSON matching the specified schema. Do not include markdown code block formatting (like ```json ... ```), just output raw JSON text.",
            prompt_text=f"Analyze the ticket and extract the fields as JSON matching this schema:\n{{\n  \"client_name\": string,\n  \"order_id\": string,\n  \"tracking_number\": string,\n  \"client_email\": string,\n  \"client_phone\": string,\n  \"order_price_usd\": number,\n  \"issue_summary\": string,\n  \"customer_sentiment\": string,\n  \"priority_level\": string,\n  \"action_items\": [string]\n}}\n\nTicket:\n{DEFAULT_INPUT_TICKET}",
            temperature=0.7,
            json_mode=True
        ),
        PromptVariant(
            variant_id=10,
            name="Multi-Step Deconstructed",
            description="Breaks the task down into three distinct visual sections: Extraction, Urgency Analysis, and Email Response Draft.",
            system_instruction="You are an automated support classifier.",
            prompt_text=f"We will process this ticket in three distinct steps. Clear label each step in your output.\n\nStep 1: Extract all literal contact and order details (Name, Email, Phone, Order ID, Tracking number, Price).\nStep 2: Read the ticket text and extract the exact sentence that shows their frustration or urgency, then assign a sentiment and priority.\nStep 3: Draft a professional and empathetic email reply to the customer apologizing for the exact issue they faced, referencing their order ID and contact info.\n\nTicket:\n{DEFAULT_INPUT_TICKET}",
            temperature=0.7
        )
    ]

def generate_custom_prompts(task: str, input_data: str, client: BaseLLMClient) -> List[PromptVariant]:
    """Uses the LLM client to dynamically construct 10 prompt variants for a custom task."""
    
    meta_prompt = f"""You are an expert prompt engineer. The user has a task they want to run on an input dataset.
Your job is to generate exactly 10 prompt variants that apply 10 specific prompt engineering strategies to this task and data.

Task: {task}
Input Data/Context: {input_data}

Generate exactly 10 prompt variations matching these definitions:
1. "Naive Prompt": Simple instruction, no special structure, rules, or system guidelines.
2. "System Prompted": Includes a clear professional persona/instruction in the `system_instruction` field.
3. "Few-Shot Prompting": Incorporates 1-2 realistic, brief examples of inputs and expected outputs in the prompt text.
4. "Chain-of-Thought (CoT)": Instructs the model to think step-by-step before delivering the final answer.
5. "System + Few-Shot + CoT": Combines a system persona instruction, examples, and step-by-step thinking instructions.
6. "Low Temp (0.0)": Same prompt structure as "System + Few-Shot + CoT", but configured with 0.0 temperature.
7. "High Temp (1.0)": Same prompt structure as "System + Few-Shot + CoT", but configured with 1.0 temperature.
8. "Role-Play Persona": Assigns a distinct, stylized, or entertaining persona appropriate or funny for the task.
9. "JSON Constraints": Demands a JSON output matching a schema. Set `json_mode` to true.
10. "Multi-Step Deconstructed": Breaks the task down into 3 separate sub-tasks inside the prompt, instructing the model to label each.

You MUST respond ONLY with a valid JSON array of objects. Do not wrap the JSON in markdown code blocks. The JSON array must look exactly like this structure:
[
  {{
    "id": 1,
    "name": "Naive Prompt",
    "description": "Simple request...",
    "system_instruction": null,
    "prompt_text": "Prompt content including the Input Data...",
    "temperature": 0.7,
    "json_mode": false
  }},
  ...
]

Rules for prompt generation:
- The actual input data/context MUST be fully embedded inside the `prompt_text` of each variant, so that when executed, the model has the text to work on.
- The `system_instruction` field should contain the system prompt instructions if applicable, otherwise null.
- Temperature and json_mode must match the requirements of the variant.
"""

    # Call LLM to generate the prompt variants.
    # We use a system instruction forcing JSON format.
    response = client.generate(
        prompt=meta_prompt,
        system_instruction="You are a data parsing pipeline. You only output raw, valid JSON. Do not include markdown code block formatting (such as ```json ... ```).",
        temperature=0.2,
        json_mode=True
    )
    
    if not response.success:
        raise RuntimeError(f"Failed to generate custom prompt variants: {response.error}")
        
    try:
        # Clean up markdown code block markings if the model ignored system instructions
        clean_text = response.text.strip()
        if clean_text.startswith("```"):
            # Strip first line
            clean_text = re.sub(r"^```[a-zA-Z]*\n", "", clean_text)
            # Strip trailing backticks
            clean_text = re.sub(r"\n```$", "", clean_text)
            clean_text = clean_text.strip()
            
        data = json.loads(clean_text)
        
        variants = []
        for item in data:
            variants.append(
                PromptVariant(
                    variant_id=int(item["id"]),
                    name=str(item["name"]),
                    description=str(item["description"]),
                    system_instruction=item.get("system_instruction"),
                    prompt_text=str(item["prompt_text"]),
                    temperature=float(item.get("temperature", 0.7)),
                    json_mode=bool(item.get("json_mode", False))
                )
            )
        return variants
    except Exception as e:
        raise RuntimeError(
            f"Failed to parse LLM-generated prompt variants. JSON: {response.text}\nError: {str(e)}"
        )
