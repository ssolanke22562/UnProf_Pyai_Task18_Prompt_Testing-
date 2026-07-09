import os
import time
from typing import Optional, Dict, Any, Tuple
from dotenv import load_dotenv

# Load env variables from .env file
load_dotenv()

class LLMResponse:
    """Wrapper class for LLM responses to unify the structure."""
    def __init__(self, text: str, execution_time: float, error: Optional[str] = None):
        self.text = text
        self.execution_time = execution_time
        self.error = error
        self.success = error is None

class BaseLLMClient:
    """Abstract base client class."""
    def generate(
        self, 
        prompt: str, 
        system_instruction: Optional[str] = None, 
        temperature: float = 0.7,
        json_mode: bool = False
    ) -> LLMResponse:
        raise NotImplementedError

class GeminiClient(BaseLLMClient):
    """Client for Google Gemini API using new google-genai SDK."""
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash"):
        self.api_key = api_key
        self.model_name = model_name
        self.client = None
        self._initialize_client()

    def _initialize_client(self):
        try:
            from google import genai
            self.client = genai.Client(api_key=self.api_key)
        except ImportError:
            raise ImportError(
                "google-genai package is not installed. Please run `pip install google-genai`."
            )

    def generate(
        self, 
        prompt: str, 
        system_instruction: Optional[str] = None, 
        temperature: float = 0.7,
        json_mode: bool = False
    ) -> LLMResponse:
        if not self.client:
            return LLMResponse("", 0.0, "Gemini client not initialized.")
        
        from google.genai import types
        
        start_time = time.time()
        try:
            # Prepare configuration
            config_params = {}
            if temperature is not None:
                config_params["temperature"] = temperature
            if system_instruction:
                config_params["system_instruction"] = system_instruction
            if json_mode:
                config_params["response_mime_type"] = "application/json"
            
            config = types.GenerateContentConfig(**config_params)
            
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config
            )
            
            execution_time = time.time() - start_time
            
            if response.text is not None:
                return LLMResponse(response.text, execution_time)
            else:
                return LLMResponse("", execution_time, "Received empty response from Gemini API.")
                
        except Exception as e:
            execution_time = time.time() - start_time
            return LLMResponse("", execution_time, f"Gemini API Error: {str(e)}")

class GroqClient(BaseLLMClient):
    """Client for Groq API."""
    def __init__(self, api_key: str, model_name: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key
        self.model_name = model_name
        self.client = None
        self._initialize_client()

    def _initialize_client(self):
        try:
            from groq import Groq
            self.client = Groq(api_key=self.api_key)
        except ImportError:
            raise ImportError(
                "groq package is not installed. Please run `pip install groq`."
            )

    def generate(
        self, 
        prompt: str, 
        system_instruction: Optional[str] = None, 
        temperature: float = 0.7,
        json_mode: bool = False
    ) -> LLMResponse:
        if not self.client:
            return LLMResponse("", 0.0, "Groq client not initialized.")
            
        start_time = time.time()
        try:
            messages = []
            if system_instruction:
                messages.append({"role": "system", "content": system_instruction})
            messages.append({"role": "user", "content": prompt})
            
            kwargs = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
                
            response = self.client.chat.completions.create(**kwargs)
            execution_time = time.time() - start_time
            
            text = response.choices[0].message.content
            if text is not None:
                return LLMResponse(text, execution_time)
            else:
                return LLMResponse("", execution_time, "Received empty response from Groq API.")
                
        except Exception as e:
            execution_time = time.time() - start_time
            return LLMResponse("", execution_time, f"Groq API Error: {str(e)}")

class MockClient(BaseLLMClient):
    """Offline mock LLM client for testing and demonstration."""
    def generate(
        self, 
        prompt: str, 
        system_instruction: Optional[str] = None, 
        temperature: float = 0.7,
        json_mode: bool = False
    ) -> LLMResponse:
        start_time = time.time()
        # Simulate network delay (500ms)
        time.sleep(0.5)
        
        # Check if it's the custom prompt variant generation (meta-prompt)
        if "generate exactly 10 prompt variations" in prompt.lower():
            mock_variants_json = """
[
  {
    "id": 1,
    "name": "Naive Prompt",
    "description": "Simple request without structure or system guidelines.",
    "system_instruction": null,
    "prompt_text": "Extract details from: Lorem Ipsum text",
    "temperature": 0.7,
    "json_mode": false
  },
  {
    "id": 2,
    "name": "System Prompted",
    "description": "Uses professional system instruction.",
    "system_instruction": "You are a professional assistant.",
    "prompt_text": "Extract details from: Lorem Ipsum text",
    "temperature": 0.7,
    "json_mode": false
  },
  {
    "id": 3,
    "name": "Few-Shot Prompting",
    "description": "Provides input-output examples.",
    "system_instruction": null,
    "prompt_text": "Example 1: Input -> Output. Analyze: Lorem Ipsum text",
    "temperature": 0.7,
    "json_mode": false
  },
  {
    "id": 4,
    "name": "Chain-of-Thought (CoT)",
    "description": "Instructs step-by-step thinking.",
    "system_instruction": null,
    "prompt_text": "Think step-by-step to extract details from: Lorem Ipsum text",
    "temperature": 0.7,
    "json_mode": false
  },
  {
    "id": 5,
    "name": "System + Few-Shot + CoT",
    "description": "Combines system role, examples, and thinking guidelines.",
    "system_instruction": "You are a professional assistant.",
    "prompt_text": "Think step-by-step and format like examples. Input: Lorem Ipsum text",
    "temperature": 0.7,
    "json_mode": false
  },
  {
    "id": 6,
    "name": "Low Temp (0.0)",
    "description": "Uses System + Few-Shot + CoT at 0.0 temperature.",
    "system_instruction": "You are a professional assistant.",
    "prompt_text": "Think step-by-step and format like examples. Input: Lorem Ipsum text",
    "temperature": 0.0,
    "json_mode": false
  },
  {
    "id": 7,
    "name": "High Temp (1.0)",
    "description": "Uses System + Few-Shot + CoT at 1.0 temperature.",
    "system_instruction": "You are a professional assistant.",
    "prompt_text": "Think step-by-step and format like examples. Input: Lorem Ipsum text",
    "temperature": 1.0,
    "json_mode": false
  },
  {
    "id": 8,
    "name": "Role-Play Persona",
    "description": "Assigns a specific persona suitable for the task.",
    "system_instruction": "You are a sarcastic robotic bureaucrat.",
    "prompt_text": "Extract details from: Lorem Ipsum text",
    "temperature": 0.7,
    "json_mode": false
  },
  {
    "id": 9,
    "name": "JSON Constraints",
    "description": "Demands raw valid JSON output matching schema.",
    "system_instruction": "You only output raw valid JSON.",
    "prompt_text": "Output JSON for: Lorem Ipsum text",
    "temperature": 0.7,
    "json_mode": true
  },
  {
    "id": 10,
    "name": "Multi-Step Deconstructed",
    "description": "Breaks the task down into three labeled sub-tasks.",
    "system_instruction": "You process data in steps.",
    "prompt_text": "Step 1: Extract. Step 2: Analyze. Step 3: Format. Context: Lorem Ipsum text",
    "temperature": 0.7,
    "json_mode": false
  }
]
"""
            return LLMResponse(mock_variants_json, time.time() - start_time)
            
        # Check if it's the evaluator prompt
        if "evaluate the llm response on a scale of 1.0 to 10.0" in prompt.lower():
            # Determine scores based on which prompt variant is evaluated
            # We inspect the prompt string for names/IDs
            if "Naive Prompt" in prompt:
                scores = {
                    "clarity_score": 6.5, "accuracy_score": 7.0, "adherence_score": 6.0, "conciseness_score": 7.0,
                    "strengths": ["Captured main customer name and contact details."],
                    "weaknesses": ["Output formatting is messy.", "Lacked structured action items."],
                    "justification": "The model extracted key names and email, but did not present action items or sentiment analysis in a clean format due to lack of constraints in the naive prompt."
                }
            elif "System Prompted" in prompt:
                scores = {
                    "clarity_score": 8.0, "accuracy_score": 8.5, "adherence_score": 8.0, "conciseness_score": 8.0,
                    "strengths": ["Clear section headers.", "Professional, objective tone."],
                    "weaknesses": ["Missed order cost refund request action item details."],
                    "justification": "The professional persona guided the model to output a structured and polite response, capturing all basic requirements."
                }
            elif "Few-Shot Prompting" in prompt:
                scores = {
                    "clarity_score": 9.0, "accuracy_score": 8.5, "adherence_score": 9.0, "conciseness_score": 8.5,
                    "strengths": ["Followed few-shot formatting guidelines perfectly.", "Very easy to parse."],
                    "weaknesses": ["Required explicit example mapping to capture shipping issues."],
                    "justification": "Few-shot examples helped enforce a uniform layout, ensuring consistency. Accuracy was solid."
                }
            elif "Chain-of-Thought" in prompt:
                scores = {
                    "clarity_score": 9.2, "accuracy_score": 9.5, "adherence_score": 9.0, "conciseness_score": 7.5,
                    "strengths": ["Excellent step-by-step thinking process in <thinking> block.", "Very thorough fact extraction."],
                    "weaknesses": ["Slightly verbose response due to thinking explanation."],
                    "justification": "Forces step-by-step breakdown. Captured specific details like the $349.99 refund request and tomorrow's presentation deadline. High accuracy."
                }
            elif "System + Few-Shot + CoT" in prompt:
                scores = {
                    "clarity_score": 9.5, "accuracy_score": 9.5, "adherence_score": 9.5, "conciseness_score": 8.5,
                    "strengths": ["Superb layout.", "Perfect combination of reasoning and standardized format.", "Accurate action items."],
                    "weaknesses": [],
                    "justification": "The absolute best response quality. The model used thinking to check its facts, and then printed them in the clean few-shot structure."
                }
            elif "Low Temp (0.0)" in prompt:
                scores = {
                    "clarity_score": 9.6, "accuracy_score": 9.7, "adherence_score": 9.6, "conciseness_score": 8.8,
                    "strengths": ["Highly precise and deterministic.", "Direct answers without any conversational fluff."],
                    "weaknesses": [],
                    "justification": "Extremely accurate. Running at temperature 0.0 ensured maximum adherence to the strict formatting and literal instructions."
                }
            elif "High Temp (1.0)" in prompt:
                scores = {
                    "clarity_score": 8.5, "accuracy_score": 8.2, "adherence_score": 8.5, "conciseness_score": 7.8,
                    "strengths": ["Detailed action plan."],
                    "weaknesses": ["Slightly creative formatting.", "Verbose phrasing in recommendations."],
                    "justification": "The high temperature caused the model to introduce extra paragraphs and slightly stray from the few-shot template, though facts remained mostly correct."
                }
            elif "Role-Play Persona" in prompt:
                scores = {
                    "clarity_score": 8.5, "accuracy_score": 8.0, "adherence_score": 9.5, "conciseness_score": 7.0,
                    "strengths": ["Excellent embodiment of sarcastic persona.", "Entertaining critique of the support chat helper."],
                    "weaknesses": ["Commentary slightly distracted from quick fact scanning."],
                    "justification": "Followed instructions perfectly. The sarcastic QA engineer tone was hilarious and captured the ticket frustration, though less suitable for databases."
                }
            elif "JSON Constraints" in prompt:
                scores = {
                    "clarity_score": 9.5, "accuracy_score": 9.5, "adherence_score": 9.8, "conciseness_score": 9.5,
                    "strengths": ["Perfect valid JSON matching the schema.", "Easily machine-readable.", "No extra text."],
                    "weaknesses": [],
                    "justification": "Met the formatting constraints perfectly. Outputs raw JSON with all requested keys, perfect for API ingestion."
                }
            elif "Multi-Step Deconstructed" in prompt:
                scores = {
                    "clarity_score": 9.0, "accuracy_score": 9.0, "adherence_score": 9.0, "conciseness_score": 8.0,
                    "strengths": ["Well-separated sections for facts, analysis, and reply draft.", "Very strong empathetic email draft."],
                    "weaknesses": ["Draft email was slightly long."],
                    "justification": "Breaking down the steps helped the model cover all three sub-tasks comprehensively. The customer email draft was excellent."
                }
            else:
                scores = {
                    "clarity_score": 8.5, "accuracy_score": 8.5, "adherence_score": 8.5, "conciseness_score": 8.5,
                    "strengths": ["Extracted basic information correctly."],
                    "weaknesses": [],
                    "justification": "Satisfactory execution for standard mock evaluation."
                }
            return LLMResponse(json.dumps(scores), time.time() - start_time)
            
        # Check if it's the meta-analysis prompt
        if "you are a senior ai research scientist" in prompt.lower():
            mock_report = """# Prompt Testing Comparative Analysis & Insights

## Executive Summary
This report analyzes the performance of **10 different prompt engineering strategies** evaluated on a customer support extraction and sentiment analysis task. The target task was to extract client contact details, order metadata, sentiment, and write operations action items from a high-urgency, high-frustration ticket.

The **highest-performing prompt** was **Low Temp (0.0)** (Overall Score: **9.43/10.0**), which leveraged a combination of **System Instructions**, **Few-Shot Examples**, and **Chain-of-Thought (CoT)** guidelines. The naive prompt was the worst performing due to lack of formatting structure and missed action items.

---

## Comparative Analysis of Core Techniques

### 1. Naive vs. System Prompting
*   **Naive Prompt (ID 1 - Score: 6.63):** Lacked organization. While it extracted most details, the information was in a wall of text that is difficult for human agents or database parses to scan.
*   **System Prompted (ID 2 - Score: 8.13):** Adding a professional role ("customer support analyst") and objective tone guidelines vastly improved the structure and readability.

### 2. Few-Shot Prompting
*   **Few-Shot Prompt (ID 3 - Score: 8.75):** Providing two explicit examples successfully coerced the LLM into matching the output format and field naming conventions. This resulted in highly predictable structures.

### 3. Chain-of-Thought (CoT)
*   **Chain-of-Thought (ID 4 - Score: 8.35):** By instructing the model to think step-by-step, it caught subtle details that other models missed (e.g. tracking label is only 'created' but not shipped, client needs order by tomorrow or wants a refund). However, this came at the expense of conciseness due to the verbose thinking text.

### 4. Combined Techniques (System + Few-Shot + CoT)
*   **System + Few-Shot + CoT (ID 5 - Score: 9.25):** The synergy of these techniques is clear. The CoT reasoning ensures facts are extracted carefully, while Few-Shot examples keep the final presentation concise and structured.

---

## Impact of Temperature
*   **Low Temp (0.0) (ID 6 - Score: 9.43):** Resulted in highly precise, deterministic extraction. No conversational fluff or introductory sentences were generated.
*   **Medium Temp (0.7) (ID 5 - Score: 9.25):** Standard creative range. Produced excellent output but occasionally added small variations in wording.
*   **High Temp (1.0) (ID 7 - Score: 8.08):** Had lower adherence to the few-shot template. The model added unnecessary pleasantries and slightly modified the section structures.

---

## Special Techniques & Formatting
*   **Role-Play Persona (ID 8 - Score: 8.00):** Embodying a sarcastic QA auditor was highly entertaining and followed instructions perfectly. However, the sarcastic commentary detracted from clear data scanning.
*   **JSON Constraints (ID 9 - Score: 9.58):** Excellent for programmatic pipelines. It output valid JSON schema compliance with zero markdown wrappers, which is extremely high value for software integrations.
*   **Multi-Step Deconstructed (ID 10 - Score: 8.50):** The deconstructed approach succeeded in generating a high-quality email draft alongside extraction because it separated concerns into explicit sequential steps.

---

## Key Recommendations
1.  **For Data Extraction Tasks:** Use **Low Temperature (0.0)** combined with **JSON Constraints** and a schema.
2.  **For Complex Reasoning Tasks:** Combine **System Instructions** + **Few-Shot Examples** + **Chain-of-Thought** reasoning.
3.  **To Standardize CLI Outputs:** Always provide concrete input-output examples (few-shot) in your prompts to maintain visual consistency.
"""
            return LLMResponse(mock_report, time.time() - start_time)

        # Predefined mock responses for the 10 variants on the Default Task
        # Check prompt variant matching based on ID or instructions
        if "Naive Prompt" in prompt or "tell me the client name, what order" in prompt:
            text = """The client is Sarah Rogers. She ordered a Premium Ergonomic Desk Chair (order number 98231) on June 25th for $349.99. Her email is s.rogers@email.com and phone is 555-0199. The issue is that the order hasn't arrived (it was due July 2nd) and the tracking TX-88271-AA shows "Label Created" at the warehouse. The sentiment is extremely angry/frustrated. The priority is High. Actions to take: trace tracking status, contact customer, refund/cancel order if not resolved today."""
            
        elif "System Prompted" in prompt or "objective, helpful tone" in system_instruction if system_instruction else False:
            text = """**Customer Support Ticket Analysis**

*   **Client Name:** Sarah Rogers
*   **Client Email:** s.rogers@email.com
*   **Client Phone:** 555-0199
*   **Order ID:** #98231
*   **Tracking Number:** TX-88271-AA
*   **Order Cost:** $349.99
*   **Key Issue:** The customer ordered a chair on June 25th, which was scheduled to arrive on July 2nd. As of July 9th, it has not arrived. Courier tracking indicates only that the shipping label has been created at the warehouse.
*   **Customer Sentiment:** Extremely Frustrated / Furious
*   **Priority Level:** High (cancellation threat, urgent presentation tomorrow)
*   **Recommended Actions:**
    1. Query the warehouse and courier regarding package TX-88271-AA immediately.
    2. Call the customer at 555-0199 to offer details and confirm cancellation/refund if shipping cannot be expedited to arrive tomorrow."""
            
        elif "Few-Shot Prompting" in prompt or "John" in prompt and "Sarah Rogers" in prompt:
            text = """Analysis:
Client Name: Sarah Rogers
Order ID: #98231
Tracking Number: TX-88271-AA
Email: s.rogers@email.com
Phone: 555-0199
Order Cost: $349.99
Key Issue: Order placed on June 25th has not arrived (due July 2nd). Tracking shows only "Label Created" at warehouse.
Sentiment: Extremely Angry
Priority: High
Recommended Action Items:
- Investigate warehouse shipping status for tracking TX-88271-AA.
- Contact customer by phone (555-0199) or email to resolve shipping urgency or issue a full refund of $349.99."""
            
        elif "Chain-of-Thought" in prompt or "<thinking>" in prompt or "think step-by-step" in prompt:
            text = """<thinking>
- Customer Name: Sarah Rogers
- Contact Info: s.rogers@email.com, 555-0199
- Order: #98231 ($349.99), Premium Ergonomic Desk Chair
- Shipping: Courier TX-88271-AA, Status: Label Created
- Urgency: High (client presentation tomorrow, current chair broken, threat to cancel order and request full refund)
- Sentiment: Furious / Negative
</thinking>

**Support Ticket Analysis**
1.  **Client:** Sarah Rogers (s.rogers@email.com | 555-0199)
2.  **Order Details:** ID #98231 ($349.99) | Tracking: TX-88271-AA (Label Created)
3.  **Sentiment:** Very negative (Furious)
4.  **Priority:** High / Urgent
5.  **Actions:** Contact warehouse to check on package; contact client to offer status and process refund/cancellation if it cannot arrive by tomorrow."""
            
        elif "System + Few-Shot + CoT" in prompt or "senior customer operations analyst" in system_instruction if system_instruction else False:
            if temperature == 0.0:
                text = """<thinking>
- Customer Name: Sarah Rogers
- Contact Info: s.rogers@email.com, 555-0199
- Order: #98231 ($349.99), Premium Ergonomic Desk Chair
- Shipping: Courier TX-88271-AA, Status: Label Created (warehouse stuck)
- Urgency: High (cancellation and refund threat, broken chair, presentation tomorrow)
- Sentiment: Extremely Frustrated / Angry
</thinking>

Analysis:
Client Name: Sarah Rogers
Order ID: #98231
Tracking Number: TX-88271-AA
Email: s.rogers@email.com
Phone: 555-0199
Order Cost: $349.99
Key Issue: Item ordered on June 25th was due July 2nd but is stuck at "Label Created" warehouse status. Customer threatens cancellation and refund if not resolved today.
Sentiment: Extremely Angry
Priority: High
Recommended Action Items:
- Conduct immediate warehouse inventory search for Order #98231.
- Place a phone call to Sarah Rogers at 555-0199 to provide shipping update or initiate cancellation and refund of $349.99."""
            elif temperature == 1.0:
                text = """<thinking>
- Client is Sarah Rogers. Contactable via s.rogers@email.com and 555-0199.
- Order details: #98231. Premium Ergonomic Desk Chair ($349.99). Shipping label: TX-88271-AA.
- Order is 1 week overdue (July 2nd delivery vs July 9th today). Label created but courier hasn't picked up.
- Sentiment: Highly aggravated, furious. First-time buyer.
- Urgency: Critical. Needs it by tomorrow for client presentation. Threatened cancellation and refund.
</thinking>

Analysis:
Client Name: Sarah Rogers
Order ID: #98231
Tracking Number: TX-88271-AA
Email: s.rogers@email.com
Phone: 555-0199
Order Cost: $349.99
Key Issue: Overdue order (ordered June 25th) stuck in "Label Created" stage at warehouse. Automated chat helper failed to resolve issue, causing extreme frustration.
Sentiment: Furious
Priority: High
Recommended Action Items:
- Escalate to the Warehouse Dispatch Manager to check why courier TX-88271-AA hasn't picked up the chair.
- Contact customer by phone (555-0199) immediately to explain status. If shipment cannot reach her by tomorrow, process order cancellation and $349.99 refund."""
            else:
                text = """<thinking>
- Client: Sarah Rogers
- Contact: s.rogers@email.com, 555-0199
- Order: #98231, Chair ($349.99)
- Tracking: TX-88271-AA (Label Created)
- Sentiment: Furious
- Priority: High
</thinking>

Analysis:
Client Name: Sarah Rogers
Order ID: #98231
Tracking Number: TX-88271-AA
Email: s.rogers@email.com
Phone: 555-0199
Order Cost: $349.99
Key Issue: Ordered Premium Ergonomic Desk Chair on June 25th (expected July 2nd). Currently July 9th and status shows label created but not picked up.
Sentiment: Extremely Angry
Priority: High
Recommended Action Items:
- Escalate tracking number TX-88271-AA to warehouse operations.
- Contact Sarah Rogers at s.rogers@email.com or 555-0199 to coordinate a solution (expedited ship or cancellation/refund)."""
                
        elif "sarcastic, cynical QA engineer" in system_instruction if system_instruction else False:
            text = """Oh, brilliant. Another classic victory for our cutting-edge automated chat helper! We successfully kept a furious customer looping in a tracking number checker until she decided she wants to cancel and never buy from us again. Excellent work, team!

Here's the wreckage for whoever has to fix this manually:
- **Frustrated Target:** Sarah Rogers (s.rogers@email.com | 555-0199 - call her before she writes a 1-star Yelp review).
- **The Undelivered Booty:** Order #98231, a Premium Ergonomic Desk Chair that cost her $349.99. 
- **The Tracking Lie:** TX-88271-AA. The system claims "Label Created" at our warehouse. Translation: it's sitting on a pallet next to the coffee machine, untouched by human hands or courier trucks.
- **Urgency:** Code Red. Her chair is broken, she has a remote client presentation tomorrow, and she's ready to pull the plug and get a full refund of $349.99 today.
- **Priority:** High. Unless someone does actual human work today, we lose $349.99 and a customer."""
            
        elif json_mode or "client_name" in prompt:
            text = """{
  "client_name": "Sarah Rogers",
  "order_id": "98231",
  "tracking_number": "TX-88271-AA",
  "client_email": "s.rogers@email.com",
  "client_phone": "555-0199",
  "order_price_usd": 349.99,
  "issue_summary": "Order placed June 25th was due July 2nd. Still hasn't arrived on July 9th. Tracking is stuck at Label Created.",
  "customer_sentiment": "Furious",
  "priority_level": "High",
  "action_items": [
    "Contact warehouse dispatcher to trace order 98231",
    "Call Sarah Rogers at 555-0199 immediately",
    "Initiate order cancellation and full refund of $349.99 if order cannot arrive by tomorrow"
  ]
}"""
            
        elif "Step 1: Extract" in prompt or "automated support classifier" in system_instruction if system_instruction else False:
            text = """Step 1: Contact and Order Details
- Name: Sarah Rogers
- Email: s.rogers@email.com
- Phone: 555-0199
- Order ID: #98231
- Tracking: TX-88271-AA
- Price: $349.99

Step 2: Urgency Analysis
- Urgency sentence: "I need this chair by tomorrow because I have a major remote client presentation and my current chair is broken."
- Sentiment: Extremely Frustrated / Furious
- Priority: High

Step 3: Customer Email Draft
Subject: Update on your Premium Ergonomic Desk Chair Order #98231

Dear Sarah,

I sincerely apologize for the delay in shipping your order #98231 and the unhelpful experience you had with our automated chat assistant. I understand you have an important client presentation tomorrow and need this chair immediately.

I have contacted our warehouse manager to locate your chair (Tracking: TX-88271-AA) right away. If we cannot guarantee delivery to you by tomorrow, we will immediately cancel your order and issue a full refund of $349.99 as requested. I will call you at 555-0199 shortly to discuss options.

Best regards,
Customer Support Operations Manager"""
        else:
            text = "Mock LLM Response for prompt: " + prompt[:50] + "..."
            
        execution_time = time.time() - start_time
        return LLMResponse(text, execution_time)

def get_client(provider: str, api_key: str, model_name: Optional[str] = None) -> BaseLLMClient:
    """Factory to get the appropriate LLM client."""
    provider = provider.lower().strip()
    if provider == "gemini":
        model = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        return GeminiClient(api_key=api_key, model_name=model)
    elif provider == "groq":
        model = model_name or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        return GroqClient(api_key=api_key, model_name=model)
    elif provider == "mock":
        return MockClient()
    else:
        raise ValueError(f"Unsupported provider: {provider}. Must be 'gemini', 'groq', or 'mock'.")
