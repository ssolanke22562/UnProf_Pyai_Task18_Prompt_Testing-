import os
import sys
import time
import datetime
import concurrent.futures
from typing import List, Tuple, Optional

# Force stdout and stderr to use UTF-8 encoding to prevent UnicodeEncodeError on Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import questionary
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt, Confirm
from rich import print as rprint

# Local module imports
from llm_client import get_client, BaseLLMClient, LLMResponse
from prompt_generator import (
    PromptVariant,
    get_default_prompt_variants,
    generate_custom_prompts,
    DEFAULT_INPUT_TICKET,
    DEFAULT_TASK_DESCRIPTION
)
from evaluator import evaluate_response, generate_meta_analysis, EvaluationResult

console = Console()

def print_welcome_banner():
    """Prints a styled startup banner."""
    console.print("\n")
    banner = """
  [bold magenta]┌──────────────────────────────────────────────────────────┐[/bold magenta]
  [bold magenta]│[/bold magenta]   [bold white]🚀  PROMPT TESTING & OPTIMIZATION CLI TOOL[/bold white]          [bold magenta]│[/bold magenta]
  [bold magenta]│[/bold magenta]   [dim white]Compare 10 prompting strategies side-by-side[/dim white]        [bold magenta]│[/bold magenta]
  [bold magenta]└──────────────────────────────────────────────────────────┘[/bold magenta]
    """
    console.print(banner)

def get_api_credentials() -> Tuple[str, str, str]:
    """Interactively guides the user to select provider, model, and enter key."""
    # 1. Choose Provider
    provider = questionary.select(
        "Choose an LLM Provider:",
        choices=[
            "Gemini",
            "Groq",
            "Mock (Offline Demo)"
        ]
    ).ask()
    
    if not provider:
        console.print("[red]Operation cancelled by user.[/red]")
        sys.exit(0)
        
    if provider.startswith("Mock"):
        return "mock", "mock", "mock-model"
        
    provider = provider.lower()
    
    # 2. Determine default model and load credentials
    if provider == "gemini":
        default_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        api_key = os.getenv("GEMINI_API_KEY", "")
        env_var_name = "GEMINI_API_KEY"
    elif provider == "groq":
        default_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        api_key = os.getenv("GROQ_API_KEY", "")
        env_var_name = "GROQ_API_KEY"
    else:
        default_model = "llama-3.3-70b-versatile"
        api_key = ""
        env_var_name = "GROQ_API_KEY"

    # 3. Enter key if not found in .env
    if not api_key:
        console.print(f"\n[yellow]⚠️  {env_var_name} not found in environment or .env file.[/yellow]")
        api_key = questionary.password(
            f"Please enter your {provider.capitalize()} API Key:"
        ).ask()
        
        if not api_key:
            console.print("[red]API Key is required to run tests. Exiting.[/red]")
            sys.exit(1)
    else:
        console.print(f"[green]✔ Loaded {env_var_name} from environment.[/green]")
        
    # 4. Select Model
    change_model = Confirm.ask(f"Use default model [cyan]{default_model}[/cyan]?", default=True)
    model_name = default_model
    if not change_model:
        model_name = Prompt.ask("Enter model name (e.g. llama-3.3-70b-versatile, gemini-2.5-pro)", default=default_model)
        
    return provider, api_key, model_name

def select_task_data(client: BaseLLMClient) -> Tuple[str, str, List[PromptVariant]]:
    """Lets the user select the default task or write a custom one with meta-prompting."""
    task_choice = questionary.select(
        "Select prompt testing task:",
        choices=[
            "1. Default Demo: Customer Support Ticket Extraction & Sentiment",
            "2. Custom Task: Input your own task and have AI generate 10 prompts"
        ]
    ).ask()
    
    if not task_choice:
        console.print("[red]Operation cancelled. Exiting.[/red]")
        sys.exit(0)
        
    if task_choice.startswith("1"):
        # Default Task
        task_desc = DEFAULT_TASK_DESCRIPTION
        input_data = DEFAULT_INPUT_TICKET
        variants = get_default_prompt_variants()
        
        console.print(Panel(
            f"[bold cyan]Task Description:[/bold cyan]\n{task_desc}\n\n"
            f"[bold cyan]Input Data Snippet:[/bold cyan]\n{input_data[:250]}...",
            title="[bold green]Default Task Details[/bold green]",
            border_style="green"
        ))
        
        return task_desc, input_data, variants
    else:
        # Custom Task
        task_desc = Prompt.ask("\n[bold cyan]Enter custom Task Description[/bold cyan] (e.g., Summarize meeting transcripts into action items)")
        input_data = Prompt.ask("[bold cyan]Enter Sample Input Data/Context[/bold cyan]")
        
        variants = []
        with console.status("[bold yellow]Generating 10 prompt strategies using meta-prompting...[/bold yellow]"):
            try:
                variants = generate_custom_prompts(task_desc, input_data, client)
            except Exception as e:
                console.print(f"\n[bold red]❌ Meta-prompting failed to generate variants: {str(e)}[/bold red]")
                console.print("[yellow]Falling back to running Default Demo Task instead.[/yellow]")
                time.sleep(2)
                return DEFAULT_TASK_DESCRIPTION, DEFAULT_INPUT_TICKET, get_default_prompt_variants()
                
        console.print(f"\n[bold green]✔ Successfully generated 10 prompt strategies for your task![/bold green]\n")
        return task_desc, input_data, variants

def print_variants_table(variants: List[PromptVariant]):
    """Displays a summary table of the 10 prompt variants before running."""
    table = Table(title="[bold magenta]10 Prompt Testing Strategies to Run[/bold magenta]", border_style="magenta")
    table.add_column("ID", justify="right", style="cyan")
    table.add_column("Strategy Name", style="bold white")
    table.add_column("Temperature", justify="right", style="yellow")
    table.add_column("Description", style="dim white")
    
    for v in variants:
        table.add_row(
            str(v.id),
            v.name,
            f"{v.temperature:.1f}",
            v.description
        )
    console.print(table)

def execute_prompt_tests(
    provider: str,
    api_key: str,
    model_name: str,
    task_desc: str,
    input_data: str,
    variants: List[PromptVariant]
) -> List[Tuple[PromptVariant, LLMResponse, EvaluationResult]]:
    """Runs all 10 prompts and scores them using LLM-as-a-judge concurrently."""
    
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
    
    results = []
    client = get_client(provider, api_key, model_name)
    
    with Progress(
        SpinnerColumn(spinner_name="dots"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=40),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        
        # Phase 1: Generate response for each variant
        gen_task = progress.add_task("[green]Executing 10 prompt test variations...", total=10)
        
        def run_variant(v: PromptVariant) -> Tuple[PromptVariant, LLMResponse]:
            resp = client.generate(
                prompt=v.prompt_text,
                system_instruction=v.system_instruction,
                temperature=v.temperature,
                json_mode=v.json_mode
            )
            progress.update(gen_task, advance=1)
            return v, resp
            
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(run_variant, v) for v in variants]
            generated = [f.result() for f in concurrent.futures.as_completed(futures)]
            
        generated.sort(key=lambda x: x[0].id)
        
        # Phase 2: Run judge evaluations
        eval_task = progress.add_task("[cyan]Evaluating responses with LLM-as-a-judge...", total=10)
        
        def run_eval(v: PromptVariant, resp: LLMResponse) -> Tuple[PromptVariant, LLMResponse, EvaluationResult]:
            eval_res = evaluate_response(
                task=task_desc,
                input_data=input_data,
                variant=v,
                response_text=resp.text,
                client=client
            )
            progress.update(eval_task, advance=1)
            return v, resp, eval_res
            
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(run_eval, v, resp) for v, resp in generated]
            evaluated_results = [f.result() for f in concurrent.futures.as_completed(futures)]
            
        evaluated_results.sort(key=lambda x: x[0].id)
        return evaluated_results

def format_score(score: float) -> str:
    """Applies color formatting to scores based on value."""
    if score >= 8.5:
        return f"[bold green]{score:.2f}[/bold green]"
    elif score >= 7.0:
        return f"[green]{score:.2f}[/green]"
    elif score >= 5.0:
        return f"[yellow]{score:.2f}[/yellow]"
    else:
        return f"[bold red]{score:.2f}[/bold red]"

def display_summary_table(results: List[Tuple[PromptVariant, LLMResponse, EvaluationResult]]):
    """Outputs the styled table showing the comparison of all prompts."""
    table = Table(title="\n[bold green]🏆 Prompt Strategy Comparison Summary[/bold green]", border_style="green")
    
    table.add_column("ID", justify="right", style="cyan")
    table.add_column("Strategy Name", style="bold white")
    table.add_column("Temp", justify="right")
    table.add_column("Size (chars)", justify="right", style="dim white")
    table.add_column("Time (sec)", justify="right", style="dim white")
    table.add_column("Clarity", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Adherence", justify="right")
    table.add_column("Overall Score", justify="right")
    table.add_column("Key Strength", style="italic white")
    
    for variant, resp, eval_res in results:
        char_len = len(resp.text) if resp.success else 0
        exec_time = f"{resp.execution_time:.2f}s" if resp.success else "N/A"
        
        strength = eval_res.strengths[0] if eval_res.strengths else "N/A"
        if len(strength) > 35:
            strength = strength[:32] + "..."
            
        table.add_row(
            str(variant.id),
            variant.name,
            f"{variant.temperature:.1f}",
            str(char_len),
            exec_time,
            format_score(eval_res.clarity_score),
            format_score(eval_res.accuracy_score),
            format_score(eval_res.adherence_score),
            format_score(eval_res.overall_score),
            strength
        )
    console.print(table)

def handle_export(
    task_desc: str,
    input_data: str,
    results: List[Tuple[PromptVariant, LLMResponse, EvaluationResult]],
    meta_report: str
):
    """Saves the prompt runs, evaluations, and final analysis report to a local markdown file."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"prompt_testing_report_{timestamp}.md"
    
    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"# Prompt Testing & Optimization Report\n")
            f.write(f"**Date:** {datetime.date.today().isoformat()}\n\n")
            f.write(f"## Task Description\n{task_desc}\n\n")
            f.write(f"## Input Data / Context\n```text\n{input_data.strip()}\n```\n\n")
            
            f.write(f"## Comparison Summary Table\n")
            f.write(
                "| ID | Strategy Name | Temp | Response Size | Execution Time | Clarity | Accuracy | Adherence | Overall Score |\n"
            )
            f.write(
                "|---|---|---|---|---|---|---|---|---|\n"
            )
            for variant, resp, eval_res in results:
                f.write(
                    f"| {variant.id} | {variant.name} | {variant.temperature:.1f} | {len(resp.text)} chars | {resp.execution_time:.2f}s | {eval_res.clarity_score:.1f}/10 | {eval_res.accuracy_score:.1f}/10 | {eval_res.adherence_score:.1f}/10 | **{eval_res.overall_score:.2f}**/10 |\n"
                )
            f.write("\n\n")
            
            f.write(f"## AI Judge Meta-Analysis & Insights\n")
            f.write(meta_report)
            f.write("\n\n")
            
            f.write(f"## Detailed Prompts and Outputs\n\n")
            for variant, resp, eval_res in results:
                f.write(f"### Prompt {variant.id}: {variant.name}\n")
                f.write(f"**Description:** {variant.description}  \n")
                f.write(f"**Temperature:** {variant.temperature} | **JSON Mode:** {variant.json_mode}  \n")
                if variant.system_instruction:
                    f.write(f"**System Instruction:**\n> {variant.system_instruction}\n\n")
                f.write(f"#### Prompt Text:\n```text\n{variant.prompt_text}\n```\n\n")
                
                f.write(f"#### LLM Response Output:\n```text\n{resp.text}\n```\n\n")
                
                f.write(f"#### Judge Evaluation:\n")
                f.write(f"- **Overall Score:** {eval_res.overall_score:.2f}/10\n")
                f.write(f"- **Clarity Score:** {eval_res.clarity_score:.1f}/10\n")
                f.write(f"- **Accuracy Score:** {eval_res.accuracy_score:.1f}/10\n")
                f.write(f"- **Adherence Score:** {eval_res.adherence_score:.1f}/10\n")
                f.write(f"- **Conciseness Score:** {eval_res.conciseness_score:.1f}/10\n\n")
                
                f.write(f"**Justification:**  \n{eval_res.justification}\n\n")
                
                f.write(f"**Strengths:**\n")
                for s in eval_res.strengths:
                    f.write(f"- {s}\n")
                f.write("\n")
                
                f.write(f"**Weaknesses:**\n")
                for w in eval_res.weaknesses:
                    f.write(f"- {w}\n")
                f.write("\n---\n\n")
                
        console.print(f"\n[bold green]✔ Report successfully exported to: [underline]{filename}[/underline][/bold green]\n")
    except Exception as e:
        console.print(f"[bold red]❌ Failed to export report: {str(e)}[/bold red]")

def browse_details(results: List[Tuple[PromptVariant, LLMResponse, EvaluationResult]]):
    """Allows user to inspect the exact prompt, response, and scoring for any test."""
    while True:
        choices = [
            f"{v.id}. {v.name} (Score: {eval_res.overall_score})" 
            for v, _, eval_res in results
        ] + ["Back to Main Menu"]
        
        selection = questionary.select(
            "Select a prompt variant to inspect:",
            choices=choices
        ).ask()
        
        if not selection or selection == "Back to Main Menu":
            break
            
        variant_id = int(selection.split(".")[0])
        variant, resp, eval_res = results[variant_id - 1]
        
        # Render a nice detailed panel
        console.print("\n")
        console.print(Panel(
            f"[bold magenta]System Instruction:[/bold magenta]\n{variant.system_instruction or 'None'}\n\n"
            f"[bold magenta]Prompt Text:[/bold magenta]\n{variant.prompt_text[:800]}..." if len(variant.prompt_text) > 800 else f"[bold magenta]Prompt Text:[/bold magenta]\n{variant.prompt_text}",
            title=f"[bold cyan]Prompt Details: {variant.name}[/bold cyan]",
            border_style="cyan"
        ))
        
        console.print(Panel(
            resp.text,
            title="[bold yellow]Model Response[/bold yellow]",
            border_style="yellow"
        ))
        
        strengths_str = "\n".join([f"- {s}" for s in eval_res.strengths])
        weaknesses_str = "\n".join([f"- {w}" for w in eval_res.weaknesses])
        
        console.print(Panel(
            f"[bold green]Overall Score: {eval_res.overall_score:.2f} / 10.0[/bold green]\n"
            f"  - Clarity: {eval_res.clarity_score}/10\n"
            f"  - Accuracy: {eval_res.accuracy_score}/10\n"
            f"  - Adherence: {eval_res.adherence_score}/10\n"
            f"  - Conciseness: {eval_res.conciseness_score}/10\n\n"
            f"[bold cyan]Judge Justification:[/bold cyan]\n{eval_res.justification}\n\n"
            f"[bold green]Strengths:[/bold green]\n{strengths_str or 'None'}\n\n"
            f"[bold red]Weaknesses:[/bold red]\n{weaknesses_str or 'None'}",
            title="[bold green]LLM Judge Feedback[/bold green]",
            border_style="green"
        ))
        
        questionary.press_any_key_to_continue().ask()

def main():
    print_welcome_banner()
    
    # Check for CLI arguments
    import argparse
    parser = argparse.ArgumentParser(description="Prompt Testing CLI Tool")
    parser.add_argument("--demo", action="store_true", help="Run in mock/demo mode instantly without prompts")
    args = parser.parse_args()

    if args.demo:
        provider = "mock"
        api_key = "mock"
        model_name = "mock-model"
        task_desc = DEFAULT_TASK_DESCRIPTION
        input_data = DEFAULT_INPUT_TICKET
        variants = get_default_prompt_variants()
        
        console.print("[bold yellow]Running in Instant Mock Demo Mode...[/bold yellow]\n")
        print_variants_table(variants)
        
        results = execute_prompt_tests(
            provider, api_key, model_name, task_desc, input_data, variants
        )
        
        meta_analysis_report = ""
        with console.status("[bold magenta]Generating comparative prompt insights report...[/bold magenta]"):
            try:
                meta_analysis_report = generate_meta_analysis(task_desc, results, get_client(provider, api_key, model_name))
            except Exception as e:
                meta_analysis_report = f"Failed to generate meta-analysis report: {str(e)}"
                
        display_summary_table(results)
        
        console.print("\n[bold magenta]AI Judge Meta-Analysis & Insights[/bold magenta]")
        console.print(Panel(
            Markdown(meta_analysis_report),
            title="[bold magenta]AI Judge Meta-Analysis & Insights[/bold magenta]",
            border_style="magenta",
            padding=(1, 2)
        ))
        
        handle_export(task_desc, input_data, results, meta_analysis_report)
        console.print("\n[bold green]Instant Mock Demo completed successfully! 🎉[/bold green]\n")
        return

    # 1. API Keys & Models Setup
    provider, api_key, model_name = get_api_credentials()
    
    # Create client for initial task setup (generating prompts if custom)
    client = get_client(provider, api_key, model_name)
    
    # 2. Select / Create Task
    task_desc, input_data, variants = select_task_data(client)
    
    # Show variants table
    print_variants_table(variants)
    
    # 3. Confirm & Run
    run_test = Confirm.ask("\nReady to run the 10 prompt strategies?", default=True)
    if not run_test:
        console.print("[yellow]Exiting tool without running.[/yellow]")
        sys.exit(0)
        
    console.print("\n")
    results = execute_prompt_tests(
        provider, api_key, model_name, task_desc, input_data, variants
    )
    
    # Generate insights report
    meta_analysis_report = ""
    with console.status("[bold magenta]Generating comparative prompt insights report...[/bold magenta]"):
        try:
            meta_analysis_report = generate_meta_analysis(task_desc, results, client)
        except Exception as e:
            meta_analysis_report = f"Failed to generate meta-analysis report: {str(e)}"
            
    # Display table of results
    display_summary_table(results)
    
    # 4. Results Menu Loop
    while True:
        menu_choice = questionary.select(
            "\nChoose an action:",
            choices=[
                "1. Browse Detailed Responses & Evaluations",
                "2. View Meta-Analysis Prompt Insights Report",
                "3. Export Findings & Report to Markdown File",
                "4. Exit"
            ]
        ).ask()
        
        if not menu_choice or menu_choice.endswith("Exit"):
            console.print("\n[bold magenta]Thank you for using Prompt Tester! Goodbye. 👋[/bold magenta]\n")
            break
            
        if menu_choice.startswith("1"):
            browse_details(results)
        elif menu_choice.startswith("2"):
            console.print("\n")
            console.print(Panel(
                Markdown(meta_analysis_report),
                title="[bold magenta]AI Judge Meta-Analysis & Insights[/bold magenta]",
                border_style="magenta",
                padding=(1, 2)
            ))
            questionary.press_any_key_to_continue().ask()
        elif menu_choice.startswith("3"):
            handle_export(task_desc, input_data, results, meta_analysis_report)
            questionary.press_any_key_to_continue().ask()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[red]Process interrupted by user. Exiting.[/red]")
        sys.exit(0)
