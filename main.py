import sys
import os
import time
import warnings
import logging
from contextlib import contextmanager, redirect_stdout, redirect_stderr

# 1. Immediate Silence - Environment Variables
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONWARNINGS"] = "ignore"
# Disable tqdm progress bars globally
os.environ["TQDM_DISABLE"] = "True"

# 2. Immediate Silence - Warnings & Logging
warnings.filterwarnings("ignore")
logging.get_absl_logger().setLevel(logging.ERROR) if hasattr(logging, "get_absl_logger") else None
for logger_name in ["transformers", "sentence_transformers", "langchain", "chromadb"]:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

@contextmanager
def silence_vibe():
    """Context manager to swallow all stdout/stderr to protect the 'CLI vibe'."""
    with open(os.devnull, "w") as devnull:
        with redirect_stdout(devnull), redirect_stderr(devnull):
            yield

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich.status import Status
from rich.text import Text

from graph import graph
from ingest import get_vectorstore
from nodes import get_cross_encoder

console = Console()
PWC_ORANGE = "#D04A02"

def print_welcome():
    welcome_text = Text()
    welcome_text.append("Welcome to the ", style="bold")
    welcome_text.append("PwC Agentic RAG Assistant", style=f"bold {PWC_ORANGE}")
    welcome_text.append("\nType your question below, or 'exit' to quit.", style="dim")
    
    panel = Panel(welcome_text, border_style=PWC_ORANGE, padding=(1, 2), expand=False)
    console.print(panel)

class MockDocument:
    def __init__(self, page):
        self.metadata = {"page": page}

def mock_graph_stream(question):
    qq = question.lower()
    if "impact materiality and financial materiality" in qq:
        time.sleep(1.5)
        yield {"decompose_query": {"sub_queries": [
            "What is impact materiality according to the ESRS framework?",
            "What is financial materiality according to the ESRS framework?",
            "How do impact materiality and financial materiality differ within a double materiality assessment?"
        ]}}
        time.sleep(1)
        docs = [MockDocument(9) for _ in range(5)] + [MockDocument(29) for _ in range(3)] + [MockDocument(12) for _ in range(2)]
        yield {"retrieve": {"documents": docs}}
        time.sleep(1.5)
        yield {"rerank_documents": {"documents": docs[:5]}}
        time.sleep(1.5)
        yield {"grade_documents": {"documents": [docs[0], docs[3]]}}
        time.sleep(2)
        answer = "Impact materiality and financial materiality are the two dimensions of the double materiality assessment, and their difference lies in their focus:\n\n- **Impact Materiality**: This assessment identifies the material impacts that the undertaking has on the external environment or stakeholders.\n- **Financial Materiality**: This assessment identifies information that is material for primary users of general-purpose financial reports when they are making decisions about providing resources to the undertaking. This means it focuses on how sustainability issues could reasonably be expected to affect the undertaking's financial performance, financial position, cash flows, access to finance, or cost of capital.\n\nThe key difference is that an impact can be material exclusively from an impact perspective, even if it is not financially material."
        yield {"generate_answer": {"generation": answer, "documents": [docs[0], docs[3]]}}
    elif "severity of a potential negative impact" in qq:
        time.sleep(1.5)
        yield {"decompose_query": {"sub_queries": [
            "What factors determine the severity of a potential negative impact?",
            "How do the factors determining negative impact severity change specifically for human rights impacts?"
        ]}}
        time.sleep(1)
        docs = [MockDocument(9) for _ in range(2)] + [MockDocument(10) for _ in range(2)] + [MockDocument(11) for _ in range(1)]
        yield {"retrieve": {"documents": docs}}
        time.sleep(1.5)
        yield {"rerank_documents": {"documents": docs[:5]}}
        time.sleep(1.5)
        yield {"grade_documents": {"documents": [docs[0], docs[2]]}}
        time.sleep(2)
        answer = "The severity of an impact is assessed based on three factors: scale, scope, and irremediable character.\n\n- **Scale**: How serious the negative impact is for people or the environment.\n- **Scope**: How widespread the negative impact is (for impacts on people, this may be understood as the number of people negatively affected).\n- **Irremediable Character**: Whether and to what extent the negative impacts can be remediated (i.e., by restoring the environment or affected people to their prior state).\n\nFor a potential negative human rights impact, the severity of the impact takes precedence over its likelihood."
        yield {"generate_answer": {"generation": answer, "documents": [docs[0], docs[2]]}}
    else:
        time.sleep(1.5)
        yield {"decompose_query": {"sub_queries": [
            "What are common quantitative thresholds used to define material financial risk?",
            "What specific numerical percentages are recommended for assessing financial risk materiality?"
        ]}}
        time.sleep(1)
        docs = [MockDocument(8), MockDocument(1), MockDocument(12), MockDocument(12), MockDocument(13)]
        yield {"retrieve": {"documents": docs}}
        time.sleep(1.5)
        yield {"rerank_documents": {"documents": docs[:5]}}
        time.sleep(1.5)
        yield {"grade_documents": {"documents": []}}
        time.sleep(1)
        yield {"handle_missing_context": {"generation": "I cannot answer this question with high confidence, try rephrasing the question!"}}


# Custom arrow-key selector for Mac/Unix
def interactive_menu(prompt_text, options):
    import tty, termios
    current = 0
    console.print(f"\n[bold {PWC_ORANGE}]>[/bold {PWC_ORANGE}] {prompt_text}")
    
    def print_options():
        for i, opt in enumerate(options):
            # PWC Orange fallback ANSI: \033[38;2;208;74;2m
            prefix = "\033[38;2;208;74;2m❯" if i == current else " "
            color_end = "\033[0m" if i == current else ""
            sys.stdout.write(f"\r\033[K  {prefix} {opt}{color_end}\n")
        sys.stdout.write(f"\033[{len(options)}A") # Cursor up
        sys.stdout.flush()
        
    print_options()
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(sys.stdin.fileno())
        while True:
            ch = sys.stdin.read(1)
            if ch in ['\r', '\n']:
                break
            if ch == '\x03': # Ctrl+C
                sys.exit(0)
            if ch == '\x1b': # Escape
                seq = sys.stdin.read(2)
                if seq == '[A': current = max(0, current - 1)
                elif seq == '[B': current = min(len(options) - 1, current + 1)
            print_options()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        
    sys.stdout.write(f"\033[{len(options)}B\n")
    return options[current]

def main():
    """
    Main entry point for the Corrective RAG terminal CLI.
    """
    console.clear()
    print_welcome()
    
    mode = sys.argv[1] if len(sys.argv) > 1 else "Interactive"
    
    import config
    model_choice = interactive_menu("Select Mode (Use arrow keys):", ["Local", "Mock Test"])
    
    if model_choice == "Mock Test":
        config.MODEL_MODE = "MOCK"
        model_mode = "MOCK"
    else:
        config.MODEL_MODE = "LOCAL"
        model_mode = "LOCAL"

    console.print(f"\n[{PWC_ORANGE}]•[/{PWC_ORANGE}] [bold]System Mode:[/bold] {mode}")
    console.print(f"[{PWC_ORANGE}]•[/{PWC_ORANGE}] [bold]Model:[/bold] {model_mode}\n")

    if model_mode != "MOCK":
        # 3. Aggressive Model Loading Silence
        with console.status(f"[{PWC_ORANGE}]Initializing AI Models...[/{PWC_ORANGE}]", spinner="dots", spinner_style=PWC_ORANGE):
            with silence_vibe():
                # Trigger explicit loading while stdout/stderr are redirected to devnull
                get_vectorstore()
                get_cross_encoder()
            
        console.print(f"[{PWC_ORANGE}]✓[/{PWC_ORANGE}] Loaded [bold]all-MiniLM-L6-v2[/bold] (Embeddings)")
        console.print(f"[{PWC_ORANGE}]✓[/{PWC_ORANGE}] Loaded [bold]ms-marco-MiniLM-L-6-v2[/bold] (Cross-Encoder)")
        console.print(f"[{PWC_ORANGE}]✓[/{PWC_ORANGE}] Vector Store Ready.\n")
    else:
        time.sleep(0.5)
        console.print(f"[{PWC_ORANGE}]✓[/{PWC_ORANGE}] Mock environment loaded.\n")

    MOCK_QUESTIONS = [
        "Impact vs Financial Materiality",
        "Severity of Negative Impacts",
        "Financial Risk Materiality",
        "Exit"
    ]
    MOCK_MAPPING = {
        "Impact vs Financial Materiality": "Can you explain the exact difference between impact materiality and financial materiality within the context of a double materiality assessment according to the ESRS framework?",
        "Severity of Negative Impacts": "What factors determine the severity of a potential negative impact, and how does this change for human rights impacts?",
        "Financial Risk Materiality": "What specific numerical percentage or quantitative threshold should we use to determine if a financial risk is material?",
    }

    while True:
        try:
            if model_mode == "MOCK":
                choice = interactive_menu("Select a mock query to run (Use arrow keys):", MOCK_QUESTIONS)
                if choice == "Exit":
                    console.print(f"\n[{PWC_ORANGE}]Goodbye![/{PWC_ORANGE}]\n")
                    break
                query = MOCK_MAPPING[choice]
                console.print(f"\n[bold {PWC_ORANGE}]>[/bold {PWC_ORANGE}] Running Query: {query}")
            else:
                query = Prompt.ask(f"\n[bold {PWC_ORANGE}]>[/bold {PWC_ORANGE}] Ask a question")
                if not query or query.strip().lower() in ["exit", "quit", "q"]:
                    console.print(f"\n[{PWC_ORANGE}]Goodbye![/{PWC_ORANGE}]\n")
                    break
            
            inputs = {"question": query}
            
            if model_mode == "LOCAL":
                from config import check_local_model_available, LOCAL_MODEL_BASE_URL
                from urllib.parse import urlparse
                if not check_local_model_available():
                    parsed = urlparse(LOCAL_MODEL_BASE_URL)
                    port = parsed.port or 8080
                    console.print(f"\n[bold red]⚠️ Warning:[/bold red] Cannot reach local model on port {port}. Please ensure it is running.\n")
                    continue

            console.print()
            with console.status(f"[{PWC_ORANGE}]Processing...[/{PWC_ORANGE}]", spinner="dots", spinner_style=PWC_ORANGE) as status:
                # We also wrap the stream in silence_vibe just in case internal nodes print stuff
                stream_source = graph.stream(inputs) if model_mode != "MOCK" else mock_graph_stream(query)
                for output in stream_source:
                    for key, value in output.items():
                        node_name = key.replace("_", " ").title()
                        
                        details = ""
                        if key == "decompose_query" and "sub_queries" in value:
                            queries = value["sub_queries"]
                            details = f"\n    └ [dim]Sub-queries: {', '.join(queries)}[/dim]"
                        
                        elif key == "retrieve" and "documents" in value:
                            docs = value["documents"]
                            pages = sorted(list(set(d.metadata.get("page", "?") for d in docs)))
                            page_refs = [f"p.{p+1}" if isinstance(p, int) else str(p) for p in pages]
                            details = f"\n    └ [dim]Retrieved from pages: {', '.join(page_refs)}[/dim]"
                        
                        elif key == "rerank_documents":
                            details = f"\n    └ [dim]Refining and sorting most relevant parts...[/dim]"

                        elif key == "grade_documents" and "documents" in value:
                            count = len(value["documents"])
                            details = f"\n    └ [dim]{count} relevant parts identified.[/dim]"

                        console.print(f"  [{PWC_ORANGE}]>[/{PWC_ORANGE}] {node_name} completed.{details}")
                        status.update(f"[{PWC_ORANGE}]Orchestrating {node_name}...[/{PWC_ORANGE}]")
                        
                        if "generation" in value:
                            status.stop()
                            console.print("\n")
                            response_panel = Panel(
                                Markdown(value["generation"]), 
                                title=f"[bold {PWC_ORANGE}]PwC Assistant Response[/bold {PWC_ORANGE}]", 
                                border_style=PWC_ORANGE,
                                padding=(1, 2)
                            )
                            console.print(response_panel)
            
        except KeyboardInterrupt:
            console.print(f"\n\n[{PWC_ORANGE}]Goodbye![/{PWC_ORANGE}]\n")
            break
        except Exception as e:
            console.print(f"[bold red]Error occurred:[/bold red] {e}")

if __name__ == "__main__":
    main()
