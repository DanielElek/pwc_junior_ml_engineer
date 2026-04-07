import sys
from graph import graph
from ingest import get_vectorstore

def main():
    """
    Main entry point for the Corrective RAG terminal CLI.
    """
    print("\n---Welcome to the Corrective RAG (CRAG) Assistant---")
    print("Mode:", sys.argv[1] if len(sys.argv) > 1 else "Interactive")
    print("---------------------------------------------------\n")

    # Ensure vectorstore is initialized
    print("Checking Vector Store...")
    get_vectorstore()
    print("Vector Store Ready.\n")

    while True:
        try:
            query = input("Ask a question (or type 'exit' to quit): ")
            if query.lower() in ["exit", "quit", "q"]:
                break
            
            # Initial state
            inputs = {"question": query}
            
            # Run graph
            print("\n---Executing Agentic Flow---\n")
            
            for output in graph.stream(inputs):
                for key, value in output.items():
                    print(f"Node '{key}' completed.")
                    # If it's the final generation, print it
                    if "generation" in value:
                        print("\n---Final Response---")
                        print(value["generation"])
                        print("--------------------\n")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error occurred: {e}")

if __name__ == "__main__":
    main()
