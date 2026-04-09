from config import check_local_llm_connection, LOCAL_LLM_IP, LOCAL_LLM_PORT
print(f"Checking connection to {LOCAL_LLM_IP}:{LOCAL_LLM_PORT}...")
reachable = check_local_llm_connection()
print(f"Reachable: {reachable}")
