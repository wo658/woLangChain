from langchain_ollama.chat_models import ChatOllama
import sys

models = ["qwen3:4b", "qwen3:8b"]

print("Starting reproduction test with updated buffering logic...")

for model_name in models:
    print(f"\n{'='*60}")
    print(f"Testing model: {model_name} with reasoning=False")
    print(f"{'='*60}")
    try:
        # reasoning=False request to LangChain
        # This triggers the _process_thinking_buffer logic in ChatOllama
        llm = ChatOllama(model=model_name, reasoning=False)
        response = llm.invoke("what is 5+5?")
        
        print("--- Output Content ---")
        print(response.content)
        print("----------------------")
        
        if "<think>" in response.content or "</think>" in response.content:
             print(f"❌ FAILURE: <think> tags detected in {model_name} output.")
        else:
             print(f"✅ SUCCESS: No <think> tags in {model_name} output.")

    except Exception as e:
        print(f"Error testing {model_name}: {e}")