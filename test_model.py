import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the trained model
model_path = model_path = ""  # Change this to your model's actual path
model = AutoModelForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def generate_response(prompt, max_length=50):
    """Generate text response from the model given an input prompt."""
    model.eval()  # Set model to evaluation mode
    
    # Tokenize and move input to the correct device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    # Generate output
    with torch.no_grad():
        output_ids = model.generate(input_ids, max_length=max_length, do_sample=True, top_p=0.9, temperature=0.7)
    
    # Decode and return the output
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# Test the model
while True:
    user_input = input("Enter a prompt (or 'exit' to quit): ")
    if user_input.lower() == "exit":
        break
    response = generate_response(user_input)
    print("\nAI Response:", response)
