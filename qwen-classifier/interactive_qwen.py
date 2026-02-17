"""
Interactive testing interface for the Qwen2.5-1.5B CLASSIFIER (V2)
Test semantic understanding with diverse paraphrases and challenging queries
"""

import json
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel
import time
from colorama import init, Fore, Style
import sys

# Initialize colorama for colored output
init()

# Paths
MODEL_PATH = "models/qwen_classifier_v2"
BASE_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

class QwenFunctionClassifier:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.function_list = None
        self.label2id = None
        self.id2label = None
        self.load_model()
        self.load_function_list()
    
    def load_model(self):
        """Load the classification model with LoRA adapters"""
        print(f"{Fore.CYAN}Loading Qwen classifier (v2)...{Style.RESET_ALL}")
        
        # Load label mapping
        with open(f"{MODEL_PATH}/label_mapping.json", 'r') as f:
            label_mapping = json.load(f)
        self.label2id = {k: int(v) for k, v in label_mapping["label2id"].items()}
        self.id2label = {int(k): v for k, v in label_mapping["id2label"].items()}
        num_labels = len(self.id2label)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        
        # Load base model with classification head
        base_model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL_NAME,
            num_labels=num_labels,
            label2id=self.label2id,
            id2label=self.id2label,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # Load LoRA adapters
        self.model = PeftModel.from_pretrained(base_model, MODEL_PATH)
        self.model.eval()
        
        print(f"{Fore.GREEN}✓ Classifier loaded ({num_labels} classes)!{Style.RESET_ALL}\n")
    
    def load_function_list(self):
        """Load the list of all available functions"""
        try:
            with open("data/setfit_training_data_v2.json", 'r') as f:
                data = json.load(f)
                self.function_list = sorted(list(data.keys()))
            print(f"{Fore.GREEN}✓ Loaded {len(self.function_list)} functions{Style.RESET_ALL}\n")
        except Exception as e:
            print(f"{Fore.YELLOW}⚠ Could not load function list: {e}{Style.RESET_ALL}\n")
            self.function_list = []
    
    def predict(self, query, show_alternatives=False):
        """Predict the function for a given query using CLASSIFICATION"""
        # Tokenize
        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            truncation=True,
            max_length=128
        ).to(self.model.device)
        
        start_time = time.time()
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            
            if show_alternatives:
                # Get top 5 predictions with confidence scores
                probs = torch.softmax(logits, dim=-1)[0]
                top5_probs, top5_indices = torch.topk(probs, k=min(5, len(probs)))
                
                predictions = []
                for prob, idx in zip(top5_probs, top5_indices):
                    predictions.append({
                        "function": self.id2label[idx.item()],
                        "confidence": prob.item()
                    })
                
                end_time = time.time()
                return predictions, (end_time - start_time) * 1000
            else:
                # Single best prediction
                predicted_label = torch.argmax(logits, dim=-1).item()
                predicted_function = self.id2label[predicted_label]
                
                # Also get confidence
                probs = torch.softmax(logits, dim=-1)[0]
                confidence = probs[predicted_label].item()
                
                end_time = time.time()
                return {
                    "function": predicted_function,
                    "confidence": confidence
                }, (end_time - start_time) * 1000
    
    def show_similar_functions(self, prediction):
        """Show functions with similar names"""
        if not self.function_list or not prediction:
            return
        
        similar = []
        pred_lower = prediction.lower()
        
        for func in self.function_list:
            if pred_lower in func.lower() or func.lower() in pred_lower:
                similar.append(func)
        
        if similar and len(similar) > 1:  # Only show if there are alternatives
            print(f"\n{Fore.CYAN}📋 Similar function names:{Style.RESET_ALL}")
            for func in similar[:5]:
                if func == prediction:
                    print(f"   {Fore.GREEN}✓ {func}{Style.RESET_ALL}")
                else:
                    print(f"   • {func}")

def print_header():
    """Print the application header"""
    print("\n" + "="*80)
    print(f"{Fore.CYAN}{'QWEN CLASSIFIER V2 - INTERACTIVE TESTER':^80}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'(Semantic Understanding & Classification)':^80}{Style.RESET_ALL}")
    print("="*80)
    print(f"\n{Fore.YELLOW}Test with diverse paraphrases - same meaning, different words!{Style.RESET_ALL}\n")

def print_help():
    """Print help information"""
    print(f"\n{Fore.CYAN}Commands:{Style.RESET_ALL}")
    print("  • Type any query to classify")
    print("  • 'alt' or 'alternatives' - Show top 5 predictions with confidence scores")
    print("  • 'compare' - Compare different phrasings of the same intent")
    print("  • 'list' - Show all available functions")
    print("  • 'examples' - Show example test queries")
    print("  • 'help' - Show this help")
    print("  • 'quit' or 'exit' - Exit the program")
    print()

def show_example_queries():
    """Show example challenging queries"""
    examples = {
        "Same intent, different phrasings:": [
            "How much will this surgery cost me?",
            "What's the price of this operation?",
            "What would it take to pay for this procedure?",
            "Give me the estimated cost of this treatment",
        ],
        "Paraphrases for booking:": [
            "Book me a doctor appointment",
            "Schedule a visit with a physician",
            "I need to reserve a time slot",
            "Set up a medical consultation",
        ],
        "Asking about medication:": [
            "Tell me about this medicine",
            "What does this drug do?",
            "Give me info on this prescription",
            "Explain this medication to me",
        ],
        "Finding providers:": [
            "Find me a cardiologist nearby",
            "Locate a heart doctor in my area",
            "Search for cardiovascular specialists",
            "Where can I find a heart specialist?",
        ],
        "Checking symptoms:": [
            "I'm not feeling well, what's wrong?",
            "Help me figure out my symptoms",
            "What could these signs mean?",
            "Diagnose what I'm experiencing",
        ]
    }
    
    print(f"\n{Fore.CYAN}Example Test Queries:{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}(Test if model understands MEANING, not just keywords){Style.RESET_ALL}\n")
    
    for category, queries in examples.items():
        print(f"{Fore.GREEN}{category}{Style.RESET_ALL}")
        for query in queries:
            print(f"  • {query}")
        print()

def compare_phrasings(classifier):
    """Compare different phrasings of the same intent"""
    print(f"\n{Fore.CYAN}PARAPHRASE COMPARISON MODE{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}Enter multiple phrasings (one per line, empty line to finish):{Style.RESET_ALL}\n")
    
    queries = []
    while True:
        query = input(f"{Fore.YELLOW}Phrasing {len(queries)+1} > {Style.RESET_ALL}").strip()
        if not query:
            break
        queries.append(query)
    
    if not queries:
        print(f"{Fore.RED}No queries entered{Style.RESET_ALL}\n")
        return
    
    print(f"\n{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}ANALYZING {len(queries)} PHRASINGS{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}\n")
    
    results = []
    for i, query in enumerate(queries, 1):
        result, inference_time = classifier.predict(query)
        results.append({
            "query": query,
            "function": result["function"],
            "confidence": result["confidence"],
            "time_ms": inference_time
        })
        
        confidence_color = Fore.GREEN if result["confidence"] > 0.9 else (Fore.YELLOW if result["confidence"] > 0.7 else Fore.RED)
        
        print(f"{Fore.WHITE}[{i}]{Style.RESET_ALL} {query}")
        print(f"    → {Fore.CYAN}{result['function']}{Style.RESET_ALL}")
        print(f"    → Confidence: {confidence_color}{result['confidence']*100:.1f}%{Style.RESET_ALL}")
        print(f"    → Time: {inference_time:.1f}ms\n")
    
    # Check consistency
    functions = [r["function"] for r in results]
    unique_functions = set(functions)
    
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
    if len(unique_functions) == 1:
        print(f"{Fore.GREEN}✓ CONSISTENT! All phrasings mapped to: {functions[0]}{Style.RESET_ALL}")
        avg_confidence = sum(r["confidence"] for r in results) / len(results)
        print(f"{Fore.GREEN}✓ Average confidence: {avg_confidence*100:.1f}%{Style.RESET_ALL}")
    else:
        print(f"{Fore.RED}✗ INCONSISTENT! Got {len(unique_functions)} different functions:{Style.RESET_ALL}")
        for func in unique_functions:
            count = functions.count(func)
            print(f"  • {func}: {count}/{len(queries)} times")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}\n")

def main():
    print_header()
    
    # Load model
    classifier = QwenFunctionClassifier()
    
    print_help()
    
    print(f"{Fore.GREEN}Ready! Test semantic understanding with diverse phrasings:{Style.RESET_ALL}\n")
    
    while True:
        try:
            # Get user input
            user_input = input(f"{Fore.YELLOW}Query > {Style.RESET_ALL}").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            command = user_input.lower()
            
            if command in ['quit', 'exit', 'q']:
                print(f"\n{Fore.CYAN}Goodbye! 👋{Style.RESET_ALL}\n")
                break
            
            elif command == 'help':
                print_help()
                continue
            
            elif command == 'list':
                if classifier.function_list:
                    print(f"\n{Fore.CYAN}Available Functions ({len(classifier.function_list)}):{Style.RESET_ALL}")
                    for i, func in enumerate(classifier.function_list, 1):
                        print(f"  {i:3}. {func}")
                    print()
                else:
                    print(f"{Fore.RED}Function list not available{Style.RESET_ALL}\n")
                continue
            
            elif command == 'examples':
                show_example_queries()
                continue
            
            elif command == 'compare':
                compare_phrasings(classifier)
                continue
            
            elif command in ['alt', 'alternatives']:
                print(f"{Fore.YELLOW}Enter query to get top 5 predictions:{Style.RESET_ALL}")
                query = input(f"{Fore.YELLOW}Query > {Style.RESET_ALL}").strip()
                
                if query:
                    print(f"\n{Fore.CYAN}Analyzing: {Fore.WHITE}\"{query}\"{Style.RESET_ALL}")
                    predictions, inference_time = classifier.predict(query, show_alternatives=True)
                    
                    print(f"\n{Fore.GREEN}Top 5 Predictions:{Style.RESET_ALL}")
                    for i, pred in enumerate(predictions, 1):
                        confidence_color = Fore.GREEN if pred["confidence"] > 0.5 else (Fore.YELLOW if pred["confidence"] > 0.2 else Fore.RED)
                        print(f"  {i}. {pred['function']} - {confidence_color}{pred['confidence']*100:.1f}%{Style.RESET_ALL}")
                    
                    print(f"\n{Fore.CYAN}⏱  Inference time: {inference_time:.2f}ms{Style.RESET_ALL}\n")
                continue
            
            # Regular prediction
            print(f"\n{Fore.CYAN}Analyzing: {Fore.WHITE}\"{user_input}\"{Style.RESET_ALL}")
            
            result, inference_time = classifier.predict(user_input)
            
            confidence_color = Fore.GREEN if result["confidence"] > 0.9 else (Fore.YELLOW if result["confidence"] > 0.7 else Fore.RED)
            
            print(f"\n{Fore.GREEN}✓ Predicted Function: {Fore.WHITE}{result['function']}{Style.RESET_ALL}")
            print(f"{Fore.CYAN}📊 Confidence: {confidence_color}{result['confidence']*100:.1f}%{Style.RESET_ALL}")
            print(f"{Fore.CYAN}⏱  Inference time: {inference_time:.2f}ms{Style.RESET_ALL}")
            
            # Show similar functions
            classifier.show_similar_functions(result["function"])
            
            print()
            
        except KeyboardInterrupt:
            print(f"\n\n{Fore.CYAN}Interrupted. Type 'quit' to exit.{Style.RESET_ALL}\n")
        except Exception as e:
            print(f"\n{Fore.RED}Error: {e}{Style.RESET_ALL}\n")

if __name__ == "__main__":
    main()
