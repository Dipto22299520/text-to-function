"""
Generate training data for BRAC procurement tools classification
Similar to healthcare dataset but for procurement/requisition domain
"""

import json
import random

# Core intents for each BRAC tool (using 'id' as function name)
CORE_INTENTS = {
    "web_search": [
        "search the web for information about",
        "find online resources about",
        "look up information on the internet regarding",
        "search for current facts about",
        "find web results for"
    ],
    
    "rag_ingest_file": [
        "upload a document to the knowledge base",
        "ingest a PDF file into the system",
        "add a new file to the RAG collection",
        "import a document for processing",
        "upload and process this file"
    ],
    
    "rag_query": [
        "search the knowledge base for",
        "query the documents about",
        "find information in uploaded files regarding",
        "search through ingested documents for",
        "retrieve relevant information about"
    ],
    
    "rag_list_files": [
        "show me all files in the collection",
        "list the documents that have been uploaded",
        "what files are in the knowledge base",
        "display all ingested files",
        "show me the uploaded documents"
    ],
    
    "rag_delete_file": [
        "remove a file from the collection",
        "delete an uploaded document",
        "remove this file from the knowledge base",
        "delete a document and all its data",
        "remove this ingested file"
    ],
    
    "rag_get_stats": [
        "show me statistics for the collection",
        "what are the stats of the knowledge base",
        "get collection information and metrics",
        "show me details about the document collection",
        "display statistics for uploaded files"
    ],
    
    "get_requisition_info": [
        "what is the status of requisition",
        "show me information about requisition number",
        "get details of requisition",
        "find the office and fund source for requisition",
        "lookup requisition"
    ],
    
    "get_tender_info": [
        "show me tender information for requisition",
        "get tender details of requisition number",
        "find tender info for this requisition",
        "what is the tender for requisition",
        "lookup tender information"
    ],
    
    "get_self_requisition_info": [
        "show me my recent requisitions",
        "what are my latest requisitions",
        "display my own requisitions",
        "list my recent purchase requests",
        "show my requisition history"
    ],
    
    "get_requisition_info_with_initiator": [
        "who initiated requisition",
        "find the contact person for requisition",
        "get initiator details for requisition number",
        "show me who created requisition",
        "find the initiator contact information"
    ],
    
    "get_purchase_order_info": [
        "what is the status of purchase order",
        "show me details of PO number",
        "get information about purchase order",
        "find supplier and amount for purchase order",
        "lookup purchase order"
    ],
    
    "get_self_purchase_order_info": [
        "show me my recent purchase orders",
        "what are my latest POs",
        "display my own purchase orders",
        "list my recent PO history",
        "show my purchase order records"
    ],
    
    "get_all_framework_agreement_no_by_item": [
        "find framework agreements for this item",
        "what framework agreements exist for item",
        "show me FA numbers for this product",
        "lookup framework agreements by item code",
        "find agreements for this item name"
    ],
    
    "get_total_framework_agreement": [
        "how many active framework agreements are there",
        "what is the total count of FAs",
        "show me the number of active agreements",
        "count all framework agreements",
        "how many framework agreements exist"
    ],
    
    "get_framework_agreement_with_brand_by_item": [
        "find brands available for this item",
        "show me brand specifications for item",
        "what brands are in the framework agreement",
        "get brand details and MOQ for this item",
        "find specifications and brands for item"
    ],
    
    "get_fa_item_count": [
        "how many items are in framework agreement",
        "count items in FA number",
        "show me the item count for this framework agreement",
        "how many products are under this FA",
        "total items in framework agreement"
    ],
    
    "query_procurement_guideline": [
        "what are the procurement guidelines for",
        "search the procurement policy about",
        "find eTender rules regarding",
        "show me procurement procedures for",
        "lookup guidelines about"
    ],
    
    "query_table_of_authority": [
        "who can approve this procurement",
        "what is the approval authority for",
        "find approval limits for",
        "show me who has authority to approve",
        "lookup approval authority limits"
    ],
    
    "get_user_info": [
        "tell me about myself",
        "who am I",
        "show me my profile",
        "display my user information",
        "what is my account information"
    ]
}

# Templates for generating diverse queries
ACTION_TEMPLATES = [
    "I need to {}",
    "Can you {}?",
    "Please {}",
    "Help me {}",
    "I want to {}",
    "Could you {}?",
    "I would like to {}",
    "{}, please",
    "I'm trying to {}",
    "Let me {}",
]

QUESTION_TEMPLATES = [
    "{}?",
    "Can you tell me {}?",
    "Could you show me {}?",
    "I want to know {}",
    "What about {}?",
    "Do you know {}?",
    "Tell me {}",
    "Show me {}",
]

# Procurement-specific variations
PROCUREMENT_VARIATIONS = {
    "requisition": ["requisition", "req", "purchase request", "PR", "requisition number"],
    "purchase order": ["purchase order", "PO", "order", "purchase", "PO number"],
    "framework agreement": ["framework agreement", "FA", "agreement", "contract", "FA number"],
    "item": ["item", "product", "material", "good", "commodity", "item code"],
    "tender": ["tender", "bid", "tender information", "bidding"],
    "status": ["status", "state", "current status", "progress", "condition"],
    "find": ["find", "lookup", "search for", "get", "retrieve", "show"],
    "information": ["information", "details", "data", "info", "specifics"],
}

def substitute_variations(text):
    """Randomly substitute words with their procurement-specific variations"""
    result = text
    for key, variations in PROCUREMENT_VARIATIONS.items():
        if key in result.lower():
            result = result.replace(key, random.choice(variations))
    return result

def is_question_type(core_intent):
    """Determine if the core intent is a question or action"""
    question_words = ["what", "who", "how many", "show me", "display", "list"]
    return any(word in core_intent.lower() for word in question_words)

def generate_queries_for_function(function_name, core_intents, num_queries=50):
    """Generate diverse queries for a single function"""
    queries = []
    
    # Add core intents as-is
    queries.extend(core_intents)
    
    # Casual prefixes and suffixes for extra diversity
    casual_prefixes = ["", "", "", "hey, ", "hi, ", "hello, ", "excuse me, ", "hey there, "]
    casual_suffixes = ["", "", "", " thanks", " please", " thank you", " asap", " quickly", " now", " right now"]
    
    # Generate variations using templates
    attempts = 0
    max_attempts = num_queries * 20  # safety limit to prevent infinite loop
    
    while len(queries) < num_queries and attempts < max_attempts:
        attempts += 1
        core_intent = random.choice(core_intents)
        
        if is_question_type(core_intent):
            template = random.choice(QUESTION_TEMPLATES)
        else:
            template = random.choice(ACTION_TEMPLATES)
        
        # Apply template
        query = template.format(core_intent)
        
        # Apply procurement variations
        query = substitute_variations(query)
        
        # Add casual prefix/suffix for more diversity
        prefix = random.choice(casual_prefixes)
        suffix = random.choice(casual_suffixes)
        query = prefix + query + suffix
        
        # Clean up
        query = query.replace("?.", "?").replace("?,", "?")
        query = query.strip()
        
        if query not in queries:
            queries.append(query)
    
    if len(queries) < num_queries:
        print(f"    ⚠️ Only generated {len(queries)}/{num_queries} unique queries for {function_name}")
    
    return queries[:num_queries]

def generate_brac_training_data():
    """Generate complete training dataset for BRAC tools"""
    training_data = {}
    
    print("Generating BRAC procurement training dataset...")
    print(f"Total tools: {len(CORE_INTENTS)}")
    
    for function_name, core_intents in CORE_INTENTS.items():
        print(f"  Generating queries for: {function_name}")
        queries = generate_queries_for_function(function_name, core_intents)
        training_data[function_name] = queries
    
    total_queries = sum(len(queries) for queries in training_data.values())
    print(f"\nGenerated {total_queries} total queries for {len(training_data)} tools")
    
    return training_data

if __name__ == "__main__":
    # Generate the dataset
    training_data = generate_brac_training_data()
    
    # Save to file
    output_file = "brac data/brac_tools_train.json"
    with open(output_file, "w") as f:
        json.dump(training_data, f, indent=2)
    
    print(f"\n✅ Dataset saved to {output_file}")
    
    # Show sample
    print("\n📊 Sample queries:")
    for func_name in list(training_data.keys())[:3]:
        print(f"\n{func_name}:")
        for query in training_data[func_name][:5]:
            print(f"  - {query}")
