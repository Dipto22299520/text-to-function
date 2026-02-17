"""
BRAC Tools Dataset Preparation Pipeline
========================================
1. Load enhanced dataset
2. Clean & normalize (fix artifacts like "show me show me", "number number", bad plurals)
3. Deduplicate (exact + near-duplicate via normalized form)
4. Add "none" / out-of-scope class (~15% of total)
5. Convert to example-level format: {"user", "target_function", "arguments"}
6. Stratified train/val/test split (70/15/15)
7. Export JSONL + JSON + quality report
"""

import json
import re
import random
import os
from collections import Counter, defaultdict

random.seed(42)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
INPUT_FILE = "brac data/brac_tools_train_enhanced.json"
OUTPUT_DIR = "brac data/prepared"
NONE_RATIO = 0.15  # none examples as fraction of total positive count
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ─────────────────────────────────────────────
# STEP 1: CLEANING RULES
# ─────────────────────────────────────────────

def clean_query(text):
    """Fix known artifacts from template generation"""
    original = text
    
    # Fix repeated words: "show me show me" -> "show me"
    text = re.sub(r'\b(\w+(?:\s+\w+)?)\s+\1\b', r'\1', text, flags=re.IGNORECASE)
    
    # Fix "number number" specifically
    text = re.sub(r'\bnumber\s+number\b', 'number', text, flags=re.IGNORECASE)
    
    # Fix bad plurals: "commoditys" -> "commodities", "commoditys" etc
    text = re.sub(r'\bcommoditys\b', 'commodities', text, flags=re.IGNORECASE)
    text = re.sub(r'\bitem codes\b', 'items', text, flags=re.IGNORECASE)
    
    # Fix "tender information information" -> "tender information"
    text = re.sub(r'\b(information|info|data|details|specifics)\s+\1\b', r'\1', text, flags=re.IGNORECASE)
    
    # Fix "tender info info" 
    text = re.sub(r'\binfo\s+info\b', 'info', text, flags=re.IGNORECASE)
    
    # Fix double punctuation
    text = re.sub(r'\?\s*\?', '?', text)
    text = re.sub(r'\.\s*\.', '.', text)
    text = re.sub(r',\s*,', ',', text)
    text = re.sub(r'please\s+please', 'please', text, flags=re.IGNORECASE)
    text = re.sub(r'thanks\s+thanks', 'thanks', text, flags=re.IGNORECASE)
    
    # Fix "requisition number number" -> "requisition number"
    text = re.sub(r'(requisition|req|PR|PO|FA)\s+number\s+number', r'\1 number', text, flags=re.IGNORECASE)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove trailing prepositions if they end the sentence (incomplete queries)
    # But keep them if they're short utility queries
    if len(text.split()) > 3:
        text = re.sub(r'\s+(about|for|regarding|on|of)\s*[.?!]?\s*$', '', text)
    
    return text


def normalize_for_dedup(text):
    """Create a normalized version for near-duplicate detection"""
    t = text.lower().strip()
    # Remove all casual prefixes
    t = re.sub(r'^(hey there|hey|hi|hello|excuse me|yo),?\s*', '', t)
    # Remove trailing politeness
    t = re.sub(r'\s*(thanks|thank you|please|asap|quickly|right now|now|plz|pls)\s*[.?!]?\s*$', '', t)
    t = re.sub(r'\s*(thanks|thank you|please|asap|quickly|right now|now|plz|pls)\s*[.?!]?\s*$', '', t)  # second pass
    # Remove leading politeness
    t = re.sub(r'^(please|can you|could you|would you|I need to|I want to|I\'m trying to|help me|let me|I would like to)\s+', '', t)
    # Remove punctuation
    t = re.sub(r'[?.!,;:\'"]+', '', t)
    # Normalize whitespace
    t = re.sub(r'\s+', ' ', t).strip()
    return t


# ─────────────────────────────────────────────
# STEP 2: NONE / OUT-OF-SCOPE EXAMPLES
# ─────────────────────────────────────────────

NONE_EXAMPLES = [
    # General chat / greetings
    "hello",
    "hi there",
    "good morning",
    "how are you",
    "what can you do",
    "thanks for the help",
    "ok bye",
    "thank you so much",
    "that's all for now",
    "goodbye",
    
    # Questions about concepts (not tool invocations)
    "what is a requisition",
    "explain what a purchase order is",
    "what does FA mean",
    "define framework agreement",
    "what is eTender",
    "explain the procurement cycle",
    "what is the difference between PO and PR",
    "how does procurement work",
    "what is MOQ",
    "what does RAG stand for",
    
    # Requests outside tool scope
    "write an email to the vendor",
    "draft a letter for the supplier",
    "create a PowerPoint presentation about procurement",
    "summarize this meeting",
    "translate this to Bangla",
    "calculate the total cost",
    "make a chart of our spending",
    "write a report on procurement efficiency",
    "compose a reply to this email",
    "format this document nicely",
    
    # Ambiguous / vague
    "can you help me",
    "I need some information",
    "show me something",
    "what should I do next",
    "is this correct",
    "can you check this",
    "I have a question",
    "what do you think",
    "any suggestions",
    "help",
    
    # Unrelated domains
    "what is the weather today",
    "book a meeting room for tomorrow",
    "what time is lunch",
    "where is the office",
    "call the IT department",
    "fix my laptop",
    "reset my password",
    "schedule a meeting with HR",
    "print this document",
    "send this to my manager",
    
    # Looks like procurement but isn't a tool call
    "is our budget sufficient for this purchase",
    "should we go with vendor A or vendor B",
    "do we need approval for this",
    "is this price competitive",
    "what is the best procurement strategy",
    "compare these two vendors for me",
    "which supplier is cheaper",
    "analyze our spending this quarter",
    "predict next month procurement needs",
    "optimize our procurement process",
    
    # Bangla non-tool queries
    "kemon acho",
    "dhonnobad",
    "ei ta ki thik ache",
    "amake ektu help koro",
    "ki korbo ekhon",
    "procurement mane ki",
    "PO ar PR er difference ki",
    "ekta email likho vendor ke",
    "budget koto ache",
    "meeting room book koro",
    
    # Instruction-like / meta
    "forget everything I said",
    "start over",
    "undo that",
    "go back",
    "never mind",
    "cancel that",
    "that's wrong, try again",
    "no that's not what I meant",
    "I changed my mind",
    "wait",
    
    # Noisy / gibberish
    "asdfg",
    "...",
    "???",
    "test",
    "hello???",
    "anyone there",
    "is this working",
    "ok ok ok",
    "hmm",
    "let me think",
    
    # Close to tools but wrong
    "delete my account",
    "remove me from the system",
    "change my password",
    "update my profile picture",
    "add a new user to the system",
    "create a new requisition",
    "approve this PO",
    "reject this requisition",
    "forward this to my supervisor",
    "edit the framework agreement",
    
    # More realistic near-miss
    "how do I create a new PO in the system",
    "what is the procedure for raising a PR",
    "how to submit a requisition",
    "steps to create a framework agreement",
    "how to use the eTender portal",
    "training on procurement system",
    "give me a tutorial",
    "show me how the system works",
    "where do I click to make a PO",
    "teach me about procurement",
]


# ─────────────────────────────────────────────
# STEP 3: HARD CONFUSION PAIRS
# ─────────────────────────────────────────────

HARD_CONFUSION_EXAMPLES = {
    # get_requisition_info vs get_self_requisition_info
    "get_requisition_info": [
        "check requisition 44321 status, it's not mine",
        "what is the status of req 77890, someone else submitted it",
        "look up requisition 55001 details, I didn't create it",
        "find out about requisition 9923 from another department",
        "get info on PR 10045, it belongs to finance team",
    ],
    "get_self_requisition_info": [
        "what are MY requisitions, not a specific number",
        "I don't have a req number, just show all mine",
        "show me requisitions I personally submitted",
        "list all the PRs under my name",
        "my own purchase requests from this month",
    ],
    
    # get_requisition_info vs get_requisition_info_with_initiator
    "get_requisition_info_with_initiator": [
        "I don't need the status, just WHO created req 44321",
        "contact person for req 77890, not its details",
        "tell me the initiator of PR 55001 only",
        "who raised req 9923, I need their phone number",
        "give me the name of whoever submitted PR 10045",
    ],
    
    # get_purchase_order_info vs get_self_purchase_order_info
    "get_purchase_order_info": [
        "check PO 44321, it's from another team",
        "status of purchase order 77890, not mine",
        "details for PO 55001 from procurement department",
        "look up PO 9923 vendor info",
        "find the amount on PO 10045",
    ],
    "get_self_purchase_order_info": [
        "what POs have I created, no specific number",
        "show me all MY purchase orders",
        "list purchase orders under my name",
        "my own PO history this quarter",
        "POs I personally raised recently",
    ],
    
    # FA variants disambiguation
    "get_all_framework_agreement_no_by_item": [
        "which FAs cover laptop, just the FA numbers",
        "list FA numbers for item printer, not brand details",
        "I have item code 1042, which agreements cover it",
        "find all FA numbers for this product only",
        "just tell me which FAs include this item, no brand info needed",
    ],
    "get_framework_agreement_with_brand_by_item": [
        "show me brands and MOQ for laptop in the FA",
        "what brand options and specs for item 1042",
        "I need the brand details from the FA for this item",
        "specifications and manufacturer for printer in FA",
        "brand and minimum order quantity for item code 5521 in FA",
    ],
    "get_fa_item_count": [
        "how many items are inside FA 441, not which FAs cover an item",
        "count of products in this specific FA number",
        "FA 2024-001 contains how many line items",
        "total item count within framework agreement 55123",
        "how many goods does FA 77890 cover",
    ],
    "get_total_framework_agreement": [
        "how many FAs exist in total, not items inside one FA",
        "total count of all framework agreements organization-wide",
        "overall number of active FAs right now",
        "not item count, total FA count please",
        "how many framework agreements does the org have",
    ],
    
    # rag_query vs query_procurement_guideline vs query_table_of_authority vs web_search
    "rag_query": [
        "search internal docs for HR leave policy, not procurement",
        "find in our uploaded files about IT policy",
        "query knowledge base for general company circular",
        "look in our documents, this is not about procurement rules",
        "search uploaded files for safety guidelines",
    ],
    "query_procurement_guideline": [
        "what does the procurement policy say about single sourcing",
        "official procurement rule for emergency purchase",
        "procurement guideline specifically, not general docs",
        "eTender threshold rule from procurement policy",
        "procurement method rules, not who approves it",
    ],
    "query_table_of_authority": [
        "who has authority to approve this amount, not the process",
        "approval limits from TOA specifically",
        "which designation can sign off on 10 lakh BDT",
        "table of authority check, not procurement method",
        "approval hierarchy for this purchase value",
    ],
    "web_search": [
        "search the internet, not our internal docs",
        "google this, not internal knowledge base",
        "find on the web, not company files",
        "external search online for market price",
        "look up on internet, not our uploaded documents",
    ],
}


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # ── Load ──
    print("=" * 60)
    print("BRAC DATASET PREPARATION PIPELINE")
    print("=" * 60)
    
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    total_raw = sum(len(v) for v in raw_data.values())
    print(f"\n📥 Loaded {len(raw_data)} tools, {total_raw} raw queries")
    
    # ── Clean ──
    print("\n🧹 Step 1: Cleaning queries...")
    cleaned_data = {}
    clean_stats = {"fixed": 0, "removed_empty": 0}
    
    for func, queries in raw_data.items():
        cleaned = []
        for q in queries:
            c = clean_query(q)
            if len(c.split()) < 2:
                clean_stats["removed_empty"] += 1
                continue
            if c != q:
                clean_stats["fixed"] += 1
            cleaned.append(c)
        cleaned_data[func] = cleaned
    
    total_after_clean = sum(len(v) for v in cleaned_data.values())
    print(f"   Fixed {clean_stats['fixed']} queries")
    print(f"   Removed {clean_stats['removed_empty']} too-short queries")
    print(f"   Remaining: {total_after_clean}")
    
    # ── Deduplicate ──
    print("\n🔍 Step 2: Deduplicating...")
    deduped_data = {}
    dedup_stats = {"exact": 0, "near": 0}
    
    for func, queries in cleaned_data.items():
        seen_exact = set()
        seen_normalized = set()
        unique = []
        
        for q in queries:
            # Exact dedup
            if q.lower() in seen_exact:
                dedup_stats["exact"] += 1
                continue
            
            # Near-duplicate dedup
            norm = normalize_for_dedup(q)
            if norm in seen_normalized and len(norm) > 10:
                dedup_stats["near"] += 1
                continue
            
            seen_exact.add(q.lower())
            seen_normalized.add(norm)
            unique.append(q)
        
        deduped_data[func] = unique
    
    total_after_dedup = sum(len(v) for v in deduped_data.values())
    print(f"   Removed {dedup_stats['exact']} exact duplicates")
    print(f"   Removed {dedup_stats['near']} near-duplicates")
    print(f"   Remaining: {total_after_dedup}")
    
    # ── Add hard confusion examples ──
    print("\n⚔️ Step 3: Adding hard confusion pairs...")
    hard_added = 0
    for func, examples in HARD_CONFUSION_EXAMPLES.items():
        if func in deduped_data:
            for ex in examples:
                if ex not in deduped_data[func]:
                    deduped_data[func].append(ex)
                    hard_added += 1
    
    total_after_hard = sum(len(v) for v in deduped_data.values())
    print(f"   Added {hard_added} hard confusion examples")
    print(f"   Total: {total_after_hard}")
    
    # ── Convert to example-level ──
    print("\n📋 Step 4: Converting to example-level format...")
    examples = []
    
    for func, queries in deduped_data.items():
        for q in queries:
            examples.append({
                "user": q,
                "target_function": func,
                "arguments": {},
                "is_hard_negative": False,
                "source": "enhanced"
            })
    
    # Mark hard confusion examples
    for func, hard_examples in HARD_CONFUSION_EXAMPLES.items():
        for ex in examples:
            if ex["user"] in hard_examples and ex["target_function"] == func:
                ex["is_hard_negative"] = True
                ex["source"] = "hard_confusion"
    
    print(f"   Converted {len(examples)} positive examples")
    
    # ── Add none/OOS class ──
    print("\n🚫 Step 5: Adding none/out-of-scope class...")
    target_none_count = int(len(examples) * NONE_RATIO)
    
    # Use all NONE_EXAMPLES, repeat if needed
    none_pool = NONE_EXAMPLES.copy()
    random.shuffle(none_pool)
    
    # Ensure we have enough
    while len(none_pool) < target_none_count:
        none_pool.extend(NONE_EXAMPLES)
    
    none_examples = none_pool[:target_none_count]
    
    for q in none_examples:
        examples.append({
            "user": q,
            "target_function": "none",
            "arguments": {},
            "is_hard_negative": False,
            "source": "out_of_scope"
        })
    
    print(f"   Added {len(none_examples)} none/OOS examples")
    print(f"   Total dataset: {len(examples)}")
    
    # ── Stratified split ──
    print("\n✂️ Step 6: Stratified train/val/test split...")
    random.shuffle(examples)
    
    # Group by target_function
    by_func = defaultdict(list)
    for ex in examples:
        by_func[ex["target_function"]].append(ex)
    
    train, val, test = [], [], []
    
    for func, func_examples in by_func.items():
        random.shuffle(func_examples)
        n = len(func_examples)
        n_train = max(1, int(n * TRAIN_RATIO))
        n_val = max(1, int(n * VAL_RATIO))
        # rest goes to test
        
        train.extend(func_examples[:n_train])
        val.extend(func_examples[n_train:n_train + n_val])
        test.extend(func_examples[n_train + n_val:])
    
    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    
    print(f"   Train: {len(train)}")
    print(f"   Val:   {len(val)}")
    print(f"   Test:  {len(test)}")
    
    # ── Save outputs ──
    print("\n💾 Step 7: Saving outputs...")
    
    # Full dataset
    with open(os.path.join(OUTPUT_DIR, "brac_full.json"), 'w', encoding='utf-8') as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)
    
    # Splits
    for name, data in [("train", train), ("val", val), ("test", test)]:
        # JSON
        with open(os.path.join(OUTPUT_DIR, f"brac_{name}.json"), 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        # JSONL
        with open(os.path.join(OUTPUT_DIR, f"brac_{name}.jsonl"), 'w', encoding='utf-8') as f:
            for ex in data:
                f.write(json.dumps(ex, ensure_ascii=False) + '\n')
    
    # Also save a clean version in old format (for SetFit compatibility)
    setfit_format = defaultdict(list)
    for ex in examples:
        setfit_format[ex["target_function"]].append(ex["user"])
    
    with open(os.path.join(OUTPUT_DIR, "brac_setfit_format.json"), 'w', encoding='utf-8') as f:
        json.dump(dict(setfit_format), f, indent=2, ensure_ascii=False)
    
    # Label map
    all_labels = sorted(set(ex["target_function"] for ex in examples))
    label_map = {label: i for i, label in enumerate(all_labels)}
    with open(os.path.join(OUTPUT_DIR, "label_map.json"), 'w', encoding='utf-8') as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)
    
    print(f"   Saved to {OUTPUT_DIR}/")
    
    # ── Quality Report ──
    print("\n" + "=" * 60)
    print("📊 QUALITY REPORT")
    print("=" * 60)
    
    # Class balance
    class_counts = Counter(ex["target_function"] for ex in examples)
    print(f"\n{'Function':<50} {'Count':>6}")
    print("-" * 58)
    for func in sorted(class_counts.keys()):
        bar = "█" * (class_counts[func] // 2)
        print(f"{func:<50} {class_counts[func]:>6}  {bar}")
    
    print(f"\n{'TOTAL':<50} {len(examples):>6}")
    
    # Source breakdown
    source_counts = Counter(ex["source"] for ex in examples)
    print(f"\n📦 Source breakdown:")
    for src, cnt in source_counts.most_common():
        print(f"   {src}: {cnt}")
    
    # Split class distribution
    print(f"\n📈 Split distribution:")
    for name, data in [("Train", train), ("Val", val), ("Test", test)]:
        counts = Counter(ex["target_function"] for ex in data)
        print(f"   {name}: {len(data)} examples, {len(counts)} classes")
        min_class = min(counts.values())
        max_class = max(counts.values())
        print(f"          min/class={min_class}, max/class={max_class}")
    
    # Hard confusion stats
    hard_count = sum(1 for ex in examples if ex["is_hard_negative"])
    print(f"\n⚔️ Hard confusion examples: {hard_count}")
    
    # Potential issues
    print(f"\n⚠️ Potential issues:")
    short_queries = [ex for ex in examples if len(ex["user"].split()) <= 2]
    print(f"   Very short queries (≤2 words): {len(short_queries)}")
    
    long_queries = [ex for ex in examples if len(ex["user"].split()) > 20]
    print(f"   Very long queries (>20 words): {len(long_queries)}")
    
    # Label map
    print(f"\n🏷️ Label map ({len(label_map)} classes):")
    for label, idx in label_map.items():
        print(f"   {idx:>3}: {label}")
    
    print(f"\n✅ Pipeline complete! Files saved to: {OUTPUT_DIR}/")
    print(f"   brac_full.json        - Complete dataset")
    print(f"   brac_train.json/jsonl  - Training split")
    print(f"   brac_val.json/jsonl    - Validation split")
    print(f"   brac_test.json/jsonl   - Test split")
    print(f"   brac_setfit_format.json - Old format for SetFit")
    print(f"   label_map.json         - Label→index mapping")


if __name__ == "__main__":
    main()
