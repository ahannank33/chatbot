#!/usr/bin/env python3


#######################################################
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

#  Initialise AIML agent
import aiml
import wikipedia
import csv
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem import WordNetLemmatizer
from nltk.sem.logic import Expression
from nltk.inference import ResolutionProver
import time
import random

# Ensure necessary NLTK datasets are available quietly
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    tokens = nltk.word_tokenize(text.lower())
    return " ".join([lemmatizer.lemmatize(token) for token in tokens])

def smash_game():
    print("Get ready to return the opponent's jump smash!")
    print("Wait for it... Press ENTER as soon as you see 'SMASH!'")
    
    # Wait for a random time between 2 and 5 seconds
    time.sleep(random.uniform(2, 5)) 
    
    print("\n🏸 SMASH! 🏸")
    start_time = time.time()
    
    input() # Waits for the user to press Enter
    
    end_time = time.time()
    reaction_time = end_time - start_time
    
    if reaction_time < 0.3:
        print(f"Incredible! You returned it in {reaction_time:.3f} seconds. What a rally!")
    elif reaction_time < 0.6:
        print(f"Good retrieve! You returned it in {reaction_time:.3f} seconds.")
    else:
        print(f"{reaction_time:.3f} seconds... Too slow! The shuttle hit the floor. Point to the opponent.")

# Create a Kernel object. 
kern = aiml.Kernel()
kern.setTextEncoding(None)
kern.bootstrap(learnFiles="mybot-basic.xml")

# Load FOL Knowledge Base for logical inference
read_expr = Expression.fromstring
kb = []
try:
    with open('badminton_kb.txt', mode='r', encoding='utf-8') as kb_file:
        for line in kb_file:
            line = line.strip()
            if line and not line.startswith('#'):
                kb.append(read_expr(line))
    
    # Check for initial contradictions in the KB
    if kb and ResolutionProver().prove(read_expr('Zzz(dummy)'), kb, verbose=False):
        print("Warning: Initial Knowledge Base contains a contradiction!")
except Exception as e:
    print(f"Warning: Could not fully load badminton_kb.txt: {e}")

# Load Pretrained CNN Model
cnn_model = None
custom_classes = ['badminton_court', 'badminton_player', 'badminton_shoes', 'racket', 'shuttlecock']
try:
    from tensorflow.keras.models import load_model
    import numpy as np
    from PIL import Image
    import tkinter as tk
    from tkinter import filedialog
    
    if os.path.exists('custom_model.h5'):
        cnn_model = load_model('custom_model.h5', compile=False)
        print("Custom 5-Class Badminton CNN Loaded (custom_model.h5).")
except Exception as e:
    print(f"Warning: Could not load machine learning dependencies or model: {e}")

# Load Q/A pairs from CSV for similarity search
csv_questions = []
csv_answers = []
try:
    with open('badminton_qa.csv', mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader) # skip header
        for row in reader:
            if len(row) >= 2:
                csv_questions.append(row[0])
                csv_answers.append(row[1])
except Exception as e:
    print(f"Warning: Could not load badminton_qa.csv: {e}")

# Preprocess CSV questions once
processed_csv_questions = [preprocess_text(q) for q in csv_questions]

# Welcome user
print(r"""
        ▒   ▒▒   ▒                           
        ▒   ▒▒   ▒                           
         ▒  ▒▒  ▒                            
██╗  ██╗ ▒▒ ▒▒ ▒▒ ███╗   ██╗███████╗████████╗
╚██╗██╔╝  ▒ ▒▒ ▒  ████╗  ██║██╔════╝╚══██╔══╝
 ╚███╔╝           ██╔██╗ ██║█████╗     ██║   
 ██╔██╗    ▒  ▒   ██║╚██╗██║██╔══╝     ██║   
██╔╝ ██╗   ▒  ▒   ██║ ╚████║███████╗   ██║   
╚═╝  ╚═╝    ▒▒    ╚═╝  ╚═══╝╚══════╝   ╚═╝   
""")
print("Welcome to this chat bot. Please feel free to ask questions from me!")

def clean_logic_str(text):
    import re
    cleaned = re.sub(r'^(a|an|the)\s+', '', text.strip(' ?.!'), flags=re.IGNORECASE)
    return cleaned.replace(' ', '_')

# Main loop
while True:
    #get user input
    try:
        userInput = input("> ")
    except (KeyboardInterrupt, EOFError):
        print("Bye!")
        break
    #pre-process user input and determine response agent (if needed)
    responseAgent = 'aiml'
    #activate selected response agent
    if responseAgent == 'aiml':
        answer = kern.respond(userInput)
        # Parse AIML string literals back into actual terminal newlines
        answer = answer.replace('\\n', '\n')
    #post-process the answer for commands
    if answer and answer[0] == '#':
        params = answer[1:].split('$')
        cmd = int(params[0])
        if cmd == 0:
            print(params[1])
            break
        elif cmd == 1:
            try:
                wSummary = wikipedia.summary(params[1], sentences=3,auto_suggest=True)
                print(wSummary)
            except:
                print("Sorry, I do not know that. Be more specific!")
        elif cmd == 2:
            smash_game()
        elif cmd == 3:
            # I know that X is Y
            x = clean_logic_str(params[1]).lower()
            y = clean_logic_str(params[2]).capitalize()
            new_fact_str = f"{y}({x})"
            try:
                new_expr = read_expr(new_fact_str)
                # Check contradiction: prove False from kb + new_expr
                if ResolutionProver().prove(read_expr('Zzz(dummy)'), kb + [new_expr], verbose=False):
                    print(f"Contradiction found! I cannot add '{new_fact_str}' to my knowledge base.")
                else:
                    kb.append(new_expr)
                    with open('badminton_kb.txt', 'a', encoding='utf-8') as f:
                        f.write(f"\n{new_fact_str}")
                    print(f"OK, I will remember that {x} is {y}.")
            except Exception as e:
                print("Sorry, I could not parse that logical statement.")
        elif cmd == 4:
            # Check that X is Y
            x = clean_logic_str(params[1]).lower()
            y = clean_logic_str(params[2]).capitalize()
            fact_str = f"{y}({x})"
            try:
                expr = read_expr(fact_str)
                neg_expr = read_expr(f"-({fact_str})")
                
                if ResolutionProver().prove(expr, kb, verbose=False):
                    print("Correct")
                elif ResolutionProver().prove(neg_expr, kb, verbose=False):
                    print("Incorrect")
                else:
                    print("I don't know")
            except Exception as e:
                print("Sorry, I could not parse that logical query.")
        elif cmd == 6:
            # EXTRA FEATURE: I know that X VERB Y (Multi-valued predicate)
            x = clean_logic_str(params[1]).lower()
            verb = params[2].strip()
            y = clean_logic_str(params[3]).lower()
            new_fact_str = f"{verb}({x},{y})"
            try:
                new_expr = read_expr(new_fact_str)
                # Check contradiction
                temp_kb = kb + [new_expr]
                from nltk.inference import ResolutionProver
                if ResolutionProver().prove(read_expr('Zzz(dummy)'), temp_kb, verbose=False):
                    print(f"Contradiction found! I cannot add '{new_fact_str}' to my knowledge base.")
                else:
                    kb.append(new_expr)
                    with open('badminton_kb.txt', 'a') as f:
                        f.write(f"\n{new_fact_str}")
                    print(f"OK, I will remember that '{x}' {verb.lower()} '{y}'.")
            except Exception as e:
                print("Sorry, I could not parse that complex logical statement.")
        elif cmd == 7:
            # EXTRA FEATURE: Check that X VERB Y
            x = clean_logic_str(params[1]).lower()
            verb = params[2].strip()
            y = clean_logic_str(params[3]).lower()
            fact_str = f"{verb}({x},{y})"
            try:
                expr = read_expr(fact_str)
                neg_expr = read_expr(f"-{fact_str}")
                from nltk.inference import ResolutionProver
                if ResolutionProver().prove(expr, kb, verbose=False):
                    print("Correct")
                elif ResolutionProver().prove(neg_expr, kb, verbose=False):
                    print("Incorrect")
                else:
                    print("I don't know")
            except Exception as e:
                print("Sorry, I could not parse that complex logical query.")
        elif cmd == 8:
            # EXTRA FEATURE: Knowledge Graph Reasoning (NetworkX)
            entity1 = clean_logic_str(params[1]).lower()
            entity2 = clean_logic_str(params[2]).capitalize()
            entity2_lower = clean_logic_str(params[2]).lower()
            
            try:
                import networkx as nx
                import re
                
                # Build the Knowledge Graph from our KB file directly
                G = nx.DiGraph()
                with open('badminton_kb.txt', 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line: continue
                        
                        # Match implications: all x.(A(x) -> B(x))
                        imp_match = re.match(r'all x\.\(([A-Za-z_\-]+)\(x\) -> ([A-Za-z_\-]+)\(x\)\)', line)
                        if imp_match:
                            a, b = imp_match.groups()
                            G.add_edge(a, b, relation='implies')
                            continue
                            
                        # Match binary facts: Verb(x,y)
                        bin_match = re.match(r'([A-Za-z_\-]+)\(([A-Za-z0-9_]+),([A-Za-z0-9_]+)\)', line)
                        if bin_match:
                            verb, x, y = bin_match.groups()
                            G.add_edge(x, y, relation=verb)
                            continue
                            
                        # Match unary facts: A(x)
                        unary_match = re.match(r'([A-Za-z_\-]+)\(([A-Za-z0-9_]+)\)', line)
                        if unary_match:
                            a, x = unary_match.groups()
                            G.add_edge(x, a, relation='is_a')
                            continue
                            
                # The target might be capitalized 'Human' or lowercase 'lindan', test both
                target = entity2 if G.has_node(entity2) else entity2_lower
                
                if not G.has_node(entity1):
                    print(f"I don't have any knowledge about '{entity1}' in my Graph.")
                elif not G.has_node(target):
                    print(f"I don't have any knowledge about '{target}' in my Graph.")
                else:
                    try:
                        path = nx.shortest_path(G, source=entity1, target=target)
                        path_str = " -> ".join(path)
                        print(f"Graph Traversal Deduction: {path_str}")
                    except nx.NetworkXNoPath:
                        print("I cannot find any logical path or connection between them in my knowledge graph.")
                        
            except ImportError:
                print("NetworkX library is not installed for Graph Reasoning.")
            except Exception as e:
                print(f"Graph reasoning error: {e}")
        elif cmd == 9:
            # EXTRA FEATURE: Mathematical Calculator
            math_str = params[1].strip()
            
            # To prevent arbitrary code injection into eval(), explicitly strip strictly non-math characters
            import re
            safe_str = re.sub(r'[^0-9\+\-\*\/\(\)\. ]', '', math_str)
            try:
                if not safe_str.strip():
                    raise ValueError("No valid mathematical symbols found.")
                result = eval(safe_str)
                print(f"The mathematical answer is: {result}")
            except ZeroDivisionError:
                print("Error: You cannot divide a number by zero mathematically!")
            except Exception as e:
                print("Sorry, I could not compute that exact mathematical expression.")
        elif cmd == 10:
            # EXTRA FEATURE: Local Multi-Object Detection using YOLOv8 (Replaces Azure)
            import tkinter as tk
            from tkinter import filedialog
            import os
            print("Please select an image from the dialog box for Multi-Object Detection...")
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            filepath = filedialog.askopenfilename(
                title="Select Image for YOLO Object Detection",
                filetypes=[("Image files", "*.jpg *.jpeg *.png")]
            )
            if not filepath:
                print("No image selected.")
            else:
                try:
                    from ultralytics import YOLO
                    print("Loading Local YOLOv8 AI Model (No API Key Required)...")
                    # Loads a small, fast YOLOv8 model trained on COCO
                    object_model = YOLO("yolov8n.pt") 
                    print("Analyzing image for multiple objects...")
                    results = object_model(filepath)
                    
                    boxes = results[0].boxes
                    if len(boxes) > 0:
                        detected_classes = [object_model.names[int(box.cls)] for box in boxes]
                        print(f"I found {len(detected_classes)} objects: {', '.join(detected_classes)}")
                    else:
                        print("I couldn't detect any generic objects in this image.")
                        
                    # Automatically draws and displays the colored bounding boxes
                    results[0].show()
                    
                except ImportError:
                    print("Please install ultralytics via 'pip install ultralytics' first.")
                except Exception as e:
                    print(f"Object detection failed: {e}")
        elif cmd == 5:
            # Trigger Image Classification using CNN Model
            if cnn_model is None:
                print("Sorry, my visual cortex (CNN model) is not currently loaded. Did you forget to run train_cnn.py?")
            else:
                try:
                    root = tk.Tk()
                    root.withdraw()
                    root.wm_attributes('-topmost', 1)
                    print("Please select an image from the dialog box...")
                    file_path = filedialog.askopenfilename(
                        title="Select an Image for Classification",
                        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
                    )
                    root.destroy()
                    
                    if file_path:
                        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
                        img = Image.open(file_path).convert('RGB')
                        img = img.resize((224, 224))
                        img_array = np.array(img).astype(np.float32)
                        img_array = np.expand_dims(img_array, axis=0)
                        
                        # Apply MobileNetV2 input formatting normalization
                        img_array = preprocess_input(img_array)
                        
                        pred = cnn_model.predict(img_array, verbose=0)
                        idx = np.argmax(pred[0])
                        conf = pred[0][idx] * 100
                        predicted_label = custom_classes[idx].replace('_', ' ')
                        print(f"I am {conf:.1f}% confident this image contains: {predicted_label}.")
                    else:
                        print("No image was selected.")
                except Exception as e:
                    print(f"Error processing the image: {e}")
        elif cmd == 99:
            # Fallback to similarity search using TF-IDF and Cosine Similarity
            if processed_csv_questions:
                processed_user_input = preprocess_text(userInput)
                all_questions = processed_csv_questions + [processed_user_input]
                
                vectorizer = TfidfVectorizer()
                tfidf_matrix = vectorizer.fit_transform(all_questions)
                
                # Compare the last element (user input) against all others
                cosine_sims = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
                best_match_idx = cosine_sims.argmax()
                best_match_score = cosine_sims[best_match_idx]
                
                if best_match_score > 0.3:
                    print(csv_answers[best_match_idx])
                else:
                    print("I did not get that, please try again.")
            else:
                print("I did not get that, please try again.")
    else:
        print(answer)