import json
import os

NOTEBOOK_PATH = '/Users/danielelek/Documents/GitHub/pwc_junior_ml_engineer/evaluation_notebook.ipynb'

with open(NOTEBOOK_PATH, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'markdown':
        src = cell['source']
        for i in range(len(src)):
            # Line 9 equivalent
            if "frameworköt használjuk," in src[i] or "ciklusaink minőségét" in src[i]:
                src[i] = src[i].replace("használjuk, hogy mérni tudjuk", "használom, hogy mérni lehessen")
                src[i] = src[i].replace("ciklusaink minőségét", "ciklusok minőségét")
            
            # Line 85 equivalent
            if "teszteljük" in src[i]:
                src[i] = src[i].replace("teszteljük", "tesztelem")
                
            # Line 121 equivalent
            if "Végigiterálunk" in src[i]:
                src[i] = src[i].replace("Végigiterálunk", "Végigiterálok")
            if "Kiszedjük" in src[i]:
                src[i] = src[i].replace("Kiszedjük", "Kiszedem")
                
            # Line 1545 equivalent
            if "Átkonvertáljuk" in src[i]:
                src[i] = src[i].replace("Átkonvertáljuk", "Átkonvertálom")
            if "kiszámoljuk" in src[i]:
                src[i] = src[i].replace("kiszámoljuk", "kiszámolom")
            if "a mi lokál LLM-ünket" in src[i]:
                src[i] = src[i].replace("a mi lokál LLM-ünket", "a saját lokál LLM-emet")
                
            # Line 1902 equivalent
            if "használnunk" in src[i]:
                src[i] = src[i].replace("használnunk", "használni")

with open(NOTEBOOK_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
