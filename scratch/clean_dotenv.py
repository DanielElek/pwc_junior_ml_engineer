import json
import glob

notebooks = glob.glob("*.ipynb")

for nb_file in notebooks:
    with open(nb_file, 'r') as f:
        data = json.load(f)

    edited = False
    for cell in data.get('cells', []):
        if cell['cell_type'] == 'code':
            new_source = []
            for line in cell.get('source', []):
                if 'from dotenv import load_dotenv' in line or 'load_dotenv()' in line:
                    edited = True
                    continue # exclude line
                new_source.append(line)
            cell['source'] = new_source

    if edited:
        print(f"Purged dotenv from {nb_file}")
        with open(nb_file, 'w') as f:
            json.dump(data, f, indent=1)
