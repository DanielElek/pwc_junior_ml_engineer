import json

with open("pipeline_steps.ipynb", "r") as f:
    data = json.load(f)

for cell in data["cells"]:
    if cell["cell_type"] == "code":
        new_source = []
        for line in cell["source"]:
            if 'os.environ["MODEL_MODE"] = os.getenv("MODEL_MODE", "LOCAL")' in line:
                new_source.append("import config\n")
            elif 'print(f"Rendszer üzemmód' in line:
                new_source.append('print(f"Rendszer üzemmód: {config.MODEL_MODE}")\n')
            else:
                new_source.append(line)
        cell["source"] = new_source

with open("pipeline_steps.ipynb", "w") as f:
    json.dump(data, f, indent=1)
