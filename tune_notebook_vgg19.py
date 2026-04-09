import json

file_path = r'd:\Projects\major\skin_classification_research.ipynb'

with open(file_path, 'r', encoding='utf-8') as f:
    notebook = json.load(f)

replacements = {
    "PHASE2_LR      = 1e-5": "PHASE2_LR      = 5e-6",
    "layers.Dropout(0.5)": "layers.Dropout(0.6)",
    "layers.Dropout(0.3)": "layers.Dropout(0.4)",
    "base_model.layers[:-5]": "base_model.layers[:-3]",
    "block5: last 5 layers": "block5: last 3 layers",
    "unfroze VGG19 block5 (last conv block)": "unfroze VGG19 (last 3 layers)"
}

for cell in notebook['cells']:
    if 'source' in cell:
        new_source = []
        for line in cell['source']:
            updated_line = line
            for target, replacement in replacements.items():
                if target in updated_line:
                    updated_line = updated_line.replace(target, replacement)
            new_source.append(updated_line)
        cell['source'] = new_source

with open(file_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Tuned VGG19 hyperparameters and unfreezing logic in the notebook.")
