import json

file_path = r'd:\Projects\major\skin_classification_research.ipynb'

with open(file_path, 'r', encoding='utf-8') as f:
    notebook = json.load(f)

replacements = {
    "# Paper: VGG19 base \u2192 Flatten \u2192 Dense(256) \u2192 Dropout \u2192 Dense(4, softmax)": "# Architecture: VGG19 base \u2192 Flatten \u2192 Dense(512) \u2192 BN \u2192 Dropout \u2192 Dense(256) \u2192 BN \u2192 Dropout \u2192 Dense(4, softmax)",
    "# Unfreeze the last conv block of VGG19 (block5: last 4 layers)": "# Unfreeze the last conv block of VGG19 (block5: last 5 layers)"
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

print("Refined comments in the notebook.")
