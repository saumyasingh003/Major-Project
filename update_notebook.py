import json
import os

file_path = r'd:\Projects\major\skin_classification_research.ipynb'

with open(file_path, 'r', encoding='utf-8') as f:
    notebook = json.load(f)

# Replacements list (target, replacement)
replacements = [
    ('VGG16', 'VGG19'),
    ('base_model.layers[:-4]', 'base_model.layers[:-5]')
]

for cell in notebook['cells']:
    if 'source' in cell:
        new_source = []
        for line in cell['source']:
            updated_line = line
            for target, replacement in replacements:
                updated_line = updated_line.replace(target, replacement)
            new_source.append(updated_line)
        cell['source'] = new_source

with open(file_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Successfully updated VGG16 to VGG19 in the notebook.")
