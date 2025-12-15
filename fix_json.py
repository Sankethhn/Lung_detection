import json

classes = ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"]

with open("static/models/classes.json", "w") as f:
    json.dump(classes, f, indent=2)

print("JSON file created successfully!")
