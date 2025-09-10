import os
import yaml

def create_structure(base_path: str, structure: dict):
    for name, content in structure.items():
        path = os.path.join(base_path, name)
        if isinstance(content, dict):
            os.makedirs(path, exist_ok=True)
            create_structure(path, content)
        else:
            os.makedirs(base_path, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content or "")

if __name__ == "__main__":
    with open("project_structure.yaml", "r", encoding="utf-8") as f:
        structure = yaml.safe_load(f)
    create_structure(".", structure)
    print("✅ Project structure created")
