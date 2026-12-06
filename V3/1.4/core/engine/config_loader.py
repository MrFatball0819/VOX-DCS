import json
from pathlib import Path

def load_master_config(config_dir: str = "config"):
    base_path = Path(config_dir)
    
    # 1. Load shared wheels
    with open(base_path / "shared_wheels.json", "r") as f:
        shared_wheels = json.load(f)["shared_sub_wheels"]
        
    # 2. Merge all master_actions domain files
    actions = {}
    for file in (base_path / "master_actions").glob("*.json"):
        with open(file, "r") as f:
            data = json.load(f)
            actions.update(data["actions"])
            
    # 3. Merge all wheel_mappings domain files
    bindings = []
    for file in (base_path / "wheel_mappings").glob("*.json"):
        with open(file, "r") as f:
            data = json.load(f)
            bindings.extend(data["bindings"])
            
    return actions, bindings, shared_wheels