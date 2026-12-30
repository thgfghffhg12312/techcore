#!/usr/bin/env python3
"""
Validation script to check the TechCore project structure
"""

import os
import sys
from pathlib import Path

def validate_project_structure():
    """Validate that all required files and directories exist"""
    
    # Define required files and directories
    required_items = [
        "Cargo.toml",
        "README.md", 
        "DEVELOPMENT.md",
        "Makefile",
        "config.toml",
        "build.bat",
        "crates/techcore-common/Cargo.toml",
        "crates/techcore-common/src/lib.rs",
        "crates/techcore-engine/Cargo.toml",
        "crates/techcore-engine/src/lib.rs",
        "crates/techcore-engine/src/main.rs",
        "examples/basic_inference.rs"
    ]
    
    print("Validating TechCore project structure...")
    print("=" * 50)
    
    missing_items = []
    for item in required_items:
        if not os.path.exists(item):
            missing_items.append(item)
            print(f"❌ MISSING: {item}")
        else:
            print(f"✅ FOUND: {item}")
    
    print("\n" + "=" * 50)
    
    if missing_items:
        print(f"❌ Found {len(missing_items)} missing items:")
        for item in missing_items:
            print(f"   - {item}")
        return False
    else:
        print("✅ All required items found!")
        return True

def validate_cargo_toml():
    """Validate that Cargo.toml files have correct content"""
    print("\nValidating Cargo.toml files...")
    print("-" * 30)
    
    # Check workspace Cargo.toml
    try:
        with open("Cargo.toml", "r") as f:
            content = f.read()
            if "workspace" not in content:
                print("❌ Workspace Cargo.toml missing workspace definition")
                return False
            print("✅ Workspace Cargo.toml valid")
    except Exception as e:
        print(f"❌ Error reading workspace Cargo.toml: {e}")
        return False
    
    # Check individual crates
    crates = ["techcore-common", "techcore-engine"]
    for crate in crates:
        try:
            with open(f"crates/{crate}/Cargo.toml", "r") as f:
                content = f.read()
                if "package" not in content:
                    print(f"❌ {crate}/Cargo.toml missing package definition")
                    return False
            print(f"✅ {crate}/Cargo.toml valid")
        except Exception as e:
            print(f"❌ Error reading {crate}/Cargo.toml: {e}")
            return False
    
    return True

if __name__ == "__main__":
    print("TechCore Project Structure Validator")
    print("=" * 50)
    
    success = True
    success &= validate_project_structure()
    success &= validate_cargo_toml()
    
    print("\n" + "=" * 50)
    if success:
        print("✅ All validations passed!")
        sys.exit(0)
    else:
        print("❌ Some validations failed!")
        sys.exit(1)