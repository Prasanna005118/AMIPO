# AMIPO Phase 7 Installation

This package is an overlay for an existing AMIPO project.

## 1. Backup the current project in Colab

```python
from pathlib import Path
import shutil

AMIPO_ROOT = Path("/content/drive/MyDrive/AMIPO")
BACKUP_ROOT = Path("/content/drive/MyDrive/AMIPO_phase6_backup")

if BACKUP_ROOT.exists():
    shutil.rmtree(BACKUP_ROOT)

shutil.copytree(AMIPO_ROOT, BACKUP_ROOT)

print("Backup:", BACKUP_ROOT)
assert BACKUP_ROOT.exists()
```

## 2. Upload this ZIP

```python
from google.colab import files
uploaded = files.upload()
```

Upload `AMIPO_phase7.zip`.

## 3. Extract into a temporary directory

```python
from pathlib import Path
import zipfile

zip_path = Path("/content/AMIPO_phase7.zip")
extract_root = Path("/content/AMIPO_phase7")

if extract_root.exists():
    import shutil
    shutil.rmtree(extract_root)

with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(extract_root)

print("Extracted:", extract_root)
```

## 4. Overlay the package

```python
import shutil

package_root = extract_root

for source in package_root.iterdir():
    destination = AMIPO_ROOT / source.name

    if source.is_dir():
        destination.mkdir(parents=True, exist_ok=True)

        for item in source.iterdir():
            target = destination / item.name

            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
    else:
        shutil.copy2(source, destination)

print("Phase 7 overlay complete.")
```

## 5. Verify

```python
required = [
    AMIPO_ROOT / "src/protection/text.py",
    AMIPO_ROOT / "src/protection/__init__.py",
    AMIPO_ROOT / "tests/test_phase7.py",
    AMIPO_ROOT / "notebooks/07_text_protection.ipynb",
]

for path in required:
    print(path, "->", "OK" if path.exists() else "MISSING")

assert all(path.exists() for path in required)
```

The ZIP does not overwrite the main project until the backup exists.
