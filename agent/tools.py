from langchain_core.tools import tool
import os
import shutil

@tool
def create_folder(path: str) -> str:
    """Creates a folder at the given path"""
    os.makedirs(path, exist_ok=True)
    return f"Folder created: {path}"
@tool
def move_file(src: str, dest: str) -> str:
    """Moves a file from src to dest folder"""
    if not os.path.exists(src):
        return f"File not found, skipping: {src}"
    src = os.path.normpath(src.replace("\\\\", "\\"))
    dest = os.path.normpath(dest.replace("\\\\", "\\"))
    
    if os.path.splitext(dest)[1]:
        dest = os.path.dirname(dest)
    os.makedirs(dest, exist_ok=True)
    dest_file = os.path.join(dest, os.path.basename(src))
    if os.path.exists(dest_file):
        return f"Already exists at dest, skipping: {src}"
    shutil.move(src, dest)
    return f"Moved {src} to {dest}"