# =============================================================================
# FILE: launcher.py
# PURPOSE: Entry point for the packaged EXE. This file:
#   1. Detects if running inside a PyInstaller bundle
#   2. Sets correct paths for templates, static, models, data
#   3. Starts the Flask app in a background thread
#   4. Opens the browser automatically
#   5. Keeps the console alive so the server stays running
# =============================================================================

import os
import sys
import time
import threading
import webbrowser
import ctypes
import winreg

# Detect PyInstaller bundle path
if getattr(sys, 'frozen', False):
    # Running as compiled EXE — files are extracted to sys._MEIPASS
    BASE_DIR = sys._MEIPASS
    # Database should be saved next to the EXE (writable), not inside bundle
    DB_DIR = os.path.dirname(sys.executable)
else:
    # Running as normal Python script
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DB_DIR = BASE_DIR

def check_dependencies():
    """Verify that Microsoft Visual C++ 2015-2022 Redistributable (x64) is installed."""
    try:
        # Check registry path for VS 14.0 (covers 2015-2022) Runtimes
        key_path = r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"
        try:
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path)
            installed, _ = winreg.QueryValueEx(key, "Installed")
            key.Close()
            if installed == 1:
                return True
        except FileNotFoundError:
            pass
        
        # Fallback check: check if the essential runtime DLL is loadable by the system
        try:
            handle = ctypes.windll.kernel32.LoadLibraryW("msvcp140.dll")
            if handle != 0:
                ctypes.windll.kernel32.FreeLibrary(handle)
                return True
        except Exception:
            pass
            
        return False
    except Exception:
        # If check fails for other reasons (e.g. non-Windows sandbox), default to True to allow execution
        return True

def show_dependency_error():
    """Pop up a native Windows error dialog informing user of the missing runtime."""
    error_msg = (
        "CRITICAL ERROR: Missing System Dependency\n\n"
        "This PC is missing the required 'Microsoft Visual C++ 2015-2022 Redistributable (x64)'.\n"
        "This runtime component is required by the machine learning models (TensorFlow, NumPy).\n\n"
        "Would you like to open the Microsoft direct download link in your browser to install it now?\n"
        "(You will need to restart this application after installing it.)"
    )
    
    # MB_YESNO (4) | MB_ICONERROR (16) | MB_TOPMOST (262144)
    response = ctypes.windll.user32.MessageBoxW(
        0,
        error_msg,
        "GDM Risk Assessment System - Missing Dependency",
        4 | 16 | 262144
    )
    
    if response == 6:  # User clicked "Yes" (IDYES)
        webbrowser.open("https://aka.ms/vs/17/release/vc_redist.x64.exe")

# Set environment before importing anything heavy
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Change working directory so relative paths in app.py work
os.chdir(DB_DIR)

# Patch paths for Flask and model loading
os.environ['GDM_BASE_DIR'] = BASE_DIR
os.environ['GDM_DB_DIR'] = DB_DIR

PORT = 5000
URL = f'http://localhost:{PORT}'


def open_browser():
    """Wait for Flask to start, then open the browser."""
    time.sleep(3)
    print(f"\n  Opening browser at {URL} ...")
    webbrowser.open(URL)


def main():
    # Verify required Windows Visual C++ runtime dependency
    if sys.platform == 'win32':
        if not check_dependencies():
            show_dependency_error()
            sys.exit(1)

    print("=" * 55)
    print("  GDM Clinical Predictor — Portable Launcher")
    print("  Developed by DEV EDGE Technologies")
    print("=" * 55)
    print(f"\n  Base directory : {BASE_DIR}")
    print(f"  Database saves : {DB_DIR}")
    print(f"  Server URL     : {URL}")
    print()

    # Start browser opener in background
    threading.Thread(target=open_browser, daemon=True).start()

    # Import and run Flask app (imports happen here so paths are set first)
    from app import app
    
    print("=" * 55)
    print("  Server is running! Do NOT close this window.")
    print(f"  Open browser at: {URL}")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 55)
    
    app.run(host='0.0.0.0', port=PORT, debug=False, use_reloader=False)


if __name__ == '__main__':
    main()
