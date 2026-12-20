# =============================================================================
# FILE: run_build.py
# PURPOSE: Safe, non-destructive builder script that monkey-patches Python's
#          standard library `dis.py` to prevent bytecode index errors
#          when analyzing obfuscated PyArmor code, then executes PyInstaller.
# =============================================================================

import dis
import sys
import os

# 1. Monkey-patch dis._get_const_info to handle PyArmor bytecode obfuscation gracefully.
# PyArmor modifies bytecode structure which causes standard Python disassembler
# to raise IndexError: tuple index out of range.
original_get_const_info = dis._get_const_info

def patched_get_const_info(const_index, const_list):
    try:
        return original_get_const_info(const_index, const_list)
    except IndexError:
        # Fallback to prevent crash during PyInstaller static import analysis
        return (None, f'UNKNOWN_CONST_{const_index}')

dis._get_const_info = patched_get_const_info
print("Successfully applied in-memory bytecode analysis patch.")

# 2. Execute PyInstaller programmatically
if __name__ == '__main__':
    import PyInstaller.__main__
    print("Starting PyInstaller build...")
    PyInstaller.__main__.run(['-y', 'GDM_Clinic.spec'])
