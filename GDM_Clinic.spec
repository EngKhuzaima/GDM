# GDM_Clinic.spec
# PyInstaller specification file for GDM Clinical Predictor
# Run: pyinstaller GDM_Clinic.spec

import os
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

block_cipher = None

# Collect all tensorflow data/binaries
tf_datas, tf_binaries, tf_hiddenimports = collect_all('tensorflow')
keras_datas, keras_binaries, keras_hiddenimports = collect_all('keras')

# Hidden imports that PyInstaller misses for this stack
hidden_imports = [
    # Flask ecosystem
    'flask', 'flask_cors', 'jinja2', 'werkzeug',
    'werkzeug.serving', 'werkzeug.debug',
    # Sklearn experimental (MUST be explicitly included)
    'sklearn.experimental',
    'sklearn.impute._iterative',
    'sklearn.utils._typedefs',
    'sklearn.utils._heap',
    'sklearn.utils._sorting',
    'sklearn.utils._vector_sentinel',
    'sklearn.neighbors._partition_nodes',
    # XGBoost
    'xgboost',
    'xgboost.sklearn',
    # LightGBM
    'lightgbm',
    # Data
    'pandas', 'numpy', 'scipy', 'scipy.sparse',
    'openpyxl',
    # imbalanced-learn (used in training, not needed in dist - kept for safety)
    'imblearn',
    # Project specific modules (hidden because PyInstaller cannot trace obfuscated imports)
    'app', 'predict', 'database',
] + tf_hiddenimports + keras_hiddenimports

# Data files to bundle (read-only: templates, static, models)
added_datas = [
    ('templates', 'templates'),
    ('static', 'static'),
    ('models', 'models'),
] + tf_datas + keras_datas

a = Analysis(
    ['dist_obf/launcher.py'],
    pathex=['dist_obf'],
    binaries=tf_binaries + keras_binaries,
    datas=added_datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Exclude heavy dev-only packages to reduce size
        'matplotlib', 'IPython', 'ipykernel', 'notebook',
        'tkinter', 'unittest', 'test',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='GDM_Clinic',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,          # Keep console visible so doctor can see status
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='GDM_Clinic',
)
