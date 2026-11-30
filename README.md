# DAV Simulator

An academic Python/Django system for ventricular assist device (VAD) simulation, physiological signal analysis, and hemodynamic control evaluation.

The project combines ECG R-peak detection using a convolutional neural network (CNN), arterial blood pressure (ABP) analysis, hemodynamic parameter estimation, fuzzy-logic-based physiological demand inference, pump characteristic curves, and pump speed (RPM) control simulation using a Windkessel cardiovascular model. This is a research prototype and has not been validated for clinical use.

## Requirements

- Python **3.13** (original environment: 3.13.2).
- Git and Git LFS.
- Sufficient disk space for TensorFlow, the trained model (~305 MB), and imported signals.

The direct dependency versions used in the original environment are listed in `requirements.txt`. The training notebook is supplementary material; the dependency file is intended for the application and result-generation scripts, not for full reproduction of model training.

## Installation on Windows (PowerShell)

Install **Python 3.13** first. In the Windows installer, select **Add Python to PATH** and keep the Python Launcher (`py`) enabled. Install Git and Git LFS as well. Close and reopen PowerShell after installation.

Verify the Python installation:

```powershell
py -3.13 --version
```

The command should display `Python 3.13.x`. Then clone the repository and set up the environment:

```powershell
git lfs install
git clone https://github.com/thiagoolivernas-lab/dav-simulator.git
cd dav-simulator
git lfs pull
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe manage.py migrate
.\.venv\Scripts\python.exe manage.py runserver
```

Open http://127.0.0.1:8000/dav/ in your browser. The main dashboard is available at http://127.0.0.1:8000/.

On Linux/macOS, create the environment with `python3.13 -m venv .venv`, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`, and copy the configuration with `cp .env.example .env`.

To access `/admin/`, create your own user:

```powershell
.\.venv\Scripts\python.exe manage.py createsuperuser
```

The SQLite database is created by the migrations. Users and records from the original machine are not distributed.

## AI model and Git LFS

The file `DAVsimulator/modelos/cnn_ecg_treinado.keras` is required at application startup and is tracked using Git LFS, as specified in `.gitattributes`. Clone with Git and run `git lfs pull` to retrieve the complete model. If Keras fails to load it, check that the file is approximately 305 MB; a file containing only a few lines is merely the LFS pointer.

## PhysioNet data and import

Signals, uploads, and the local database are not included in the repository. To reproduce the analyses, download record **3000003** from the **MIMIC-III Waveform Database, version 1.0**, directly from the source:

[Download record 3000003 from PhysioNet](https://physionet.org/content/mimic3wdb/1.0/30/3000003/#files-panel)

### 1. Download the files and prepare the ZIP archive

1. Open the link above and locate the files in the `3000003` directory under **Files**. The general download command on the page refers to the entire database; for this project, download only the files belonging to this record.
2. Create a directory named `3000003` on your computer and save the listed files there, preserving their original names and extensions. Use the file download option; if the browser displays the contents of a `.hea` file, save the original file without appending `.txt`.
3. Include `3000003.hea`, `3000003_layout.hea`, all `.hea` and `.dat` pairs for segments `3000003_0001` through `3000003_0017`, `3000003n.hea`, `3000003n.dat`, and `RECORDS`. Each segment requires its matching `.hea` and `.dat` files in the same directory.
4. Compress the directory into a **ZIP** archive named `3000003.zip`. On Windows, right-click the directory and select the ZIP compression option (or **Send to → Compressed (zipped) folder**, depending on the Windows version). The application accepts files within the `3000003` directory inside the ZIP archive; extraction before upload is not required.

### 2. Import into DAV Simulator

After installation, with the server running (`python manage.py runserver` in the virtual environment):

1. Open the [Dataset Upload page](http://127.0.0.1:8000/dav/datasets/upload/) or navigate to the dataset list and select the dataset upload action.
2. Complete the form:

   | Field | Value |
   | --- | --- |
   | Name | `MIMIC — record 3000003` |
   | Record ID | `3000003` |
   | ZIP file | Select `3000003.zip` |
   | Sampling frequency (Hz) | `125` Hz for this record's waveform signals |

3. Save the dataset and wait for processing. The application extracts the ZIP archive, reads the headers, and registers the detected signals.
4. In the [dataset list](http://127.0.0.1:8000/dav/datasets/), select the record name and then the signal visualization action.
5. Select the desired segment on the signal page. For the default experiment in the dissertation script, use `3000003_0008`; the alternative analysis uses `3000003_0010`.

If no segments appear, verify that the ZIP archive contains the `.hea`/`.dat` pairs with their original names. Signal availability may vary across segments; select a segment containing the channels required for the analysis.

### 3. Run the analyses

Explore the simulator at `/dav/`, controller tuning at `/dav/sintonia/`, and the validation pages through the menu. To generate reports using the scripts, follow the next section. For a reproduction-oriented installation, import record `3000003` first, as the scripts select the first record in the database.

The script `DAVsimulator/dataset/download_mimic.py` only reads the remote record and prints information; it does not prepare the ZIP archive or register the signals in the application.

**Data source:** Moody, B., Moody, G., Villarroel, M., Clifford, G. D., & Silva, I. (2020). *MIMIC-III Waveform Database (version 1.0).* PhysioNet. [DOI: 10.13026/c2607m](https://doi.org/10.13026/c2607m). Consult the PhysioNet page for the terms of use and required citations when using these data in academic work.

## Verification and results

```powershell
.\.venv\Scripts\python.exe manage.py check
.\.venv\Scripts\python.exe manage.py test
.\.venv\Scripts\python.exe gerar_resultados_controle_final.py
```

Both result-generation scripts require an imported record and the segments expected by the experiment. They select the first record in the database; to reproduce the original experiment, import the corresponding record before running them. View the available options with `python gerar_resultados_dissertacao_final.py --help`. Generated reports, CSV files, and figures are stored in the `resultados_*` directories, which are ignored by Git.

## Repository structure

| Path | Contents |
| --- | --- |
| `meusistema/` | Django settings and URL routing |
| `DAVsimulator/` | Interface, data models, forms, and migrations |
| `DAVsimulator/services/` | Signal processing, AI, fuzzy logic, and control |
| `DAVsimulator/modelos/` | Trained CNN, stored using Git LFS |
| `projeto/` | Dashboard and shared templates |
| `gerar_resultados_*.py` | Experimental result generation |
| `CNN_ECG_ATUAL.ipynb` | Supplementary training notebook |
