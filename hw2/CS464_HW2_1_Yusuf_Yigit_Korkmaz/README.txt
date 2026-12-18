CS464 Homework 2 - PCA and Multinomial Logistic Regression
Yusuf Yigit Korkmaz | Student ID: 22201749 | Section: 1

FILES
solution.ipynb: executed code, derivations, figures, checks, and final report.
report.pdf: the LaTeX report with black text and colored plots.
report.tex: the editable LaTeX source.
report_figures/: the four figure files used by the source.
requirements.txt: tested direct package versions.
export_latex.py: exports the LaTeX report without rerunning the experiments.

ENVIRONMENT
Python 3.14.3
NumPy 2.4.6
Matplotlib 3.10.9
IPykernel 7.4.0
nbformat 5.11.1
nbconvert 7.18.0
Beautiful Soup 4.15.0
Mistune 3.4.0
Tectonic 0.17.0 is used to compile the LaTeX report. It is not a Python package.

Tested hardware: Apple MacBook Pro, Apple M1 Pro, 10 CPU cores, 16 GB RAM.
Operating system: macOS 15.7.4, arm64.
Computation uses the CPU and float64 arrays. No GPU is required.

INSTALLATION
Use Python 3.14 and open a terminal in this folder:
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

On Windows, activate with .venv\Scripts\activate instead.
VS Code also needs the Python and Jupyter extensions to open the notebook.

DATA
The supplied dataset is not included in the submission ZIP.
Put the three original assignment files in data/ next to solution.ipynb:

    solution.ipynb
    report.pdf
    report.tex
    README.txt
    requirements.txt
    export_latex.py
    report_figures/
        variance_comparison.png
        principal_directions.png
        reconstruction.png
        learning_comparison.png
    data/
        train.npz
        validation.npz
        test.npz

Each file contains images and labels. The fixed split is 50,000 training,
10,000 validation, and 10,000 test images. Use the supplied NPZ files;
do not create a new split or download a different prepared version.
The notebook expects its working directory to be this folder.

RUN IN VS CODE
1. Open solution.ipynb.
2. Select the Python interpreter from the new .venv as the notebook kernel.
3. Use Restart Kernel, then Run All. Run from the first cell to the last.
4. Save the notebook so that all outputs are stored in the file.

OPTIONAL COMMAND-LINE EXECUTION
Register a kernel for this environment once:
    python -m ipykernel install --user --name cs464-hw2 --display-name "CS464 HW2"

Run from the folder containing solution.ipynb:
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=cs464-hw2 --ExecutePreprocessor.timeout=1200 solution.ipynb

EXPORT THE REPORT
After saving a fully executed notebook, run:
    python export_latex.py

The exporter reads the saved outputs; it does not train the models.
It writes report.tex, extracts the four report figures, and compiles report.pdf
with Tectonic. Install Tectonic separately to use this build command.
To write only the source and figures, use:
    python export_latex.py --source-only
The source can also be compiled from this folder with a standard LaTeX
distribution, for example by running pdflatex report.tex twice.

The compact report has seven pages. It omits code inputs and all console
output. Required measured errors are shown in tables. Variance plots are
shown side by side, and the selected models share three learning-curve
panels. All required findings, numerical checks, and results are kept.
The discussion includes the feature-count and accuracy trade-off, the
reconstruction error reduction, and measured changes in epochs 16-20.
The full code, detailed explanations, and outputs remain in the notebook.
Report text and equations are black. Plots use color and line styles to
separate representations. PCA directions use a signed red-blue scale.
The original Fashion-MNIST images and their reconstructions are grayscale.
The report opens offline.

SEEDS AND RUNTIME
Training seed: 42. It is reset at the start of each run, so all runs use
the same sequence of epoch permutations. Synthetic gradient-check seed: 42.
PCA uses deterministic symmetric eigendecomposition. Eigenvector signs may
differ between numerical libraries without changing PCA results.

A complete clean validation run took about 18 seconds on the tested machine.
Training and full-partition evaluation for all 16 runs took about 15 seconds.
This timing used OPENBLAS_NUM_THREADS=2, OMP_NUM_THREADS=2, and
VECLIB_MAXIMUM_THREADS=2 before starting Python. These settings only control
CPU threads. The time on another machine or with other thread settings can
be different. Report export and package installation are not in this timing.
Actual timings are also printed near the end of the notebook.

EXPERIMENT SETTINGS
Images are flattened to 784 features and divided by 255.
Only training data is used to learn the mean and PCA basis. All sets use
that same mean and basis. PCA coordinates are not whitened or rescaled.
Representations: raw centered pixels and PCA dimensions 9, 84, and 187.
Learning rates: 0.05 and 0.2. Regularization: 0 and 0.0001.
Batch size: 256, including the final batch of 80. Epochs: 20.
Every run starts with zero weights and biases. Biases are not regularized.
There is no early stopping, augmentation, schedule, or extra tuning.

Models are selected by final-epoch validation accuracy, with ties broken by
lower validation cross-entropy, then lower learning rate, then lower
regularization. Curves use unregularized cross-entropy measured on the full
partitions after each epoch. Validation data is not used for training.
Test labels are used to choose the first reconstruction image of each class.
Classification test scores are not calculated.

MAIN RESULTS
The smallest dimensions for 70%, 90%, and 95% training variance are 9, 84,
and 187. The achieved ratios are 70.6891%, 90.0717%, and 95.0092%.
Validation reconstruction MSE for 10, 50, 100, and 200 components:
    0.02441087, 0.01201085, 0.00769876, 0.00410679.
MSE uses all validation images and pixels without clipping reconstructions.
Clipping is used only for display. The all-784-component numerical check
uses the first 100 training images; its MSE is about 7.33e-31.

Selected final validation accuracy:
    Raw, 784 features: 84.61%
    PCA 70%, 9 features: 75.46%
    PCA 90%, 84 features: 83.38%
    PCA 95%, 187 features: 84.19%
All selected configurations use learning rate 0.2 and regularization 0.

SOURCES AND EXTERNAL ASSISTANCE
The CS464 Homework 2 handout defines the required protocol.
Fashion-MNIST source: https://github.com/zalandoresearch/fashion-mnist
OpenAI Codex helped with step-by-step explanations, code examples,
debugging, checks, and preparation of the English notebook and LaTeX report.
Results were calculated from the supplied data. Course rules about AI
assistance on Moodle still apply.

SUBMISSION CONTENTS
The ZIP contains the notebook, PDF, LaTeX source, README, requirements,
LaTeX exporter, and four report figure files, in one submission folder.
It does not contain the dataset, virtual environments, or model files.
