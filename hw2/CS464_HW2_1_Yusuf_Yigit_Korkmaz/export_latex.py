"""Build the LaTeX report with black text and colored plots."""

import argparse
import base64
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import mistune
import nbformat


ROOT = Path(__file__).resolve().parent
PARSER = mistune.create_markdown(renderer="ast", plugins=["math", "table", "url"])

PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=1.9cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx,booktabs,array,float}
\usepackage[hidelinks]{hyperref}
\urlstyle{same}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3.5pt}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.05}
\setlength{\emergencystretch}{2em}
\newsavebox{\resulttable}
\hypersetup{pdftitle={CS464 Homework 2},pdfauthor={Yusuf Yigit Korkmaz}}
\begin{document}
\begin{center}
{\Large\bfseries CS464 Introduction to Machine Learning}\par
{\large Fall 2026 -- Homework 2}\par
{\large PCA and Multinomial Logistic Regression}\par
\vspace{4pt}
Yusuf Yigit Korkmaz\par
Student ID: 22201749 \quad Section: 1
\end{center}

We use PCA to reduce the number of image features. Then we compare
softmax models with and without PCA. We write the methods with NumPy.
All results come from the supplied data.

"""


def escape(text):
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in text)


def render_inline(tokens):
    result = []
    for token in tokens:
        kind = token["type"]
        raw = token.get("raw", "")
        children = token.get("children", [])
        if kind == "text":
            result.append(escape(raw))
        elif kind == "inline_math":
            result.append("$" + raw + "$")
        elif kind == "codespan":
            result.append(r"\texttt{" + escape(raw) + "}")
        elif kind == "strong":
            result.append(r"\textbf{" + render_inline(children) + "}")
        elif kind == "emphasis":
            result.append(r"\emph{" + render_inline(children) + "}")
        elif kind == "link":
            url = token["attrs"]["url"]
            text = render_inline(children)
            if text == escape(url):
                result.append(r"\url{" + url + "}")
            else:
                result.append(r"\href{" + url + "}{" + text + "}")
        elif kind == "softbreak":
            result.append(" ")
        elif kind == "linebreak":
            result.append(r"\\" + "\n")
        else:
            raise ValueError(f"Unsupported inline Markdown token: {kind}")
    return "".join(result)


def render_table(token):
    header = token["children"][0]["children"]
    rows = token["children"][1]["children"]
    columns = "l" + "r" * (len(header) - 1)
    lines = [
        r"\begin{center}", r"\normalsize",
        r"\sbox{\resulttable}{%",
        r"\begin{tabular}{" + columns + "}", r"\toprule",
    ]
    headings = []
    for cell in header:
        words = render_inline(cell["children"]).split(" ")
        headings.append(r"\shortstack[l]{" + r"\\".join(words) + "}")
    lines.extend([" & ".join(headings) + r" \\", r"\midrule"])
    for row in rows:
        lines.append(" & ".join(render_inline(c["children"]) for c in row["children"]) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}%", "}",
        r"\ifdim\wd\resulttable>\linewidth",
        r"\resizebox{\dimexpr\linewidth-1pt\relax}{!}{\usebox{\resulttable}}",
        r"\else", r"\usebox{\resulttable}", r"\fi", r"\end{center}",
    ])
    return "\n".join(lines) + "\n\n"


def render_blocks(tokens):
    result = []
    for token in tokens:
        kind = token["type"]
        children = token.get("children", [])
        if kind == "blank_line":
            continue
        if kind == "heading":
            command = "section" if token["attrs"]["level"] <= 2 else "subsection"
            result.append("\\" + command + "*{" + render_inline(children) + "}\n\n")
        elif kind in ("paragraph", "block_text"):
            result.append(render_inline(children) + "\n\n")
        elif kind == "block_math":
            result.append("\\[\n" + token["raw"] + "\n\\]\n\n")
        elif kind == "table":
            result.append(render_table(token))
        elif kind == "list":
            environment = "enumerate" if token.get("attrs", {}).get("ordered") else "itemize"
            result.append("\\begin{" + environment + "}\n")
            for item in children:
                result.append(r"\item " + render_blocks(item["children"]))
            result.append("\\end{" + environment + "}\n\n")
        else:
            raise ValueError(f"Unsupported block Markdown token: {kind}")
    return "".join(result)


def markdown_to_latex(source):
    return render_blocks(PARSER(source))



def output_text(cell):
    return "".join(output.text for output in cell.get("outputs", []) if output.output_type == "stream")


def measured_value(cells, cell_id, label):
    pattern = re.escape(label) + r"\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)"
    match = re.search(pattern, output_text(cells[cell_id]))
    if match is None:
        raise ValueError(f"Missing saved measurement: {label}")
    return float(match.group(1))


def scientific(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return "$" + mantissa + r"\times10^{" + str(int(exponent)) + "}$"


def saved_markdown(cell):
    if cell.cell_type == "markdown":
        return cell.source
    for output in cell.get("outputs", []):
        if "text/markdown" in output.get("data", {}):
            return output.data["text/markdown"]
    raise ValueError(f"No saved Markdown table in {cell.id}")


def table_rows(source):
    lines = [line for line in source.splitlines() if line.strip().startswith("|")]
    fields = [[value.strip() for value in line.strip().split("|")[1:-1]] for line in lines]
    return fields[0], fields[2:]


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    tokens = PARSER("\n".join(lines))
    return render_table(next(token for token in tokens if token["type"] == "table"))


def extract_figure(cells, cell_id, filename):
    outputs = [output for output in cells[cell_id].outputs if "image/png" in output.get("data", {})]
    if len(outputs) != 1:
        raise ValueError(f"Expected one saved figure in {cell_id}")
    folder = ROOT / "report_figures"
    folder.mkdir(exist_ok=True)
    (folder / filename).write_bytes(base64.b64decode(outputs[0].data["image/png"]))


def figure(filename, caption, height="0.25"):
    caption_latex = render_inline(PARSER(caption)[0]["children"])
    return (
        "\\begin{figure}[H]\n\\centering\n"
        "\\includegraphics[width=\\linewidth,height=" + height
        + "\\textheight,keepaspectratio]{report_figures/" + filename + "}\n"
        "\\caption{" + caption_latex + "}\n\\end{figure}\n\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true", help="Write LaTeX and figures without compiling.")
    args = parser.parse_args()
    notebook = nbformat.read(ROOT / "solution.ipynb", as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code" and (cell.execution_count is None or any(o.output_type == "error" for o in cell.outputs)):
            raise ValueError("Save a fully executed notebook without errors before exporting.")
    cells = {cell.id: cell for cell in notebook.cells}
    assets = [
        ("hw2-variance-comparison", "variance_comparison.png"),
        ("c08c21c6", "principal_directions.png"),
        ("5669bfcc", "reconstruction.png"),
        ("hw2-learning-comparison", "learning_comparison.png"),
    ]
    for cell_id, filename in assets:
        extract_figure(cells, cell_id, filename)

    mean_error = measured_value(cells, "c640d08b", "Largest absolute training mean after centering:")
    covariance_error = float(output_text(cells["be616b7e"]).strip().splitlines()[-1])
    orthogonality = measured_value(cells, "c1dd0c24", "Largest orthogonality error:")
    reconstruction = measured_value(cells, "28415c6c", "Reconstruction MSE with all 784 components:")
    minimum = measured_value(cells, "ce082a88", "Minimum eigenvalue before correction:")
    tolerance = measured_value(cells, "ce082a88", "Negative eigenvalue tolerance:")
    weight_error = measured_value(cells, "ef098b56", "W maximum absolute error:")
    bias_error = measured_value(cells, "ef098b56", "b maximum absolute error:")
    weight_relative = measured_value(cells, "ef098b56", "W relative error:")
    bias_relative = measured_value(cells, "ef098b56", "b relative error:")
    row_error = measured_value(cells, "3ddb75a5", "Largest probability row-sum error:")
    initial_loss = measured_value(cells, "202f3d35", "Initial cross-entropy:")
    large_loss = measured_value(cells, "hw2-large-logit-ce", "Large-logit cross-entropy:")
    if "All probabilities are finite: True" not in output_text(cells["3ddb75a5"]):
        raise ValueError("The saved probability stability check did not pass.")
    if "Cross-entropy is finite: True" not in output_text(cells["hw2-large-logit-ce"]):
        raise ValueError("The saved cross-entropy stability check did not pass.")

    parts = [PREAMBLE]
    add = lambda text: parts.append(markdown_to_latex(text))
    page = lambda: parts.append("\\clearpage\n")

    add(r"""
## Q1.1 - PCA implementation and checks

We use the supplied NPZ files: 50,000 training, 10,000 validation, and 10,000 test images. We keep the given splits and order. Each image is flattened to 784 features and divided by 255. We subtract the training mean from all sets. Only training images are used to fit PCA; labels are not used. We do not whiten or rescale PCA coordinates.

For $n=50000$, we calculate the covariance, projection, and reconstruction as

$$X_c=X-\mu,\qquad S=\frac{X_c^\top X_c}{n-1},\qquad Z_k=(X-\mu)V_k,\qquad \hat X=Z_kV_k^\top+\mu.$$

The mean has shape `(784,)`. Both $S$ and the full basis $V$ have shape `(784, 784)`. For $m$ images, $Z_k$ has shape `(m, k)`. We use `np.linalg.eigh` and sort eigenvalues from largest to smallest, with their matching eigenvector columns.

We allow a small negative eigenvalue only within this rounding tolerance:

$$\tau=10^{-12}\max(1,\max_i|\lambda_i|).$$

Values in $[-\tau,0)$ are set to zero. A value below $-\tau$ stops the code so that its cause can be checked.
""")
    add("The smallest eigenvalue is " + scientific(minimum) + ". The tolerance is " + scientific(tolerance) + ". All eigenvalues are positive, so no correction is needed.")
    parts.append(table(["Numerical check", "Measured error"], [
        ["Largest absolute training mean after centering", scientific(mean_error)],
        [r"Covariance symmetry: $\max\lvert S-S^\top\rvert$", scientific(covariance_error)],
        [r"Basis orthogonality: $\max\lvert V^\top V-I\rvert$", scientific(orthogonality)],
        ["All-784-component reconstruction MSE", scientific(reconstruction)],
    ]))
    add("The reconstruction check uses the first 100 training images and all 784 components. MSE compares unclipped results with the original scaled images. The small errors support the implementation.")
    page()

    add(r"""
## Q1.2 - Explained variance and principal directions

Each component has explained variance ratio $r_i=\lambda_i/\sum_j\lambda_j$. The first $k$ components keep $c_k=\sum_{i=1}^k r_i$. We choose the smallest $k$ reaching each target with `np.searchsorted`. We add 1 to its index because indexing starts at zero.
""")
    headers, rows = table_rows(saved_markdown(cells["hw2-threshold-results"]))
    parts.append(table(headers, rows))
    parts.append(figure("variance_comparison.png", "Left: explained variance of the first 30 components. Right: cumulative variance for all 784 components. Markers show the three selected dimensions.", "0.22"))
    add("The first two components explain about 29.03% and 17.79%. Later components add less variance, so the cumulative curve becomes flatter.")
    parts.append(figure("principal_directions.png", "The first 10 principal directions as 28 by 28 images, using the same signed color scale. Red is positive, blue is negative, and white is near zero.", "0.27"))
    add(r"Early directions show broad central areas and outer edges. Later directions show smaller differences between side, body, and lower areas. These patterns suggest changes in shape and brightness. The sign is arbitrary: using $-v$ and reversing its coordinate leaves the reconstruction unchanged.")
    page()

    add("## Q1.3 - Image reconstruction\n\nWe select the first test image of each class in the supplied order. The reconstruction dimensions here are 10, 50, 100, and 200, not the variance-threshold dimensions used in Q2.")
    parts.append(figure("reconstruction.png", "Original images and PCA reconstructions, with one row per class. Values are clipped to [0, 1] only for display. All panels use the same grayscale range.", "0.55"))
    add("MSE is averaged over all 10,000 validation images and all 784 pixels. The reference is the original scaled data. Reconstructed values are not clipped for this calculation.")
    headers, rows = table_rows(saved_markdown(cells["6a7d795d"]))
    parts.append(table(headers, rows))
    reconstruction_tokens = PARSER(cells["6a7d795d"].source)
    table_position = next(i for i, token in enumerate(reconstruction_tokens) if token["type"] == "table")
    parts.append(render_blocks(reconstruction_tokens[table_position + 1:]))
    page()

    add(r"""
## Q2.1 - Softmax objective and gradients

For $B$ images and $d$ features, $X$, $W$, and $b$ have shapes `(B, d)`, `(d, 10)`, and `(10,)`. The logits are $A=XW+b$. Softmax gives $p_{i,c}=\exp(a_{i,c})/\sum_j\exp(a_{i,j})$. Let $t_{i,c}$ be 1 for the true class $y_i$ and 0 otherwise.

For one image,

$$L_i=-\log p_{i,y_i}=-a_{i,y_i}+\log\left(\sum_j\exp(a_{i,j})\right).$$

The first term has derivative $-t_{i,c}$. The second gives

$$\frac{\partial}{\partial a_{i,c}}\log\left(\sum_j\exp(a_{i,j})\right)=\frac{\exp(a_{i,c})}{\sum_j\exp(a_{i,j})}=p_{i,c}.$$

Thus $\partial L_i/\partial a_{i,c}=p_{i,c}-t_{i,c}$. Since $\partial a_{i,c}/\partial W_{r,c}=x_{i,r}$ and $\partial a_{i,c}/\partial b_c=1$, the chain rule gives

$$\frac{\partial L_i}{\partial W_{r,c}}=x_{i,r}(p_{i,c}-t_{i,c}),\qquad \frac{\partial L_i}{\partial b_c}=p_{i,c}-t_{i,c}.$$

We minimize the scalar objective

$$J=-\frac{1}{B}\sum_i\log p_{i,y_i}+\frac{\lambda}{2}\|W\|_F^2.$$

The penalty derivative is $\lambda W$. Biases are not penalized. Averaging the image gradients gives

$$\nabla_W J=\frac{X^\top(P-T)}{B}+\lambda W,\qquad \nabla_b J=\frac{1}{B}\sum_i(P_i-T_i).$$

These gradients have shapes `(d, 10)` and `(10,)`. They describe changes in the loss; they are not loss values. We divide by the actual $B$, including the final batch of 80 images.

Gradient descent updates the parameters as

$$W\leftarrow(1-\eta\lambda)W-\frac{\eta}{B}X^\top(P-T),\qquad b\leftarrow b-\frac{\eta}{B}\sum_i(P_i-T_i).$$

The extra penalty term pulls weights toward zero. Without the penalty, minimizing mean cross-entropy is the same as maximizing mean log-likelihood. Using a sum instead of a mean changes the gradient scale. With regularization, the matching maximization objective is mean log-likelihood minus the weight penalty.
""")

    add(r"""
## Q2.2 - Implementation and numerical checks

We subtract each row's largest logit before taking exponentials. This keeps softmax probabilities unchanged and avoids overflow. For $s_{i,c}=a_{i,c}-\max_j a_{i,j}$, cross-entropy is calculated directly from logits:

$$L_i=\log\left(\sum_c\exp(s_{i,c})\right)-s_{i,y_i}.$$

This avoids taking the log of a probability that may round to zero. The implementation includes the forward pass, loss, separate weight and bias gradients, and mini-batch parameter updates.

For gradient checking, we use 6 synthetic examples, 4 features, and 3 classes, with seed 42. Initial weights and biases are nonzero, and $\lambda=0.1$. Every parameter is checked by central differences and then restored:

$$g_{\rm num}=\frac{J(\theta+\epsilon)-J(\theta-\epsilon)}{2\epsilon},\qquad\epsilon=10^{-5}.$$
""")
    parts.append(table(["Parameter", "Max. absolute error", "Relative error"], [
        ["Weights", scientific(weight_error), scientific(weight_relative)],
        ["Biases", scientific(bias_error), scientific(bias_relative)],
    ]))
    parts.append(table(["Stability check", "Measured result"], [
        ["Largest probability row-sum error", scientific(row_error)],
        ["Large-logit probabilities are finite", "Yes"],
        ["Cross-entropy for ten zero logits", f"{initial_loss:.6f}"],
        ["Cross-entropy for logits [1000, -1000], true class 1", f"{large_loss:.1f}"],
    ]))
    add("The small gradient errors support the formulas and code. Large-logit tests give finite values even when a true-class probability rounds to zero.")
    add("## Q2.3 - Training experiments\n\nWe train all four combinations of learning rate 0.05 or 0.2 and regularization 0 or 0.0001 for each representation. All 16 runs start from zero weights and biases and use 20 epochs, batch size 256, and seed 42. Each run resets the generator, so all runs use the same epoch shuffles. The last batch of 80 images is included. PCA stays fixed. We use no early stopping, schedules, augmentation, or extra tuning.")
    add("The table shows epoch 20 results. Cross-entropy excludes the weight penalty and is measured over each full set after the epoch. Validation data is not used for training.")
    headers, rows = table_rows(saved_markdown(cells["hw2-all-run-table"]))
    parts.append(table(headers, rows))

    add("### Selected models and learning curves\n\nFor each representation, we select the highest epoch 20 validation accuracy. Ties use lower validation cross-entropy, then lower learning rate, then lower regularization. We do not choose an earlier epoch or retrain on validation data. No classification test scores are calculated.")
    parts.append(figure("learning_comparison.png", "Training cross-entropy, validation cross-entropy, and validation accuracy for the selected runs. Each color and line style shows one representation. All selected runs use learning rate 0.2 and regularization 0.", "0.24"))
    headers, rows = table_rows(saved_markdown(cells["hw2-selected-run-table"]))
    keep = [0, 1, 4, 5, 6, 7]
    parts.append(table([headers[i] for i in keep], [[row[i] for i in keep] for row in rows]))
    add("### Late-epoch behavior")
    late_headers, late_rows = table_rows(saved_markdown(cells["hw2-late-epoch-summary"]))
    parts.append(table(["Representation", "Val. CE range", "Accuracy range (pp)", "Net change (pp)"], late_rows))
    add("Ranges are the largest minus the smallest value in epochs 16-20. Accuracy change is epoch 20 minus epoch 16. Accuracy values are in percentage points (pp).")
    add(cells["hw2-q23-discussion"].source)
    add(cells["hw2-conclusion"].source.replace("### Final conclusion", "### Conclusion", 1))
    add(cells["hw2-sources-assistance"].source)
    parts.append("\\end{document}\n")
    tex = ROOT / "report.tex"
    tex.write_text("".join(parts), encoding="utf-8")
    print(f"Compact LaTeX source written: {tex.name}")
    if args.source_only:
        return
    engine = shutil.which("tectonic")
    if engine is None:
        raise RuntimeError("Tectonic is needed to build the PDF. The source and figures are ready.")
    with tempfile.TemporaryDirectory(prefix="cs464-hw2-latex-") as build:
        subprocess.run([engine, "--keep-logs", "--outdir", build, str(tex)], cwd=ROOT, check=True)
        shutil.copy2(Path(build) / "report.pdf", ROOT / "report.pdf")
        print("PDF written: report.pdf")


if __name__ == "__main__":
    main()
