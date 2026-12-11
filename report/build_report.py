"""Builds Project_Report_Group7.pdf (APA 7 professional-paper style).

Run from the repository root after executing Project_Notebook_Group7.ipynb, which writes the
figures to report/figures/ and the result tables to report/tables/:

    python report/build_report.py

Needs reportlab and Pillow (pip install reportlab pillow).
"""
import csv
import io
import os

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Project_Report_Group7.pdf")
FIGDIR = os.path.join(HERE, "figures")
TABDIR = os.path.join(HERE, "tables")
ASSETS = os.path.join(HERE, "assets")
TITLE = "Classifying Indian Ethnic Garments with Classical and Deep Learning Models"
RUNNING_HEAD = "CLASSIFYING INDIAN ETHNIC GARMENTS"
GH = "https://github.com/piyush-usd/group7-course6-final-project"
DRIVE = "https://drive.google.com/drive/folders/1er2kqfBjKf1Oy9YVS_5LL3FDvlqDhMeS"

F, FB, FI = "Times-Roman", "Times-Bold", "Times-Italic"
body = ParagraphStyle("body", fontName=F, fontSize=12, leading=24, firstLineIndent=0.5 * inch, alignment=TA_LEFT)
noindent = ParagraphStyle("noindent", parent=body, firstLineIndent=0)
center = ParagraphStyle("center", parent=noindent, alignment=TA_CENTER)
h1 = ParagraphStyle("h1", parent=center, fontName=FB, spaceBefore=12, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=noindent, fontName=FB, spaceBefore=12, keepWithNext=1)
ref = ParagraphStyle("ref", parent=noindent, firstLineIndent=-0.5 * inch, leftIndent=0.5 * inch)
lbl = ParagraphStyle("lbl", parent=noindent, fontName=FB, spaceBefore=10)
cap = ParagraphStyle("cap", parent=noindent, fontName=FI, spaceAfter=6)
note_st = ParagraphStyle("note", parent=noindent, fontSize=10, leading=14, spaceBefore=2)
cell = ParagraphStyle("cell", parent=noindent, fontSize=10, leading=12.5)
cellb = ParagraphStyle("cellb", parent=cell, fontName=FB)


def header(canvas, doc):
    canvas.saveState()
    canvas.setFont(F, 12)
    y = letter[1] - 0.5 * inch
    canvas.drawString(inch, y, RUNNING_HEAD)
    canvas.drawRightString(letter[0] - inch, y, str(canvas.getPageNumber()))
    canvas.restoreState()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mk_table(header_row, rows, widths, align_right_from=1):
    data = [[Paragraph(h, cellb) for h in header_row]] + [[Paragraph(str(c), cell) for c in r] for r in rows]
    t = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def apa_table(num, title, header_row, rows, widths, note=None):
    parts = [Paragraph(f"<b>Table {num}</b>", lbl), Paragraph(title, cap), mk_table(header_row, rows, widths)]
    if note:
        parts.append(Paragraph(f"<i>Note.</i> {note}", note_st))
    return KeepTogether(parts)


def apa_figure(num, title, filename, width_in=6.5, note=None, rows=None):
    """rows=(keep, total) crops a grid image to the given row indices (used for the tall Grad-CAM grid)."""
    path = os.path.join(FIGDIR, filename)
    src = path
    if rows:
        keep, total = rows
        im = PILImage.open(path).convert("RGB")
        step = im.height / total
        strips = [im.crop((0, round(i * step), im.width, round((i + 1) * step))) for i in keep]
        out = PILImage.new("RGB", (im.width, sum(s.height for s in strips)), "white")
        y = 0
        for s in strips:
            out.paste(s, (0, y))
            y += s.height
        src = io.BytesIO()
        out.save(src, format="JPEG", quality=88)
        src.seek(0)
    iw, ih = ImageReader(src).getSize()
    if hasattr(src, "seek"):
        src.seek(0)
    w = min(width_in, 6.5) * inch
    img = Image(src, width=w, height=w * ih / iw)
    img.hAlign = "LEFT"
    parts = [Paragraph(f"<b>Figure {num}</b>", lbl), Paragraph(title, cap), img]
    if note:
        parts.append(Paragraph(f"<i>Note.</i> {note}", note_st))
    return KeepTogether(parts)


def f3(v):
    return f"{float(v):.3f}"


# ---------------------------------------------------------------- data from the notebook
pipeline = read_csv(os.path.join(ASSETS, "pipeline_summary.csv"))
counts = {r["class_label"]: r for r in read_csv(os.path.join(ASSETS, "class_counts_by_split.csv"))}
dropped = {r["class_label"]: r for r in read_csv(os.path.join(ASSETS, "dropped_per_class.csv"))}
comparison = {r["Model"]: r for r in read_csv(os.path.join(TABDIR, "comparison.csv"))}
ci = {r[""]: r for r in read_csv(os.path.join(TABDIR, "bootstrap_ci.csv"))}
paired = read_csv(os.path.join(TABDIR, "paired_tests.csv"))
per_class = read_csv(os.path.join(TABDIR, "per_class_f1.csv"))
training = {r["model"]: r for r in read_csv(os.path.join(TABDIR, "training_summary.csv"))}
CLASSES = list(counts)
n_train = sum(int(counts[c]["train"]) for c in CLASSES)
weights = {c: n_train / (len(CLASSES) * int(counts[c]["train"])) for c in CLASSES}

story = []

# ---------------------------------------------------------------- title page
story.append(Spacer(1, 2.2 * inch))
story.append(Paragraph(f"<b>{TITLE}</b>", center))
story.append(Spacer(1, 24))
story.append(Paragraph("Amit Vishwakarma, Rajkumar T, and Piyush Vishwakarma", center))
story.append(Paragraph("Group 7, Shiley-Marcos School of Engineering, University of San Diego", center))
story.append(Paragraph("AAI-521: Applied Computer Vision for AI", center))
story.append(Paragraph("Professor Rajesh Soni", center))
story.append(Paragraph("December 11, 2026", center))
story.append(PageBreak())

# ---------------------------------------------------------------- abstract
story.append(Paragraph("<b>Abstract</b>", center))
story.append(Paragraph(
    "We classify product photographs of Indian ethnic wear into ten garment categories (blouse, dhoti pants, "
    "dupatta, gown, leggings and salwar, lehenga, palazzo, petticoat, saree, and kurta) using the IndoFashion "
    "dataset. Of 78,958 listed images, 75,342 could be downloaded and decoded; we then removed 7,201 training "
    "images that were perceptual-hash near-duplicates of validation or test images, leaving 58,757 training, "
    "4,680 validation, and 4,704 test images. A classical baseline, histogram-of-oriented-gradients and HSV "
    "colour-histogram features with a linear support vector machine, was compared with three convolutional "
    "neural networks trained with one shared training loop: a 1.2-million-parameter CNN trained from scratch, "
    "and ImageNet-pretrained ResNet-50 and EfficientNet-B0 fine-tuned in two stages. On the held-out test set, "
    "scored once, EfficientNet-B0 reached 0.874 accuracy, 0.877 macro-F1, and 0.952 top-2 accuracy, ahead of "
    "ResNet-50 (0.852 macro-F1), the small CNN (0.842), and the SVM (0.675). Its advantage over ResNet-50 is "
    "statistically clear (bootstrap 95% confidence interval for the macro-F1 gain, 0.016 to 0.033; McNemar "
    "<i>p</i> &lt; .001) with one sixth of the parameters. The largest error, gowns predicted as kurtas, is "
    "shared by every model, and error analysis with Grad-CAM points to ambiguous labels and multi-garment "
    "photographs, rather than model capacity, as the main limit on accuracy.", noindent))
story.append(Paragraph(
    "<i>Keywords:</i> garment classification, transfer learning, EfficientNet, HOG, Grad-CAM, IndoFashion",
    ParagraphStyle("kw", parent=body)))
story.append(PageBreak())

# ---------------------------------------------------------------- introduction
story.append(Paragraph(f"<b>{TITLE}</b>", center))
story.append(Paragraph(
    "Online stores that sell Indian ethnic wear list hundreds of thousands of products, and each one has to sit "
    "in the right category for search, filters, and recommendations to work. Categories are usually assigned by "
    "sellers, by hand, and the garments differ in ways that are easy to blur: a saree and a lehenga are both "
    "richly decorated and draped; a salwar, a palazzo, and a pair of dhoti pants are all loose trousers; a long "
    "kurta and a short gown are both fitted, patterned dresses. A model that names the garment from its "
    "product photograph can suggest categories at upload time and flag listings whose label looks wrong.", body))
story.append(Paragraph(
    "Two families of methods are available. Classical pipelines describe an image with hand-crafted features, "
    "such as histograms of oriented gradients for shape (Dalal &amp; Triggs, 2005) and colour histograms, and "
    "classify them with a support vector machine (Cortes &amp; Vapnik, 1995). Convolutional neural networks "
    "learn their features from the pixels, and transfer learning from ImageNet (Deng et al., 2009) lets deep "
    "architectures such as ResNet (He et al., 2016) and EfficientNet (Tan &amp; Le, 2019) adapt to a new domain "
    "with a modest amount of labelled data. The IndoFashion benchmark (Rajput &amp; Aneja, 2021) collected "
    "106,000 images of Indian ethnic clothes in 15 classes; its best baseline reached 88.43% accuracy.", body))
story.append(Paragraph(
    "This project asks three questions on the ten women's clothing classes of IndoFashion. How much do learned "
    "features gain over a classical pipeline? Under an identical training recipe, does a compact modern "
    "architecture beat a larger classic one? And which errors remain, and why? The work was split across three "
    "engineers: data collection, cleaning, exploratory analysis, and the classical baseline; the shared training "
    "loop, the from-scratch CNN, ResNet-50, and tuning; and EfficientNet-B0, evaluation, error analysis, and "
    f"explainability. All code is in the project repository ({GH}), the trained models and outputs are in a "
    "shared Google Drive folder, and the accompanying notebook (Project_Notebook_Group7.ipynb) reproduces every "
    "table and figure in this report.", body))

# ---------------------------------------------------------------- method
story.append(Paragraph("<b>Method</b>", h1))
story.append(Paragraph("<b>Dataset</b>", h2))
story.append(Paragraph(
    "IndoFashion provides official training, validation, and test splits as JSON-lines files that list an image "
    "URL and a label for each product, so the images have to be downloaded from the original e-commerce sites. "
    "We kept the ten women's garment classes and left out menswear and footwear. The validation and test splits "
    "list 500 images per class, which keeps them close to balanced; the training split is not balanced.", body))

story.append(Paragraph("<b>Data Collection and Cleaning</b>", h2))
story.append(Paragraph(
    "Every image was downloaded, fully decoded, and only then written to disk; anything that failed was logged "
    "with a reason. Table 1 shows the result. Of 78,958 records, 3,616 (4.6%) could not be used: 3,534 had no "
    "URL in the source files and only 82 downloads failed. The missing URLs fall on three classes, lehenga, "
    "palazzos, and petticoats, which is why those classes have 339 to 441 validation and test images instead of "
    "500 (Table 2).", body))
p = {r["split"]: r for r in pipeline}
tot = {k: sum(int(p[s][k]) for s in p) for k in ["records", "missing_url", "download_failed", "valid",
                                                 "dedup_removed", "final"]}
rows = [[s.capitalize() if s != "val" else "Validation", f"{int(p[s]['records']):,}", f"{int(p[s]['missing_url']):,}",
         f"{int(p[s]['download_failed']):,}", f"{int(p[s]['valid']):,}", f"{int(p[s]['dedup_removed']):,}",
         f"{int(p[s]['final']):,}"] for s in ["train", "val", "test"]]
rows.append(["Total"] + [f"{tot[k]:,}" for k in ["records", "missing_url", "download_failed", "valid",
                                                 "dedup_removed", "final"]])
story.append(apa_table(1, "Images per Split Through Collection and Cleaning",
                       ["Split", "Records", "Missing URL", "Download failed", "Valid", "Near-duplicates removed",
                        "Final"], rows, [0.95 * inch, 0.8 * inch, 0.85 * inch, 0.9 * inch, 0.8 * inch,
                                         1.2 * inch, 0.8 * inch],
                       note="Near-duplicates were removed from the training split only."))
story.append(Paragraph(
    "The same product photograph is often listed by several sellers, so identical or re-encoded copies can sit "
    "in both the training and test splits and inflate test scores. We computed a 64-bit perceptual hash (pHash; "
    "Buchner, 2013) for every image and removed any training image within a Hamming distance of 4 bits of a "
    "validation or test image. A banded index made the search exact without computing the full "
    "66,000 × 9,400 distance matrix. Only the training split changed, so the official validation and test sets "
    "remain comparable with the original benchmark. The check removed 7,201 training images (10.9%). Petticoats "
    "lost the most (30.2%) and gowns 19.1%; plain, single-colour petticoats photographed the same way hash almost "
    "identically, so some removals are look-alike products rather than true copies. That errs on the safe side: "
    "it can only make the test harder.", body))
rows = []
for c in CLASSES:
    removed = int(dropped[c]["dedup_removed_train"])
    before = int(counts[c]["train"]) + removed
    unusable = sum(int(dropped[c][s]) for s in ["train", "val", "test"])
    rows.append([c.replace("_", " "), f"{int(counts[c]['train']):,}", counts[c]["val"], counts[c]["test"],
                 f"{removed:,} ({100 * removed / before:.1f}%)", f"{unusable:,}", f"{weights[c]:.2f}"])
story.append(apa_table(2, "Final Images per Class and Split, With Cleaning Losses and Class Weights",
                       ["Class", "Train", "Validation", "Test", "Train near-duplicates removed",
                        "Unusable records", "Class weight"], rows,
                       [1.45 * inch, 0.65 * inch, 0.8 * inch, 0.5 * inch, 1.3 * inch, 0.9 * inch, 0.7 * inch],
                       note="Unusable records are summed over the three splits. Class weight is "
                            "<i>n</i> / (<i>k</i> · <i>n</i><sub>c</sub>) on the final training split."))

story.append(Paragraph("<b>Exploratory Analysis</b>", h2))
story.append(Paragraph(
    "Figure 1 shows two training images per class. Most are studio product shots on a white background, often "
    "worn by a model. The classes overlap in ways that matter later: dhoti pants and leggings-and-salwar photos "
    "can look almost the same, petticoats include folded unstitched fabric, and many photos show a whole outfit, "
    "such as a kurta with salwar and dupatta, under a single label. The training split is imbalanced 4.4 to 1, "
    "from 11,200 kurtas to 2,546 palazzos, while validation and test are close to balanced (Figure 2). That is "
    "why the loss uses class weights and why macro-averaged F1, which counts every class equally, is the "
    "headline metric. Figure 3 shows that 90% of the images are portrait, with a median width-to-height ratio of "
    "0.62 and a spike at 0.75, the 3:4 frame many stores use.", body))
story.append(apa_figure(1, "Two Training Images per Class", "sample_grid.jpg", 5.6))
story.append(apa_figure(2, "Images per Class in the Final Training, Validation, and Test Splits",
                        "class_distribution.png"))
story.append(apa_figure(3, "Distribution of Image Aspect Ratios", "aspect_ratio.png", 5.5,
                        note="Width divided by height for a random sample of 9,000 images; values above 2 are "
                             "drawn at 2."))

story.append(Paragraph("<b>Pre-Processing</b>", h2))
story.append(Paragraph(
    "Every image was resized once so its longest side is 256 pixels, which cuts storage and decoding time; all "
    "training reads these copies. Models take 224 × 224 inputs (128 × 128 for the SVM). Because the photographs "
    "are tall, stretching them to a square would distort the garment and centre-cropping would cut off hems and "
    "necklines, so each image is letterboxed instead: scaled to fit and padded with white, which matches the "
    "studio backgrounds. For the same reason there is no random cropping. Training augmentation is a horizontal "
    "flip and colour jitter (brightness, contrast, and saturation 0.2; hue 0.02), applied on the GPU; hue is "
    "barely changed because colour carries signal. The cross-entropy loss weights each class by "
    "<i>n</i> / (<i>k</i> · <i>n</i><sub>c</sub>), from 0.53 for kurtas to 2.31 for palazzos (Table 2), and "
    "inputs are normalised with the ImageNet channel means and standard deviations.", body))
story.append(Paragraph(
    "As an additional image-processing step we tested a contour crop: Canny edges (Canny, 1986), dilated, give "
    "the largest external contour, and the image is cropped to its bounding box with a 5% margin, or left whole "
    "if the contour covers less than 20% of the frame. Figure 4 shows why it was unlikely to help: sellers "
    "already frame the garment tightly, so the crop barely changes the image. It was evaluated as an ablation "
    "rather than adopted.", body))
story.append(apa_figure(4, "Training Images Before (Top) and After (Bottom) the Contour Crop", "contour_crop.jpg"))

story.append(Paragraph("<b>Classical Baseline</b>", h2))
story.append(Paragraph(
    "The baseline letterboxes each image to 128 × 128 and concatenates two descriptors: HOG on the grayscale "
    "image (9 orientations, 16-pixel cells, 2 × 2-cell blocks, L2-Hys normalisation; 1,764 values) and an "
    "8 × 8 × 8 HSV colour histogram (512 values). The features are standardised, reduced to 256 dimensions with "
    "PCA, and classified with a linear SVM. The regularisation constant <i>C</i> was chosen from {0.01, 0.1, 1} "
    "by five-fold stratified cross-validation on macro-F1 (Pedregosa et al., 2011). To keep feature extraction "
    "and cross-validation practical on a CPU, the SVM was fitted on 1,000 training images per class (10,000 "
    "in total) and scored on the full test set.", body))

story.append(Paragraph("<b>CNN Architectures</b>", h2))
story.append(Paragraph(
    "Table 3 summarises the three networks. The small CNN, designed for this project and trained from scratch, "
    "has four blocks of two 3 × 3 convolutions with batch normalisation and ReLU followed by max-pooling "
    "(32 to 256 channels), then global average pooling, dropout of 0.3, and a linear classifier. ResNet-50 "
    "(He et al., 2016) stacks residual bottleneck blocks whose skip connections make a 50-layer network "
    "trainable. EfficientNet-B0 (Tan &amp; Le, 2019) is built from mobile inverted-bottleneck blocks with "
    "depthwise convolutions and squeeze-and-excitation, scaled jointly in depth, width, and resolution. Both "
    "pretrained networks were loaded with ImageNet weights from the timm library (Wightman, 2019) and given a new "
    "ten-class head. All models were implemented in PyTorch (Paszke et al., 2019).", body))
story.append(apa_table(3, "Model Architectures Compared",
                       ["Model", "Parameters", "Initialisation", "Core structure"],
                       [["HOG + HSV + SVM", "—", "—", "Hand-crafted features, PCA (256), linear SVM"],
                        ["Small CNN", "1,175,786", "Random", "4 × [2 conv 3×3 + BN + ReLU, max-pool], GAP, dropout"],
                        ["ResNet-50", "23,528,522", "ImageNet-1k", "Residual bottleneck blocks (50 layers)"],
                        ["EfficientNet-B0", "4,020,358", "ImageNet-1k",
                         "MBConv blocks with depthwise conv and squeeze-and-excitation"]],
                       [1.35 * inch, 0.95 * inch, 1.0 * inch, 3.2 * inch]))

story.append(Paragraph("<b>Training Procedure</b>", h2))
story.append(Paragraph(
    "All CNNs were trained with one shared loop, so differences between them come from the architectures and "
    "not the recipe (Table 4). It uses AdamW (Loshchilov &amp; Hutter, 2019) with weight decay 1e-4 and a cosine "
    "learning-rate schedule, class-weighted cross-entropy with label smoothing of 0.1 (Szegedy et al., 2016), "
    "mixed-precision arithmetic on the GPU, and gradient clipping at norm 1.0. After every epoch the model is "
    "scored on the validation set; the epoch with the best validation macro-F1 is checkpointed, and training "
    "stops early after a set number of epochs without improvement. The pretrained networks were fine-tuned in two "
    "stages. Stage 1 freezes the backbone and trains only the new head, so its random initial gradients do not "
    "disturb the pretrained features; stage 2 unfreezes all layers with a lower learning rate for the backbone "
    "than for the head. The small CNN and ResNet-50 were trained on a local NVIDIA GeForce RTX GPU and "
    "EfficientNet-B0 on an NVIDIA T4 in Google Colab, all with a fixed random seed of 42.", body))
story.append(apa_table(4, "Training Configuration",
                       ["Run", "Max epochs", "Head LR", "Backbone LR", "Patience"],
                       [["Small CNN", "20", "1e-3", "1e-3 (all layers)", "5"],
                        ["ResNet-50, stage 1", "3", "1e-3", "Frozen", "3"],
                        ["ResNet-50, stage 2", "12", "3e-4", "3e-5", "4"],
                        ["EfficientNet-B0, stage 1", "2", "1e-3", "Frozen", "2"],
                        ["EfficientNet-B0, stage 2", "10", "3e-4", "1e-4", "4"]],
                       [2.0 * inch, 1.0 * inch, 0.9 * inch, 1.5 * inch, 0.9 * inch],
                       note="All runs: batch size 64, AdamW with weight decay 1e-4, cosine schedule, label "
                            "smoothing 0.1, class-weighted loss, early stopping on validation macro-F1."))

story.append(Paragraph("<b>Hyperparameter Tuning and Ablation</b>", h2))
story.append(Paragraph(
    "Tuning used ResNet-50 and the validation set only. A grid crossed three head learning rates (3e-4, 1e-4, "
    "3e-5, with the backbone at one tenth) with two augmentation strengths (light: colour jitter 0.1; standard: "
    "0.2), five epochs each (Table 5). Learning rate dominated: within the five-epoch budget, 3e-4 beat 1e-4 by "
    "six points of macro-F1 and 3e-5 by twenty, so 3e-4 became the stage-2 head learning rate for both "
    "pretrained models. Augmentation strength made at most a 0.6-point difference, too small to act on with one "
    "run each, so the standard jitter was kept. The contour-crop ablation trained the full two-stage ResNet-50 "
    "once on cropped and once on uncropped images. Cropping lowered validation macro-F1 from 0.851 to 0.839, so "
    "it was left out of the final pipeline.", body))
grid = {(float(r["lr"]), r["augmentation"]): float(r["best_val_macro_f1"])
        for r in read_csv(os.path.join(TABDIR, "tuning_log.csv"))}
ablation = {("crop" if "Crop)" in r["variant"] and "No" not in r["variant"] else "none"): float(r["best_val_macro_f1"])
            for r in read_csv(os.path.join(TABDIR, "contour_crop_ablation.csv"))}
rows = [[f"{lr:.0e}", f"{grid[(lr, 'light')]:.3f}", f"{grid[(lr, 'standard')]:.3f}"] for lr in (3e-4, 1e-4, 3e-5)]
rows += [["Contour crop off (full run)", "", f"{ablation['none']:.3f}"],
         ["Contour crop on (full run)", "", f"{ablation['crop']:.3f}"]]
story.append(apa_table(5, "ResNet-50 Validation Macro-F1 for the Tuning Grid and the Contour-Crop Ablation",
                       ["Head learning rate / variant", "Light augmentation", "Standard augmentation"], rows,
                       [2.6 * inch, 1.7 * inch, 1.9 * inch],
                       note="Grid runs lasted five epochs; the ablation rows are complete two-stage runs with "
                            "standard augmentation."))

story.append(Paragraph("<b>Evaluation Protocol</b>", h2))
story.append(Paragraph(
    "The test set was scored once, after every modelling choice was frozen, by loading each model's best "
    "checkpoint in a single Colab session. We report accuracy; macro-F1, the unweighted mean of per-class F1 "
    "scores and the headline metric; top-2 accuracy, the share of images whose true class is among the two "
    "highest-scoring classes, which matters for a category-suggestion tool; parameter count; and inference time "
    "per image at batch size 1 on the same T4 GPU after warm-up. Sampling uncertainty was estimated with 2,000 "
    "bootstrap resamples of the 4,704 test images (Efron &amp; Tibshirani, 1993), both for each model's "
    "macro-F1 and for paired differences between models, and McNemar's test (McNemar, 1947) compared the "
    "accuracies of each pair on the same images. Errors were studied through row-normalised confusion matrices, "
    "the most confident mistakes, and Grad-CAM heatmaps (Selvaraju et al., 2017).", body))

# ---------------------------------------------------------------- results
story.append(Paragraph("<b>Results</b>", h1))
story.append(Paragraph("<b>Training Behaviour</b>", h2))
eff, res, sm = training["EfficientNet-B0"], training["ResNet-50"], training["Small CNN"]
story.append(Paragraph(
    "Figure 5 traces validation macro-F1 through training. EfficientNet-B0 jumped from 0.648 to 0.846 in the "
    "first epoch after its backbone was unfrozen and peaked at "
    f"{float(eff['best val macro-F1']):.3f} in stage-2 epoch {eff['best epoch (final stage)']}, after "
    f"{float(eff['train time (min)']):.0f} minutes of training in total. ResNet-50 climbed more slowly to "
    f"{float(res['best val macro-F1']):.3f} (stage-2 epoch {res['best epoch (final stage)']} of 12). The small "
    f"CNN was still improving when its 20-epoch limit stopped it at {float(sm['best val macro-F1']):.3f}, so it "
    "was undertrained rather than overfit. EfficientNet-B0's validation loss was lowest at stage-2 epoch 4 while "
    "its training loss kept falling, a sign of mild overfitting; validation macro-F1 still rose until epoch 7, "
    "and because early stopping tracks macro-F1 rather than loss, the later and better checkpoint was kept.", body))
story.append(apa_figure(5, "Validation Macro-F1 by Epoch and EfficientNet-B0 Loss Curves", "learning_curves.png",
                        note="Left: stage 1 and stage 2 are joined; dotted lines mark the switch and rings mark "
                             "the saved checkpoints. Right: training loss includes augmentation and label "
                             "smoothing, so only its trend is comparable with validation loss."))

story.append(Paragraph("<b>Test-Set Performance</b>", h2))
story.append(Paragraph(
    "Table 6 and Figure 6 report the single test run. EfficientNet-B0 is the best model on every quality metric: "
    "0.874 accuracy, 0.877 macro-F1, and 0.952 top-2 accuracy. It beats ResNet-50 with one sixth of the "
    "parameters and the shortest logged training time, and every CNN beats the SVM by 17 to 20 points of "
    "macro-F1. Test scores are within 0.002 of the validation scores for all three CNNs, so tuning on the "
    "validation set did not overfit it. One result runs against intuition: EfficientNet-B0 is the slowest model "
    "at batch size 1 (8.4 ms against 6.8 ms for ResNet-50). Its depthwise convolutions need few arithmetic "
    "operations but execute as many small, memory-bound GPU kernels, so its advantage is size rather than "
    "single-image latency; every CNN still processes more than 100 images per second.", body))
rows = []
for name in ["SVM (HOG + HSV)", "Small CNN", "ResNet-50", "EfficientNet-B0"]:
    c = comparison[name]
    has = bool(c["Params (M)"])
    band = f"[{float(ci[name]['95% CI low']):.3f}, {float(ci[name]['95% CI high']):.3f}]" if name in ci else "—"
    rows.append([name, f"{float(c['Params (M)']):.2f}" if has else "—",
                 f"{float(c['Train time (min)']):.1f}" if has else "—",
                 f"{float(c['Inference (ms/img)']):.2f}" if has else "—",
                 f3(c["Accuracy"]), f3(c["Macro-F1"]), band, f3(c["Top-2 acc"])])
story.append(apa_table(6, f"Test-Set Performance of All Models (N = 4,704)",
                       ["Model", "Params (M)", "Train time (min)", "Inference (ms/img)", "Accuracy", "Macro-F1",
                        "Macro-F1 95% CI", "Top-2 accuracy"], rows,
                       [1.15 * inch, 0.6 * inch, 0.6 * inch, 0.75 * inch, 0.7 * inch, 0.72 * inch, 1.12 * inch,
                        0.76 * inch],
                       note="Confidence intervals are percentile bootstrap intervals (2,000 resamples). Training "
                            "times come from each run's own log on different GPUs (GeForce RTX for the small CNN "
                            "and ResNet-50, T4 for EfficientNet-B0) and are only roughly comparable; inference "
                            "times were measured together on one T4 GPU. The SVM was fitted on a "
                            "10,000-image subset on a CPU."))
story.append(apa_figure(6, "Test Accuracy and Macro-F1 by Model", "metric_bars.png", 5.6))

story.append(Paragraph("<b>Statistical Comparison</b>", h2))
pe = {r["comparison"]: r for r in paired}
er = pe["EfficientNet-B0 vs ResNet-50"]
rs = pe["ResNet-50 vs Small CNN"]
story.append(Paragraph(
    "EfficientNet-B0's bootstrap interval does not overlap those of the other two networks (Table 6). Its paired "
    f"macro-F1 gain over ResNet-50 is +{float(er['macro-F1 gain']):.3f}, 95% CI {er['95% CI']} (Table 7), and "
    f"McNemar's test agrees: it alone is right on {er['only first right']} test images and ResNet-50 alone on "
    f"{er['only second right']} (<i>p</i> &lt; .001). ResNet-50's edge over the small CNN is much thinner, "
    f"+{float(rs['macro-F1 gain']):.3f} with an interval that nearly touches zero (<i>p</i> = .03). "
    "EfficientNet-B0 is therefore clearly the best model, while the gap between the other two networks is "
    "small.", body))
rows = [[r["comparison"], f"+{float(r['macro-F1 gain']):.3f}", r["95% CI"], r["only first right"],
         r["only second right"], r["McNemar p"].replace("e-0", "e-")] for r in paired]
story.append(apa_table(7, "Paired Comparisons of the CNNs on the Test Set",
                       ["Comparison", "Macro-F1 gain", "95% CI", "Only first correct", "Only second correct",
                        "McNemar <i>p</i>"], rows,
                       [2.05 * inch, 0.75 * inch, 1.15 * inch, 0.8 * inch, 0.85 * inch, 0.8 * inch],
                       note="Gains and intervals come from paired bootstrap resamples; McNemar's test uses the "
                            "images on which exactly one of the two models is correct."))

story.append(Paragraph("<b>Per-Class Results</b>", h2))
story.append(Paragraph(
    "All four models rank the classes in nearly the same order (Table 8), which suggests that the difficulty "
    "lies in the data rather than in one architecture. Blouses are easy (F1 0.979 for EfficientNet-B0), and "
    "lehenga, petticoats, saree, and palazzos all exceed 0.91. Gowns (0.718) and kurtas (0.767) remain the "
    "hardest classes for every network, and gowns are also the SVM's weakest class (0.513). EfficientNet-B0 "
    "gains most over ResNet-50 on leggings and salwars (+0.048), then about 0.03 each on lehenga, palazzos, and "
    "dhoti pants.", body))
rows = [[r[""]] + [f3(r[m]) for m in ["SVM (HOG + HSV)", "Small CNN", "ResNet-50", "EfficientNet-B0"]]
        for r in per_class]
rows[-1][0] = "Macro average"
story.append(apa_table(8, "Test F1 Score per Class",
                       ["Class", "SVM", "Small CNN", "ResNet-50", "EfficientNet-B0"], rows,
                       [2.0 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch, 1.3 * inch]))

story.append(Paragraph("<b>Error Analysis</b>", h2))
story.append(Paragraph(
    "The largest error is the same for every network: gowns predicted as kurtas, 19% to 24% of all gowns "
    "(115 of 500 for EfficientNet-B0; Figure 7), with a smaller flow in the other direction. The second family of errors involves trousers: leggings and salwars predicted as palazzos, "
    "and dhoti pants predicted as leggings and salwars. Compared with ResNet-50, EfficientNet-B0 cuts the "
    "leggings-to-palazzos errors from 64 to 38 and the kurta-to-gown errors from 64 to 37, but not the "
    "gown-to-kurta errors (96 against 115).", body))
story.append(apa_figure(7, "Row-Normalised Test Confusion Matrix for EfficientNet-B0",
                        "confusion_matrix_efficientnet_b0.png", 4.6,
                        note="Each row shows where the test images of one true class went; cells below 0.01 are "
                             "left blank. The matrices for the other networks are in the notebook."))
story.append(Paragraph(
    "Figure 8 shows EfficientNet-B0's 16 most confident mistakes, and most of them are not clear model failures. "
    "Several photographs contain more than one garment, such as a salwar suit with a dupatta labelled as a "
    "dupatta, or a kurta over sharara-style trousers labelled as dhoti pants. Both images labelled saree show "
    "saree shapewear, which resembles a petticoat, and several gowns are lehenga sets or knee-length kurtas. For "
    "these, the prediction is defensible and the label is the problem.", body))
story.append(apa_figure(8, "EfficientNet-B0's Most Confident Mistakes on the Test Set",
                        "misclassified_efficientnet_b0.jpg", 5.6,
                        note="Each title gives the dataset label, the prediction, and the model's confidence."))
story.append(Paragraph(
    "Grad-CAM heatmaps (Figure 9) show where each network looked. For correct predictions EfficientNet-B0 "
    "usually focuses on the garment itself, such as the drape and pleats of a saree, while ResNet-50 often fixes "
    "on the face and shoulders, a shortcut that works for blouses but carries little information about the "
    "garment below. The maps also explain errors: for dhoti pants predicted as leggings and salwars, all three "
    "networks focus on gathered trouser legs that do resemble salwars. EfficientNet-B0's maps are coarse (a "
    "7 × 7 grid) and can spill onto the background, as for the correctly classified blouse, so a correct answer "
    "is not always reached for the right reason.", body))
story.append(apa_figure(9, "Grad-CAM Heatmaps for Four Test Images", "gradcam_grid.jpg", 5.0,
                        rows=([0, 2, 5, 6], 8),
                        note="Columns: input image, then the small CNN, ResNet-50, and EfficientNet-B0. Titles "
                             "give each model's prediction and probability; green is correct, red is wrong. The "
                             "full eight-image grid is in the notebook."))

# ---------------------------------------------------------------- discussion
story.append(Paragraph("<b>Discussion</b>", h1))
story.append(Paragraph(
    "Three findings stand out. First, learned features beat hand-crafted ones by a wide margin: even a "
    "1.2-million-parameter network trained from scratch outscored the HOG and colour-histogram SVM by 17 points "
    "of macro-F1. Shape and colour statistics cannot separate a long patterned kurta from a gown, or a salwar "
    "from dhoti pants, while convolutional features can capture drape, length, and texture together. Second, "
    "under an identical recipe the compact modern architecture won. EfficientNet-B0 beat ResNet-50 by 2.5 points "
    "of macro-F1 with one sixth of the parameters and less logged training time, and the gain is well outside sampling "
    "noise. Its compound scaling and squeeze-and-excitation blocks appear to suit a task where fine texture and "
    "overall silhouette both matter. The price is latency at batch size 1 on a GPU, which matters for "
    "single-image serving but not for batch catalogue processing.", body))
story.append(Paragraph(
    "Third, the remaining errors are concentrated and largely explained by the data. Every model, including the "
    "SVM, struggles with the same two classes, and the most confident mistakes are mostly multi-garment "
    "photographs or debatable labels. A kurta and a gown differ in length, flare, and how a seller chooses to "
    "list the product, and sellers do not apply that distinction consistently. Label noise and outfits that "
    "contain several garments, rather than model capacity, look like the main ceiling on accuracy. Our "
    "EfficientNet-B0 result of 87.4% accuracy is in the same range as the 88.43% the IndoFashion authors report "
    "for all 15 classes (Rajput &amp; Aneja, 2021), although the two are not directly comparable: we used ten "
    "classes and a deduplicated training split, which removes an easy source of inflated scores. The cleaning "
    "steps were worth their cost. Without near-duplicate removal, one training image in nine would have had a "
    "copy in the validation or test split, and the letterbox resize kept garment shapes intact where a simpler "
    "stretch or crop would not.", body))

story.append(Paragraph("<b>Limitations</b>", h2))
story.append(Paragraph(
    "Several limitations bound these results. No labels were corrected, so label noise affects both training and "
    "the test score, and the gown and kurta boundary in particular is blurred. Each model was trained once with "
    "one seed; the bootstrap intervals cover test-set sampling but not run-to-run variation. Training times come "
    "from different GPUs and are only roughly comparable. The small CNN reached its epoch limit while "
    "still improving, so its score is a lower bound. The SVM was fitted on a 10,000-image subset, which may "
    "understate the classical approach slightly. Finally, the study covers only ten women's clothing classes; "
    "menswear and footwear were out of scope.", body))

story.append(Paragraph("<b>Conclusion and Future Work</b>", h1))
story.append(Paragraph(
    "We classified ten categories of Indian ethnic garments from product photographs and compared a classical "
    "computer-vision pipeline with three convolutional networks on 4,704 held-out test images. Fine-tuned "
    "EfficientNet-B0 performed best, with 0.874 accuracy, 0.877 macro-F1, and 0.952 top-2 accuracy from 4.0 "
    "million parameters, against 0.675 macro-F1 for the HOG and colour-histogram SVM. Its high top-2 accuracy "
    "makes it practical as a category-suggestion tool today. Future work, in rough order of expected value: "
    "relabel the gown and kurta classes, or merge them into one long-dress class with a length attribute, and "
    "re-score; treat outfits as multi-label, since one photograph can show a kurta, a salwar, and a dupatta; train "
    "longer with stronger, garment-safe augmentation such as MixUp or CutMix and try larger backbones such as "
    "EfficientNet-B3, ConvNeXt, or a vision transformer; and add test-time augmentation, ensembling, and "
    "quantisation for deployment on CPUs or mobile devices. Repeating training with several seeds would also put "
    "error bars on the architecture comparison itself.", body))
story.append(PageBreak())

# ---------------------------------------------------------------- references
story.append(Paragraph("<b>References</b>", h1))
refs = [
    "Bradski, G. (2000). The OpenCV library. <i>Dr. Dobb's Journal of Software Tools</i>.",
    "Buchner, J. (2013). <i>ImageHash</i> [Computer software]. https://github.com/JohannesBuchner/imagehash",
    "Canny, J. (1986). A computational approach to edge detection. <i>IEEE Transactions on Pattern Analysis and "
    "Machine Intelligence, 8</i>(6), 679–698. https://doi.org/10.1109/TPAMI.1986.4767851",
    "Cortes, C., &amp; Vapnik, V. (1995). Support-vector networks. <i>Machine Learning, 20</i>(3), 273–297. "
    "https://doi.org/10.1007/BF00994018",
    "Dalal, N., &amp; Triggs, B. (2005). Histograms of oriented gradients for human detection. <i>2005 IEEE "
    "Computer Society Conference on Computer Vision and Pattern Recognition</i>, 886–893. "
    "https://doi.org/10.1109/CVPR.2005.177",
    "Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., &amp; Fei-Fei, L. (2009). ImageNet: A large-scale "
    "hierarchical image database. <i>2009 IEEE Conference on Computer Vision and Pattern Recognition</i>, "
    "248–255. https://doi.org/10.1109/CVPR.2009.5206848",
    "Efron, B., &amp; Tibshirani, R. J. (1993). <i>An introduction to the bootstrap</i>. Chapman &amp; Hall.",
    "Gildenblat, J., &amp; contributors. (2021). <i>PyTorch library for CAM methods</i> [Computer software]. "
    "https://github.com/jacobgil/pytorch-grad-cam",
    "He, K., Zhang, X., Ren, S., &amp; Sun, J. (2016). Deep residual learning for image recognition. <i>2016 IEEE "
    "Conference on Computer Vision and Pattern Recognition</i>, 770–778. https://doi.org/10.1109/CVPR.2016.90",
    "Loshchilov, I., &amp; Hutter, F. (2019). Decoupled weight decay regularization. <i>International "
    "Conference on Learning Representations</i>. https://arxiv.org/abs/1711.05101",
    "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or "
    "percentages. <i>Psychometrika, 12</i>(2), 153–157. https://doi.org/10.1007/BF02295996",
    "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, "
    "N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., "
    "Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning "
    "library. <i>Advances in Neural Information Processing Systems, 32</i>, 8024–8035.",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., "
    "Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., "
    "Perrot, M., &amp; Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine "
    "Learning Research, 12</i>, 2825–2830.",
    "Rajput, P. S., &amp; Aneja, S. (2021). IndoFashion: Apparel classification for Indian ethnic clothes. "
    "<i>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops</i>, "
    "3935–3939. https://doi.org/10.1109/CVPRW53098.2021.00440",
    "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., &amp; Batra, D. (2017). Grad-CAM: Visual "
    "explanations from deep networks via gradient-based localization. <i>2017 IEEE International Conference on "
    "Computer Vision</i>, 618–626. https://doi.org/10.1109/ICCV.2017.74",
    "Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., &amp; Wojna, Z. (2016). Rethinking the Inception "
    "architecture for computer vision. <i>2016 IEEE Conference on Computer Vision and Pattern Recognition</i>, "
    "2818–2826. https://doi.org/10.1109/CVPR.2016.308",
    "Tan, M., &amp; Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. "
    "<i>Proceedings of the 36th International Conference on Machine Learning</i>, 6105–6114.",
    "validmodel. (n.d.). <i>Indo fashion dataset</i> [Data set]. Kaggle. "
    "https://www.kaggle.com/datasets/validmodel/indo-fashion-dataset",
    "Wightman, R. (2019). <i>PyTorch image models</i> [Computer software]. "
    "https://github.com/huggingface/pytorch-image-models",
]
for r in refs:
    story.append(Paragraph(r, ref))

story.append(Paragraph("<b>Appendix: Project Resources</b>", h1))
story.append(Paragraph(
    f"Code repository: {GH}. Report notebook with all code and outputs: Project_Notebook_Group7.ipynb in the "
    f"repository root, which also runs in Google Colab. Trained checkpoints, metrics, predictions, and figures: "
    f"{DRIVE}. Team roles: Amit Vishwakarma (data collection, cleaning, pre-processing, exploratory analysis, "
    "contour crop, classical baseline); Rajkumar T (shared training loop, small CNN, ResNet-50, tuning, "
    "contour-crop ablation); Piyush Vishwakarma (team lead; EfficientNet-B0, evaluation, test run, error "
    "analysis, Grad-CAM, notebook, and report).", noindent))

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=inch,
                        bottomMargin=inch, title=TITLE,
                        author="Group 7 — Amit Vishwakarma, Rajkumar T, Piyush Vishwakarma")
doc.build(story, onFirstPage=header, onLaterPages=header)
print("wrote", os.path.relpath(OUT))
