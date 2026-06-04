#!/usr/bin/env python3
"""Build the MatRisk AI project report as a PDF."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "outputs" / "plots"
REPORTS = ROOT / "outputs" / "reports"
OUTPUT = REPORTS / "MatRisk_AI_Project_Report.pdf"

BLUE = colors.HexColor("#1F4D78")
LIGHT_BLUE = colors.HexColor("#E8EEF5")
LIGHT_GRAY = colors.HexColor("#F2F4F7")
DARK = colors.HexColor("#222222")
MUTED = colors.HexColor("#666666")
GREEN = colors.HexColor("#2E7D32")
RED = colors.HexColor("#B71C1C")


def make_styles() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=29,
            textColor=BLUE,
            alignment=TA_CENTER,
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Subtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            name="H1Custom",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=BLUE,
            spaceBefore=12,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="H2Custom",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=BLUE,
            spaceBefore=8,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=10.2,
            leading=14,
            textColor=DARK,
            alignment=TA_LEFT,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            textColor=MUTED,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=11,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=9,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Callout",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=DARK,
            backColor=LIGHT_BLUE,
            borderColor=colors.HexColor("#C7D5E5"),
            borderWidth=0.5,
            borderPadding=8,
            spaceBefore=4,
            spaceAfter=10,
        )
    )
    return styles


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def bullets(items: list[str], styles: dict[str, ParagraphStyle]) -> ListFlowable:
    return ListFlowable(
        [ListItem(p(item, styles["BodyCustom"]), leftIndent=12) for item in items],
        bulletType="bullet",
        start="circle",
        leftIndent=18,
        bulletFontName="Helvetica",
        bulletFontSize=8,
    )


def table(data: list[list[str]], col_widths: list[float], header: bool = True) -> Table:
    wrapped = [[Paragraph(str(cell), get_cell_style(row == 0 and header)) for cell in row] for row in data]
    tbl = Table(wrapped, colWidths=col_widths, hAlign="LEFT", repeatRows=1 if header else 0)
    style_cmds = [
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFC7D1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D9DEE7")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        style_cmds += [
            ("BACKGROUND", (0, 0), (-1, 0), LIGHT_GRAY),
            ("TEXTCOLOR", (0, 0), (-1, 0), BLUE),
        ]
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def get_cell_style(is_header: bool = False) -> ParagraphStyle:
    return ParagraphStyle(
        name="CellHeader" if is_header else "CellBody",
        fontName="Helvetica-Bold" if is_header else "Helvetica",
        fontSize=8.8,
        leading=11,
        textColor=BLUE if is_header else DARK,
        alignment=TA_LEFT,
    )


def add_plot(
    story: list,
    filename: str,
    caption: str,
    width: float,
    styles: dict[str, ParagraphStyle],
) -> None:
    path = PLOTS / filename
    if not path.exists():
        story.append(p(f"Missing figure: {filename}", styles["Small"]))
        return

    img = Image(str(path))
    aspect = img.imageHeight / float(img.imageWidth)
    img.drawWidth = width
    img.drawHeight = width * aspect
    story.append(KeepTogether([img, p(caption, styles["Caption"])]))


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(inch, 0.55 * inch, "MatRisk AI Project Report")
    canvas.drawRightString(7.5 * inch, 0.55 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    styles = make_styles()

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=letter,
        rightMargin=inch,
        leftMargin=inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        title="MatRisk AI Project Report",
        author="Codex",
    )

    story: list = []

    story.append(Spacer(1, 0.35 * inch))
    story.append(p("MatRisk AI Project Report", styles["ReportTitle"]))
    story.append(
        p(
            "Predictive Material-Financial Risk Modelling for Infrastructure Bridge Assets",
            styles["Subtitle"],
        )
    )
    story.append(
        p(
            "<b>Project date:</b> 2026-06-05<br/>"
            "<b>Implementation:</b> DS1 material EDA + DS3 bridge risk classification<br/>"
            "<b>Best model:</b> XGBoost | Holdout ROC-AUC 0.9942 | Average Precision 0.9402 | F1 0.8333",
            styles["Callout"],
        )
    )

    story.append(p("Aim", styles["H1Custom"]))
    story.append(
        p(
            "The aim of this project is to build a machine learning baseline for MatRisk AI: "
            "a material-financial risk analytics system that connects physical asset degradation "
            "signals with infrastructure risk scoring. In this implementation, the practical goal "
            "was to classify bridge assets as normal or high risk using structural, material, "
            "corrosion, traffic, and financial exposure features.",
            styles["BodyCustom"],
        )
    )
    story.append(
        p(
            "The assignment brief describes a much larger dual-domain system involving crystal "
            "graph models, physics-informed constraints, commodity analytics, insurance loss "
            "modelling, and a gamified dashboard. The available project files implement the "
            "core tabular ML baseline and model export workflow; this report documents exactly "
            "what was run and verified.",
            styles["BodyCustom"],
        )
    )

    story.append(p("Objectives", styles["H1Custom"]))
    story.append(
        bullets(
            [
                "Read and interpret the MatRisk AI assignment brief and identify the implementable project scope.",
                "Use DS1 material properties data for exploratory analysis and physics consistency checks.",
                "Use DS3 infrastructure bridge data to engineer risk features and train classifiers.",
                "Compare XGBoost and RandomForest with leakage-safe preprocessing and stratified validation.",
                "Evaluate the final models using confusion matrix, ROC-AUC, Precision-Recall, F1, and feature importance.",
                "Export trained models and verify batch inference on all 5,000 bridge records.",
            ],
            styles,
        )
    )

    story.append(PageBreak())
    story.append(p("What We Have Done", styles["H1Custom"]))
    story.append(
        KeepTogether(
            [
                table(
                    [
                        ["Step", "Work Completed", "Output"],
                        ["1", "Configured local dataset paths and runtime dependencies.", "Pipeline reads DS1/DS3 from local sample data folder."],
                        ["2", "Generated exploratory data analysis for bridge and material datasets.", "Three EDA figures saved under outputs/plots."],
                        ["3", "Engineered bridge degradation features.", "Thickness loss %, life consumed %, years since inspection."],
                        ["4", "Built preprocessing pipeline.", "Median imputation, standard scaling, one-hot encoding, leakage columns dropped."],
                        ["5", "Trained and compared ML classifiers.", "XGBoost and RandomForest with 5-fold stratified CV."],
                        ["6", "Evaluated final models on holdout test set.", "Confusion matrices, ROC curves, PR curves, feature importances."],
                        ["7", "Exported model artifacts and verified inference.", "Joblib models plus prediction CSV with risk tiers."],
                    ],
                    [0.55 * inch, 3.6 * inch, 2.2 * inch],
                )
            ]
        )
    )
    story.append(Spacer(1, 10))
    story.append(
        p(
            "<b>Scope note:</b> This is the implemented and verified ML baseline from the supplied files. "
            "The broader assignment brief also specifies advanced research and product components that "
            "would be future work unless they are added to the repository.",
            styles["Callout"],
        )
    )

    story.append(PageBreak())
    story.append(p("Data Used", styles["H1Custom"]))
    story.append(
        table(
            [
                ["Dataset", "Records", "Purpose", "Key Fields"],
                [
                    "DS1 material properties",
                    "5,500",
                    "Material EDA and physics checks",
                    "Crystal system, formation energy, elastic moduli, Poisson ratio, stability.",
                ],
                [
                    "DS3 infrastructure bridges",
                    "5,000",
                    "Bridge high-risk classification",
                    "Age, material, corrosion, traffic, strength, thickness, loan and insurance exposure.",
                ],
            ],
            [1.55 * inch, 0.8 * inch, 1.8 * inch, 2.2 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        p(
            "The DS3 target was engineered as <b>is_high_risk = 1</b> when "
            "<b>condition_rating &lt;= 5</b>. The dataset contains 392 high-risk bridges "
            "and 4,608 normal bridges, producing an imbalance ratio of about 11.8:1.",
            styles["BodyCustom"],
        )
    )

    add_plot(
        story,
        "eda_01_bridge_overview.png",
        "Figure 1. Bridge dataset overview: class balance, condition ratings, materials, corrosion, age, and material-condition patterns.",
        6.2 * inch,
        styles,
    )
    story.append(PageBreak())
    add_plot(
        story,
        "eda_02_bridge_correlations.png",
        "Figure 2. Bridge numeric correlations and engineered feature distributions.",
        6.2 * inch,
        styles,
    )
    add_plot(
        story,
        "eda_03_material_overview.png",
        "Figure 3. Material dataset overview with stability balance, formation energy, elastic moduli, and physics consistency checks.",
        6.2 * inch,
        styles,
    )

    story.append(PageBreak())
    story.append(p("Methodology", styles["H1Custom"]))
    story.append(
        p(
            "The modelling workflow was designed to avoid data leakage. Features derived from "
            "the target, such as condition_rating and structurally_deficient, were excluded from "
            "training. Preprocessing was wrapped inside scikit-learn Pipeline objects so that "
            "imputation, scaling, and categorical encoding are fit only on training folds during "
            "cross-validation.",
            styles["BodyCustom"],
        )
    )
    story.append(
        table(
            [
                ["Component", "Design"],
                ["Target", "Binary bridge risk label: normal (0) vs high risk (1)."],
                ["Split", "80/20 stratified train-test split preserving minority class ratio."],
                ["Preprocessing", "Median imputation, StandardScaler for numeric fields, OneHotEncoder for categorical fields."],
                ["Models", "XGBoostClassifier and RandomForestClassifier."],
                ["Validation", "5-fold StratifiedKFold using ROC-AUC, F1, and Average Precision."],
                ["Evaluation", "Holdout confusion matrix, classification report, ROC curve, PR curve, and feature importance."],
            ],
            [1.4 * inch, 5.0 * inch],
        )
    )
    add_plot(
        story,
        "model_01_cv_comparison.png",
        "Figure 4. Cross-validation comparison for ROC-AUC, F1, and Average Precision.",
        6.2 * inch,
        styles,
    )

    story.append(PageBreak())
    story.append(p("Model Results", styles["H1Custom"]))
    story.append(
        table(
            [
                ["Model", "Accuracy", "ROC-AUC", "F1", "Average Precision"],
                ["XGBoost", "0.9720", "0.9942", "0.8333", "0.9402"],
                ["RandomForest", "0.9670", "0.9936", "0.8156", "0.9287"],
            ],
            [1.55 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch, 1.55 * inch],
        )
    )
    story.append(
        p(
            "XGBoost was selected as the best model because it achieved the highest holdout "
            "ROC-AUC, Average Precision, and F1 score. Both models performed strongly, but "
            "XGBoost produced slightly better threshold-dependent and ranking metrics.",
            styles["BodyCustom"],
        )
    )
    add_plot(
        story,
        "eval_01_confusion_matrices.png",
        "Figure 5. Confusion matrices show that the models identify most high-risk bridges while keeping false positives controlled.",
        5.9 * inch,
        styles,
    )

    story.append(PageBreak())
    add_plot(
        story,
        "eval_02_roc_curves.png",
        "Figure 6. ROC curves confirm excellent discrimination between normal and high-risk bridge assets.",
        5.35 * inch,
        styles,
    )
    add_plot(
        story,
        "eval_03_pr_curves.png",
        "Figure 7. Precision-Recall curves are especially useful because the high-risk class is imbalanced.",
        5.35 * inch,
        styles,
    )

    story.append(PageBreak())
    story.append(p("Feature Importance and Interpretation", styles["H1Custom"]))
    story.append(
        p(
            "The most influential variables were material degradation and exposure features, "
            "especially corrosion rate, thickness loss percentage, bridge age, life consumed, "
            "corrosion environment, and remaining thickness. This is consistent with the "
            "project thesis: physical material condition should materially improve financial "
            "and infrastructure risk scoring.",
            styles["BodyCustom"],
        )
    )
    add_plot(
        story,
        "eval_04_feature_importance.png",
        "Figure 8. Top feature importances for XGBoost and RandomForest.",
        6.2 * inch,
        styles,
    )

    story.append(PageBreak())
    story.append(p("Inference Output", styles["H1Custom"]))
    story.append(
        p(
            "The exported XGBoost pipeline was loaded through the standalone inference script "
            "and used to score all 5,000 bridge records. Each bridge received a binary prediction, "
            "a risk probability, and a practical risk tier.",
            styles["BodyCustom"],
        )
    )
    story.append(
        table(
            [
                ["Risk Tier", "Probability Rule", "Bridge Count"],
                ["CRITICAL", "risk_probability >= 0.70", "398"],
                ["ELEVATED", "0.35 <= risk_probability < 0.70", "25"],
                ["NORMAL", "risk_probability < 0.35", "4,577"],
            ],
            [1.45 * inch, 3.2 * inch, 1.4 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        table(
            [
                ["Artifact", "Location"],
                ["Predictions CSV", "outputs/reports/sample_bridge_predictions.csv"],
                ["XGBoost model", "outputs/models/matrisk_xgboost.joblib"],
                ["RandomForest model", "outputs/models/matrisk_randomforest.joblib"],
                ["Inference script", "outputs/models/inference.py and inference.py"],
                ["Plots", "outputs/plots/*.png"],
            ],
            [1.65 * inch, 4.7 * inch],
        )
    )

    story.append(p("Conclusion", styles["H1Custom"]))
    story.append(
        p(
            "This project successfully implements and verifies the practical ML baseline for "
            "MatRisk AI bridge risk analytics. It demonstrates that material degradation features "
            "and infrastructure-financial exposure variables can be used to classify high-risk "
            "bridge assets with strong discrimination and useful operational outputs.",
            styles["BodyCustom"],
        )
    )
    story.append(
        p(
            "Next steps for the larger assignment would be to add the missing advanced modules: "
            "CGNN and PINN material property models, commodity backtesting, survival/RUL modelling, "
            "insurance loss analytics, SHAP/PDP explainability, Streamlit dashboard, simulator, "
            "DVC/MLflow tracking, Docker, tests, and final repository submission workflow.",
            styles["BodyCustom"],
        )
    )

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    build()
