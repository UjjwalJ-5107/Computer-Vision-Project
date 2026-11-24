import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
)
from reportlab.pdfgen import canvas

# Page dimensions for A4
PAGE_WIDTH, PAGE_HEIGHT = A4
LEFT_MARGIN = 56.7  # 20mm
RIGHT_MARGIN = 56.7
TOP_MARGIN = 50.0
BOTTOM_MARGIN = 50.0
USABLE_WIDTH = PAGE_WIDTH - LEFT_MARGIN - RIGHT_MARGIN  # 481.88 pt

# Palette extracted directly from sample proposal
C_NAVY = colors.HexColor('#1F3864')      # Primary dark blue
C_LIGHT_BLUE = colors.HexColor('#EEF2F8')# Soft blue-gray for alternating rows / boxes
C_BORDER_BLUE = colors.HexColor('#C9D4E4')# Soft blue border
C_WARM_BG = colors.HexColor('#F4F1E8')   # Warm cream box background
C_WARM_BORDER = colors.HexColor('#C9BFA6')# Warm cream box border
C_TEXT_GRAY = colors.HexColor('#505050')  # Subtitles and captions
C_DARK = colors.HexColor('#111827')       # Body text dark
C_WHITE = colors.HexColor('#FFFFFF')

class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and print running header and footer with total page count."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 7.5)
        self.setFillColor(C_TEXT_GRAY)
        
        # Header (Top of every page)
        header_text = "Direct Regression vs. Illumination-Map Prediction for Natural Shadow Removal"
        self.drawString(LEFT_MARGIN, PAGE_HEIGHT - 34, header_text)
        page_str = f"{self._pageNumber}"
        self.drawRightString(PAGE_WIDTH - RIGHT_MARGIN, PAGE_HEIGHT - 34, page_str)
        
        self.setStrokeColor(C_BORDER_BLUE)
        self.setLineWidth(0.5)
        self.line(LEFT_MARGIN, PAGE_HEIGHT - 38, PAGE_WIDTH - RIGHT_MARGIN, PAGE_HEIGHT - 38)
        
        # Footer
        footer_text = f"CS-UCS532 Sessional Open Challenge — Problem P03 Proposal | Page {self._pageNumber} of {page_count}"
        self.setFont("Helvetica", 7.0)
        self.drawString(LEFT_MARGIN, 30, footer_text)
        self.line(LEFT_MARGIN, 38, PAGE_WIDTH - RIGHT_MARGIN, 38)
        self.restoreState()

def create_proposal_pdf(output_path):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=LEFT_MARGIN,
        rightMargin=RIGHT_MARGIN,
        topMargin=TOP_MARGIN,
        bottomMargin=BOTTOM_MARGIN
    )

    styles = getSampleStyleSheet()

    # Custom styles matching sample template typography
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=15.0,
        leading=18.0,
        alignment=1, # Center
        textColor=C_DARK,
        spaceAfter=4
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=10.5,
        leading=13.5,
        alignment=1, # Center
        textColor=C_NAVY,
        spaceAfter=12
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11.5,
        leading=14.5,
        textColor=C_DARK,
        spaceBefore=10,
        spaceAfter=5,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.8,
        leading=12.5,
        textColor=C_NAVY,
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.8,
        leading=11.6,
        textColor=C_DARK,
        spaceAfter=4
    )

    callout_title = ParagraphStyle(
        'CalloutTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.0,
        leading=11.5,
        textColor=C_DARK,
        spaceAfter=3
    )

    callout_body = ParagraphStyle(
        'CalloutBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.6,
        leading=11.2,
        textColor=C_DARK
    )

    tbl_hdr = ParagraphStyle(
        'TableHdr',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.2,
        leading=10.5,
        textColor=C_WHITE
    )

    tbl_cell = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.0,
        leading=10.2,
        textColor=C_DARK
    )

    tbl_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.0,
        leading=10.2,
        textColor=C_DARK
    )

    # Callout Box matching the exact sample PDF: filled, NO border, slight indent
    def make_callout(title, text, warm=True):
        bg = C_WARM_BG if warm else C_LIGHT_BLUE
        content = [
            Paragraph(f"<b>{title}</b>", callout_title),
            Paragraph(text, callout_body)
        ]
        box_width = USABLE_WIDTH - 24
        t = Table([[content]], colWidths=[box_width])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), bg),
            ('TOPPADDING', (0,0), (-1,-1), 6),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('LEFTPADDING', (0,0), (-1,-1), 9),
            ('RIGHTPADDING', (0,0), (-1,-1), 9),
        ]))
        # Wrap in an outer table to center and provide side indentation
        outer = Table([[t]], colWidths=[USABLE_WIDTH])
        outer.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ('LEFTPADDING', (0,0), (-1,-1), 12),
            ('RIGHTPADDING', (0,0), (-1,-1), 12),
        ]))
        return outer

    def make_gate_box(title, items, passed=False):
        content = [Paragraph(f"<b>{title}</b>", callout_title)]
        for it in items:
            sym = "✓" if passed else "■"
            content.append(Paragraph(f"{sym} {it}", callout_body))
        t = Table([[content]], colWidths=[USABLE_WIDTH])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), C_LIGHT_BLUE if not passed else C_WARM_BG),
            ('BOX', (0,0), (-1,-1), 0.8, C_BORDER_BLUE if not passed else C_WARM_BORDER),
            ('TOPPADDING', (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('LEFTPADDING', (0,0), (-1,-1), 8),
            ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ]))
        return t

    story = []

    # ==================== PAGE 1 ====================
    story.append(Paragraph("Direct Regression vs. Illumination-Map Prediction for Natural Shadow Removal", title_style))
    story.append(Paragraph("Does Physical Formulation Prevent Texture Loss and Boundary Halos on the ISTD Benchmark?", subtitle_style))

    # Meta-table at top
    meta_data = [
        [Paragraph("Problem", tbl_hdr), Paragraph("<b>P03 — Shadow Removal for Natural Images [Challenging]</b>", tbl_cell)],
        [Paragraph("Datasets", tbl_hdr), Paragraph("ISTD (primary), ISTD+ / self-captured outdoor scenes (transfer check)", tbl_cell)],
        [Paragraph("Scale", tbl_hdr), Paragraph("1,870 image triplets (1,330 train / 540 test); 256×256 standard benchmark resolution", tbl_cell)],
        [Paragraph("Source model", tbl_hdr), Paragraph("ST-CGAN (Wang et al. CVPR 2018); U-Net direct regression vs. illumination map", tbl_cell)],
        [Paragraph("Reproduction target", tbl_hdr), Paragraph("ST-CGAN published ISTD test set numbers: Shadow RMSE ≤ 10.33, All RMSE ≤ 7.47", tbl_cell)],
        [Paragraph("Deliverable", tbl_hdr), Paragraph("UCS532 sessional report, CVPR format; one-command reproduction script", tbl_cell)],
        [Paragraph("Duration", tbl_hdr), Paragraph("7 weeks (Week 3 to Week 9); checkpoint at Week 6", tbl_cell)]
    ]
    t_meta = Table(meta_data, colWidths=[90, USABLE_WIDTH - 90])
    t_meta.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,-1), C_NAVY),
        ('BACKGROUND', (1,0), (1,-1), C_LIGHT_BLUE),
        ('BOX', (0,0), (-1,-1), 0.8, C_NAVY),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER_BLUE),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 4))

    story.append(Paragraph("1  Motivation and Central Idea", h1_style))
    story.append(Paragraph(
        "Shadows are ubiquitous in outdoor natural scenes, formed whenever scene geometry occludes direct illumination. "
        "While shadows provide human observers with depth cues, they severely corrupt downstream computer vision tasks: object "
        "detectors hallucinate spurious contours, semantic segmentation confuses shadow regions with dark-toned categories, "
        "and optical tracking fails. Shadow removal aims to eliminate cast shadows and restore the underlying surface to its "
        "appearance under ambient daylight, recovering fine texture and global illumination consistency. The benchmark that "
        "defined deep shadow removal is the <b>ISTD dataset</b> (Wang et al., CVPR 2018), where methods are universally ranked by "
        "Root Mean Squared Error (RMSE) in the LAB color space.",
        body_style
    ))
    story.append(Spacer(1, 2))

    callout_1_text = (
        "The literature has bifurcated into two divergent modelling philosophies: <b>direct pixel regression</b> "
        "(e.g., ST-CGAN, DHAN), where deep networks directly synthesize shadow-free RGB pixels via L1/RMSE minimization, and "
        "<b>illumination-map prediction</b> (physics-based decomposition), where the network predicts a spatial relighting map "
        "<i>I<sub>free</sub> = I<sub>s</sub> * A</i>. While direct regression minimizes pixel loss, it routinely washes out high-frequency surface "
        "textures (grass, gravel, wood grain) and generates noticeable penumbra 'halos'. Illumination mapping theoretically guarantees texture "
        "preservation, but struggles when ambient skylight introduces chromatic tint. Crucially, <b>the standard aggregate RMSE metric completely "
        "obscures these trade-offs</b>. A model that erases texture but matches mean patch brightness scores identical to a model that preserves "
        "texture but has a slight color tint. Furthermore, aggregate numbers conceal whether errors concentrate at penumbra boundaries or in "
        "the umbra interior."
    )
    story.append(make_callout("The problem with current evaluation.", callout_1_text, warm=True))
    story.append(Spacer(1, 2))

    story.append(Paragraph(
        "Recent benchmarks in medical and restoration imaging demonstrate that pixel-level fidelity metrics correlate poorly with "
        "structural integrity. In shadow removal, an unprincipled regression network can hallucinate synthetic textures or over-smooth "
        "fine details while achieving low RMSE. Conversely, illumination-guided models enforce physical plausibility by treating the shadow "
        "image as an attenuated signal rather than a corrupted canvas to be repainted from scratch. What the field lacks is a clean, "
        "controlled comparison that isolates the formulation choice under identical capacity.",
        body_style
    ))
    story.append(Spacer(1, 2))

    callout_2_text = (
        "Rather than proposing an uninterpretable new architecture, this study performs a <b>controlled comparative investigation</b> "
        "between direct regression and explicit illumination-map prediction on the ISTD benchmark under matched backbone capacity. "
        "We ask: <b>Does predicting an illumination map provide superior texture preservation and boundary fidelity over direct "
        "regression, and where do both approaches fundamentally break down?</b> We decouple errors into penumbra boundary error "
        "versus umbra interior error, providing the first spatial diagnostic of shadow removal failure modes."
    )
    story.append(make_callout("The central idea of this proposal.", callout_2_text, warm=True))
    story.append(Spacer(1, 3))

    story.append(Paragraph("2  Objectives", h1_style))
    story.append(Paragraph("Primary objectives", h2_style))
    story.append(Paragraph("<b>O1</b>  Reproduce the published ST-CGAN baseline faithfully on the official ISTD test set (540 images) and confirm the evaluation pipeline against published numbers (Shadow RMSE ≤ 10.33, All RMSE ≤ 7.47).", body_style))
    story.append(Paragraph("<b>O2</b>  Implement and benchmark two capacity-matched pipelines: Family A (Direct Pixel Regression) vs. Family B (Explicit Illumination-Map Prediction) under identical training protocols and random seeds.", body_style))
    story.append(Paragraph("<b>O3</b>  Disentangle spatial errors into <i>penumbra boundary error</i> (within a 5-pixel morphological margin) versus <i>umbra interior error</i>, determining whether boundary halos dominate the residual.", body_style))
    
    story.append(PageBreak())

    # ==================== PAGE 2 ====================
    story.append(Paragraph("Secondary objectives", h2_style))
    story.append(Paragraph("<b>O4</b>  Quantify high-frequency texture preservation using gradient-domain error and shadow-region SSIM, measuring texture loss independently from low-frequency luminance errors.", body_style))
    story.append(Paragraph("<b>O5</b>  Measure color constancy and chromaticity shift using CIE ΔE<sub>00</sub> between restored shadow patches and adjoining non-shadow reference areas.", body_style))
    story.append(Paragraph("<b>O6</b>  Stress-test both models on 20 self-captured, unconstrained outdoor scenes to establish a 12-scene qualitative panel documenting failure modes across both families.", body_style))
    story.append(Spacer(1, 4))

    # Objectives table
    obj_data = [
        [Paragraph("Objective", tbl_hdr), Paragraph("Why it is not already answered in the literature", tbl_hdr)],
        [Paragraph("<b>O1</b>", tbl_cell_bold), Paragraph("Published repositories use differing color conversions and pre-processing; a verified single-command reproduction is rarely documented.", tbl_cell)],
        [Paragraph("<b>O2</b>", tbl_cell_bold), Paragraph("Papers proposing illumination methods change the backbone, losses, and data augmentations simultaneously, confounding formulation with capacity.", tbl_cell)],
        [Paragraph("<b>O3</b>", tbl_cell_bold), Paragraph("Standard papers report single aggregate numbers (S-RMSE, All-RMSE). The boundary vs. interior breakdown is never reported, hiding edge halo artifacts.", tbl_cell)],
        [Paragraph("<b>O4</b>", tbl_cell_bold), Paragraph("RMSE heavily penalizes slight brightness differences but is blind to complete high-frequency texture erasure; texture-specific metrics are absent from standard leaderboards.", tbl_cell)],
        [Paragraph("<b>O5</b>", tbl_cell_bold), Paragraph("Standard LAB RMSE aggregates L*, a*, and b* indiscriminately, masking noticeable chromatic tints beneath the dominant luminance error.", tbl_cell)],
        [Paragraph("<b>O6</b>", tbl_cell_bold), Paragraph("Papers cherry-pick flattering examples from ISTD. Honest, uncurated stress-testing across diverse real-world textures and lighting conditions is missing.", tbl_cell)],
    ]
    t_obj = Table(obj_data, colWidths=[60, USABLE_WIDTH - 60])
    t_obj.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_NAVY),
        ('BOX', (0,0), (-1,-1), 0.8, C_NAVY),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER_BLUE),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [C_WHITE, C_LIGHT_BLUE]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_obj)
    story.append(Spacer(1, 8))

    story.append(Paragraph("3  Novelty", h1_style))
    story.append(Paragraph(
        "The novelty is not an over-engineered network architecture, but a <b>rigorous, controlled experimental design</b> that isolates the exact mechanism of shadow removal:",
        body_style
    ))
    story.append(Paragraph("<b>N1. Capacity-controlled formulation benchmark.</b> Direct regression and illumination-map prediction are evaluated under an identical backbone (U-Net generator), isolating whether physical formulation alone prevents texture degradation.", body_style))
    story.append(Paragraph("<b>N2. Spatial error stratification (Penumbra vs. Umbra).</b> A morphological boundary operator decouples edge-transition halo error from core-illumination error, providing the first spatial taxonomy of where each paradigm fails.", body_style))
    story.append(Paragraph("<b>N3. Dual-domain fidelity metrics.</b> In addition to standard LAB RMSE, we measure high-frequency SSIM and CIE ΔE<sub>00</sub>, exposing whether low RMSE was purchased at the expense of smoothed textures or altered chromaticity.", body_style))
    story.append(Paragraph("<b>N4. Pre-declared expected direction.</b> We pre-register expected model behaviors before running tests. If the physical model does not outperform regression on texture, we report that finding with causal analysis.", body_style))
    story.append(Paragraph("<b>N5. Mandatory negative controls.</b> Zero-shadow identity tests and inverted-mask controls are built into the test harness before trusting any benchmark numbers.", body_style))
    story.append(Spacer(1, 8))

    story.append(Paragraph("4  Data and Reference Numbers: What Has Been Verified", h1_style))
    story.append(Paragraph(
        "The dataset and reference figures were verified from the published ISTD benchmark and the local archive before this proposal was finalized.",
        body_style
    ))
    story.append(Spacer(1, 3))

    inv_data = [
        [Paragraph("Asset", tbl_hdr), Paragraph("Structure", tbl_hdr), Paragraph("Role", tbl_hdr)],
        [Paragraph("<b>ISTD Dataset</b>", tbl_cell_bold), Paragraph("1,870 triplets (1,330 train / 540 test). Each triplet contains: shadow image, binary mask, shadow-free image.", tbl_cell), Paragraph("Primary benchmark for training and quantitative evaluation.", tbl_cell)],
        [Paragraph("<b>ISTD Test Split</b>", tbl_cell_bold), Paragraph("540 held-out triplets spanning diverse backgrounds (concrete, brick, grass, wood, stone).", tbl_cell), Paragraph("Official test set for reproduction and benchmark tables.", tbl_cell)],
        [Paragraph("<b>Real-World Slices</b>", tbl_cell_bold), Paragraph("20 self-captured outdoor images under natural sunlight with varied shadow softness.", tbl_cell), Paragraph("Qualitative generalisation test and failure panel.", tbl_cell)]
    ]
    t_inv = Table(inv_data, colWidths=[80, 240, USABLE_WIDTH - 320])
    t_inv.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_NAVY),
        ('BOX', (0,0), (-1,-1), 0.8, C_NAVY),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER_BLUE),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [C_WHITE, C_LIGHT_BLUE]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_inv)

    story.append(PageBreak())

    # ==================== PAGE 3 ====================
    story.append(Paragraph("Published reference numbers to be matched (ISTD Test Set, LAB Color Space RMSE)", h2_style))

    ref_data = [
        [Paragraph("Method", tbl_hdr), Paragraph("Shadow RMSE", tbl_hdr), Paragraph("Non-Shadow RMSE", tbl_hdr), Paragraph("All RMSE", tbl_hdr), Paragraph("Role in this study", tbl_hdr)],
        [Paragraph("<b>Input (Unprocessed)</b>", tbl_cell_bold), Paragraph("32.12", tbl_cell), Paragraph("6.76", tbl_cell), Paragraph("10.97", tbl_cell), Paragraph("Floor reference. Any method scoring above 32.12 is doing harm.", tbl_cell)],
        [Paragraph("<b>ST-CGAN (Wang et al. 2018)</b>", tbl_cell_bold), Paragraph("10.33", tbl_cell), Paragraph("6.93", tbl_cell), Paragraph("7.47", tbl_cell), Paragraph("<b>Primary reproduction target (O1)</b>", tbl_cell_bold)],
        [Paragraph("<b>Parametric Relighting (2019)</b>", tbl_cell_bold), Paragraph("9.70", tbl_cell), Paragraph("6.50", tbl_cell), Paragraph("7.00", tbl_cell), Paragraph("Illumination-based reference point in literature.", tbl_cell)],
        [Paragraph("<b>DHAN (Cunha et al. 2020)</b>", tbl_cell_bold), Paragraph("8.14", tbl_cell), Paragraph("6.04", tbl_cell), Paragraph("6.37", tbl_cell), Paragraph("Upper literature reference; not re-implemented.", tbl_cell)]
    ]
    t_ref = Table(ref_data, colWidths=[110, 65, 75, 60, USABLE_WIDTH - 310])
    t_ref.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_NAVY),
        ('BOX', (0,0), (-1,-1), 0.8, C_NAVY),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER_BLUE),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [C_WHITE, C_LIGHT_BLUE]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_ref)
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "Two immediate observations shape our evaluation protocol. First, the unprocessed non-shadow RMSE is 6.76, meaning that even a perfect "
        "shadow-removal method that touches non-shadow pixels risks degrading overall image quality. Second, the published ST-CGAN achieves "
        "10.33 in the shadow region, reducing error by ~68% over the input. Matching this number confirms our data loader and color-space conversion "
        "before any novel claims are made.",
        body_style
    ))
    story.append(Spacer(1, 4))

    story.append(Paragraph("Three structural properties that constrain the design", h2_style))
    story.append(Paragraph(
        "<b>Fixed 256×256 standard resolution.</b> All ISTD papers train and report on 256×256 crops/rescalings. Adhering to this eliminates resolution "
        "as a confounding variable and ensures training converges rapidly on a single free-tier GPU.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Mask availability at test time.</b> The standard ISTD benchmark protocol provides ground-truth shadow masks at test time. To isolate the "
        "restoration mechanism from shadow detection errors, both models receive the ground-truth mask, exactly matching the challenge specification.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Seven weeks is the binding constraint.</b> Rather than training an oversized vision transformer for 200 epochs, we use a compact U-Net "
        "backbone (~12M parameters). This trains in ~4 hours per run on a single T4 GPU, allowing multiple seeds and complete ablation coverage.",
        body_style
    ))
    story.append(Spacer(1, 6))

    story.append(Paragraph("5  Methods", h1_style))
    story.append(Paragraph("5.1 What the system outputs", h2_style))
    story.append(Paragraph(
        "For each test image, the harness emits four outputs: (1) the restored shadow-free image <i>I<sub>free</sub></i>, (2) the predicted illumination map <i>A</i> "
        "or direct residual, (3) a pixel-wise LAB error map, and (4) an evaluation vector: [RMSE<sub>shadow</sub>, RMSE<sub>non-shadow</sub>, "
        "RMSE<sub>all</sub>, RMSE<sub>penumbra</sub>, RMSE<sub>umbra</sub>, SSIM<sub>shadow</sub>, ΔE<sub>00</sub>].",
        body_style
    ))
    story.append(Spacer(1, 4))

    story.append(Paragraph("5.2 Method families to be compared", h2_style))
    fam_data = [
        [Paragraph("#", tbl_hdr), Paragraph("Family", tbl_hdr), Paragraph("Formulation", tbl_hdr), Paragraph("Why it is included", tbl_hdr)],
        [Paragraph("a", tbl_cell_bold), Paragraph("Unprocessed Input", tbl_cell), Paragraph("<i>I<sub>free</sub> = I<sub>s</sub></i>", tbl_cell), Paragraph("The floor. Any method scoring worse is doing harm.", tbl_cell)],
        [Paragraph("b", tbl_cell_bold), Paragraph("Direct Regression (ST-CGAN)", tbl_cell), Paragraph("<i>I<sub>s</sub>, M → I<sub>free</sub></i>", tbl_cell), Paragraph("The standard supervised baseline to reproduce (O1).", tbl_cell)],
        [Paragraph("c", tbl_cell_bold), Paragraph("Illumination Map (Physical)", tbl_cell), Paragraph("<i>I<sub>s</sub>, M → A, I<sub>free</sub> = I<sub>s</sub> * A</i>", tbl_cell), Paragraph("Physically constrained formulation preserving textures (O2).", tbl_cell)],
        [Paragraph("d", tbl_cell_bold), Paragraph("Boundary-Regularised (Stretch)", tbl_cell), Paragraph("Family c + <i>L<sub>bound</sub></i>", tbl_cell), Paragraph("Tests if edge gradient loss eliminates penumbra halos.", tbl_cell)]
    ]
    t_fam = Table(fam_data, colWidths=[20, 110, 110, USABLE_WIDTH - 240])
    t_fam.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_NAVY),
        ('BOX', (0,0), (-1,-1), 0.8, C_NAVY),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER_BLUE),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [C_WHITE, C_LIGHT_BLUE]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_fam)
    story.append(Spacer(1, 6))

    story.append(Paragraph("5.3 Operationalising the Penumbra vs. Umbra Split", h2_style))
    story.append(Paragraph(
        "To decouple edge halo artifacts from core lighting errors, we define a morphological boundary operator on the binary shadow mask <i>M</i>. "
        "With structuring element <i>k</i> (disk of radius <i>r = 5</i> pixels):<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;• <b>Penumbra (boundary) region:</b> <i>P = dilate(M, k) \\ erode(M, k)</i><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;• <b>Umbra (interior) region:</b> <i>U = erode(M, k)</i><br/>"
        "Metrics are computed separately over <i>P</i> and <i>U</i>. This allows us to prove whether illumination mapping confines errors to "
        "the boundary while maintaining pristine interior reconstructions.",
        body_style
    ))

    story.append(PageBreak())

    # ==================== PAGE 4 ====================
    story.append(Paragraph("5.4 Candidate diagnostics (All label-free at deployment)", h2_style))
    diag_data = [
        [Paragraph("#", tbl_hdr), Paragraph("Diagnostic Metric", tbl_hdr), Paragraph("Mathematical Definition", tbl_hdr), Paragraph("Rationale", tbl_hdr)],
        [Paragraph("d1", tbl_cell_bold), Paragraph("Penumbra RMSE", tbl_cell), Paragraph("RMSE over pixels in <i>P</i>", tbl_cell), Paragraph("Directly quantifies boundary halo artifacts and seam visibility.", tbl_cell)],
        [Paragraph("d2", tbl_cell_bold), Paragraph("Umbra RMSE", tbl_cell), Paragraph("RMSE over pixels in <i>U</i>", tbl_cell), Paragraph("Measures core relighting accuracy without boundary interference.", tbl_cell)],
        [Paragraph("d3", tbl_cell_bold), Paragraph("Shadow-Region SSIM", tbl_cell), Paragraph("Structural similarity over <i>M</i>", tbl_cell), Paragraph("Direct measure of high-frequency surface texture preservation.", tbl_cell)],
        [Paragraph("d4", tbl_cell_bold), Paragraph("CIE ΔE<sub>00</sub>", tbl_cell), Paragraph("Color difference in shadow zone", tbl_cell), Paragraph("Exposes chromatic color casts caused by ambient skylight.", tbl_cell)],
        [Paragraph("d5", tbl_cell_bold), Paragraph("Identity Drift", tbl_cell), Paragraph("RMSE over non-shadow pixels", tbl_cell), Paragraph("Measures whether the model undesirably edits clean background.", tbl_cell)]
    ]
    t_diag = Table(diag_data, colWidths=[20, 100, 120, USABLE_WIDTH - 240])
    t_diag.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_NAVY),
        ('BOX', (0,0), (-1,-1), 0.8, C_NAVY),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER_BLUE),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [C_WHITE, C_LIGHT_BLUE]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_diag)
    story.append(Spacer(1, 6))

    story.append(Paragraph("5.5 Ablation — this is the actual experiment (O2, O4)", h2_style))
    abl_data = [
        [Paragraph("Arm", tbl_hdr), Paragraph("What is compared / updated", tbl_hdr), Paragraph("Question it answers", tbl_hdr)],
        [Paragraph("A", tbl_cell_bold), Paragraph("Unprocessed Input (Floor)", tbl_cell), Paragraph("What is the input degradation floor? (Benchmark anchor)", tbl_cell)],
        [Paragraph("B", tbl_cell_bold), Paragraph("Direct Regression (ST-CGAN baseline)", tbl_cell), Paragraph("Does our pipeline match published literature numbers? (O1)", tbl_cell)],
        [Paragraph("C", tbl_cell_bold), Paragraph("Direct Regression without GAN loss (Pure L1)", tbl_cell), Paragraph("How much does the discriminator contribute to texture sharpness?", tbl_cell)],
        [Paragraph("D", tbl_cell_bold), Paragraph("Illumination Map Prediction (Physical Relighting)", tbl_cell), Paragraph("Does explicit illumination scaling outperform direct regression? (O2)", tbl_cell)],
        [Paragraph("E", tbl_cell_bold), Paragraph("Illumination Map + Penumbra Boundary Loss", tbl_cell), Paragraph("Can boundary-weighted gradient loss eliminate halo seams? (O3)", tbl_cell)]
    ]
    t_abl = Table(abl_data, colWidths=[35, 180, USABLE_WIDTH - 215])
    t_abl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_NAVY),
        ('BOX', (0,0), (-1,-1), 0.8, C_NAVY),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER_BLUE),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [C_WHITE, C_LIGHT_BLUE]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_abl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("6  Evaluation Protocol", h1_style))
    story.append(Paragraph("6.1 Metrics", h2_style))
    met_data = [
        [Paragraph("Metric", tbl_hdr), Paragraph("Definition", tbl_hdr), Paragraph("Why it is included", tbl_hdr)],
        [Paragraph("<b>LAB RMSE (S, NS, All)</b>", tbl_cell_bold), Paragraph("Root mean squared error in CIELAB", tbl_cell), Paragraph("The universal ISTD benchmark metric; required for all comparisons.", tbl_cell)],
        [Paragraph("<b>Penumbra / Umbra RMSE</b>", tbl_cell_bold), Paragraph("RMSE evaluated on <i>P</i> and <i>U</i> regions", tbl_cell), Paragraph("Decouples edge halo errors from core surface illumination.", tbl_cell)],
        [Paragraph("<b>Shadow SSIM</b>", tbl_cell_bold), Paragraph("Structural similarity within shadow mask", tbl_cell), Paragraph("Evaluates preservation of high-frequency surface textures.", tbl_cell)],
        [Paragraph("<b>CIE ΔE<sub>00</sub></b>", tbl_cell_bold), Paragraph("Perceptual color difference formula", tbl_cell), Paragraph("Measures chromatic shifts and ambient light discoloration.", tbl_cell)]
    ]
    t_met = Table(met_data, colWidths=[110, 150, USABLE_WIDTH - 260])
    t_met.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_NAVY),
        ('BOX', (0,0), (-1,-1), 0.8, C_NAVY),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER_BLUE),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [C_WHITE, C_LIGHT_BLUE]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_met)
    story.append(Spacer(1, 6))

    story.append(Paragraph("6.2 The primary analysis (O2, O3)", h2_style))
    pre_dir_text = (
        "<b>Pre-declared expected direction:</b><br/>"
        "We hypothesize that: (1) <b>Arm D (Illumination Map)</b> will achieve superior shadow SSIM (≥ 0.03 gain) and lower umbra RMSE than "
        "<b>Arm B (Direct Regression)</b>, because scaling existing pixels preserves true ground texture. (2) However, Arm D will exhibit a "
        "higher penumbra boundary RMSE (visible halo) due to hard mask boundaries, unless regularized by Arm E. (3) Direct regression will "
        "introduce non-zero drift in clean non-shadow regions (NS-RMSE > 6.76), whereas illumination mapping achieves zero drift by construction. "
        "If the illumination model fails on SSIM, we report that as a negative result and analyze whether high-order ambient reflections break the formulation."
    )
    story.append(make_callout("Pre-declared expected direction.", pre_dir_text, warm=False))

    story.append(PageBreak())

    # ==================== PAGE 5 ====================
    story.append(Paragraph("6.3 Splits, and an honest statement about held-out evaluation", h2_style))
    story.append(Paragraph(
        "Splits are strictly fixed to the official ISTD partition: 1,330 training triplets and 540 test triplets. No training image or test image "
        "shares a scene. All hyper-parameters (learning rates, loss weights λ) are tuned on a 100-image development slice carved from the training "
        "set; the 540 test images are evaluated only after models are frozen. Fixed random seeds (seed=42) are applied across all PyTorch and CUDA runs.",
        body_style
    ))
    story.append(Spacer(1, 4))

    story.append(Paragraph("6.4 Mandatory negative controls", h2_style))
    story.append(Paragraph("<b>1. Zero-shadow identity control.</b> Pass clean, shadow-free ground truth images with empty masks (<i>M = 0</i>) through both networks. The output must match the input bit-for-bit (RMSE = 0.0). A model that alters clean images is corrupting scene geometry.", body_style))
    story.append(Paragraph("<b>2. Inverted-mask control.</b> Pass shadow images with inverted masks (<i>1 - M</i>). The model must catastrophically degrade, confirming that spatial conditioning drives the restoration rather than unconditioned image priors.", body_style))
    story.append(Paragraph("<b>3. Input floor verification.</b> Running our metric script on unprocessed inputs must reproduce published floor values (S-RMSE = 32.12, All-RMSE = 10.97) within ±0.2 points, ensuring metric correctness before any model is evaluated.", body_style))
    story.append(Paragraph("<b>4. Resolution scaling control.</b> Verify that resizing inputs does not distort the aspect ratio or misalign the shadow mask with ground truth boundaries.", body_style))
    story.append(Spacer(1, 4))

    story.append(Paragraph("6.5 Mandatory stratified reporting", h2_style))
    story.append(Paragraph(
        "Every headline table will report results stratified along three axes: (i) <b>by spatial zone</b> (penumbra boundary vs. umbra interior); "
        "(ii) <b>by surface material</b> (vegetation/grass, concrete/road, masonry/brick), since high-frequency textures stress direct regression most; "
        "and (iii) <b>by shadow intensity</b> (deep shadows with >70% attenuation vs. light shadows with <30% attenuation).",
        body_style
    ))
    story.append(Spacer(1, 8))

    story.append(Paragraph("7  Work Plan and Gates", h1_style))
    story.append(Paragraph(
        "Seven working weeks, four phases. Each phase ends with a concrete, pass/fail <b>Gate</b>. The next phase does not begin until the gate passes.",
        body_style
    ))
    story.append(Spacer(1, 4))

    # Phase 0 & Gate 0
    story.append(Paragraph("Phase 0 — Benchmark and literature audit (complete)", h2_style))
    gate0_items = [
        "ISTD dataset structure verified: 1,330 train / 540 test triplets located in Datasets/ directory",
        "ST-CGAN official PyTorch repository and weights located and inspected",
        "Literature reference numbers extracted and recorded (Section 4)",
        "LAB color space conversion verified against scikit-image and OpenCV conventions"
    ]
    story.append(make_gate_box("GATE 0 — PASSED", gate0_items, passed=True))
    story.append(Spacer(1, 6))

    # Phase 1 & Gate 1
    story.append(Paragraph("Phase 1 — Harness and controls (Weeks 3–4)", h2_style))
    story.append(Paragraph("Build the evaluation harness, DataLoader, and negative controls before training new models.", body_style))
    gate1_items = [
        "DataLoader verified: outputs aligned (image, mask, shadow-free) triplets at 256×256 without distortion",
        "Unprocessed input floor reproduced: S-RMSE matches 32.12 ± 0.2 on ISTD test set",
        "Zero-shadow identity control verified: clean images passed through pipeline return near-zero error",
        "Morphological penumbra/umbra extraction verified on synthetic masks"
    ]
    story.append(make_gate_box("GATE 1", gate1_items, passed=False))

    story.append(PageBreak())

    # ==================== PAGE 6 ====================
    # Phase 2 & Gate 2
    story.append(Paragraph("Phase 2 — Baseline reproduction (Weeks 4–6)", h2_style))
    story.append(Paragraph("Reproduce the published ST-CGAN baseline and establish the benchmark numbers before testing extensions.", body_style))
    gate2_items = [
        "ST-CGAN inference runs end-to-end across all 540 ISTD test images",
        "Published numbers matched within ±0.5 points (Shadow RMSE ≤ 10.8, All RMSE ≤ 7.9)",
        "Week-6 checkpoint submitted: Git repository link with running baseline script and result table",
        "Spatial error maps (penumbra vs. umbra) generated for the baseline"
    ]
    story.append(make_gate_box("GATE 2 — this is the Week-6 checkpoint", gate2_items, passed=False))
    story.append(Spacer(1, 6))

    # Phase 3 & Gate 3
    story.append(Paragraph("Phase 3 — Primary comparative experiment (Weeks 6–8)", h2_style))
    story.append(Paragraph("Train and evaluate the illumination-map model and run the complete ablation matrix (Arms A–E).", body_style))
    gate3_items = [
        "Illumination-map model (Arm D) trained to convergence under identical seed and backbone",
        "Full ablation grid evaluated on all 540 test images (Arms A, B, C, D, E)",
        "Shadow SSIM and CIE ΔE00 computed across all models",
        "Boundary-aware loss (Arm E) evaluated: confirms or refutes penumbra halo reduction"
    ]
    story.append(make_gate_box("GATE 3", gate3_items, passed=False))
    story.append(Spacer(1, 6))

    # Phase 4 & Gate 4
    story.append(Paragraph("Phase 4 — Qualitative analysis and final report (Weeks 8–9)", h2_style))
    story.append(Paragraph("Assemble the 12-scene qualitative panel, failure taxonomy, and compile the final CVPR report.", body_style))
    gate4_items = [
        "Side-by-side 12-scene qualitative panel finalized, including at least 4 clear failure cases",
        "run_all.sh regenerates all tables and figures from a clean checkout in a single command",
        "4–6 page CVPR format report written, with AI-assistance and contribution statements signed"
    ]
    story.append(make_gate_box("GATE 4", gate4_items, passed=False))
    story.append(Spacer(1, 8))

    story.append(Paragraph("8  Planned Figures", h1_style))
    story.append(Paragraph(
        "Six figures, each producible directly from the experimental pipeline. None requires experiments outside the work plan.",
        body_style
    ))
    story.append(Paragraph("<b>Fig. 1. Architecture & Formulation Comparison.</b> Dual-stream diagram showing Direct Regression (<i>I<sub>s</sub> → I<sub>free</sub></i>) versus Illumination Map Prediction (<i>I<sub>s</sub> → A, I<sub>free</sub> = I<sub>s</sub> * A</i>).", body_style))
    story.append(Paragraph("<b>Fig. 2. Spatial Error Decomposition.</b> Bar plot showing Shadow RMSE broken down into Penumbra Boundary RMSE and Umbra Interior RMSE across all model families.", body_style))
    story.append(Paragraph("<b>Fig. 3. Texture Preservation vs. RMSE.</b> Scatter plot of Shadow SSIM versus Shadow RMSE, demonstrating that models with similar RMSE exhibit vastly different texture fidelity.", body_style))

    story.append(PageBreak())

    # ==================== PAGE 7 ====================
    story.append(Paragraph("<b>Fig. 4. 12-Scene Qualitative Comparison Panel.</b> Six-column side-by-side panel (Input, Ground Truth, ST-CGAN, Pure L1, Illumination Map, Boundary-Ablated) across 12 diverse outdoor scenes.", body_style))
    story.append(Paragraph("<b>Fig. 5. High-Frequency Texture Zoom-ins.</b> Magnified crops of complex textures (grass lawn, brick paver, gravel) highlighting texture blurring in direct regression vs. crisp detail in physical relighting.", body_style))
    story.append(Paragraph("<b>Fig. 6. Failure Mode Taxonomy.</b> Visual panel documenting four distinct failure modes: (a) boundary halo seams, (b) blue chromatic color cast in deep shadow, (c) over-exposure on dark surfaces, and (d) complex occlusions.", body_style))
    story.append(Spacer(1, 8))

    story.append(Paragraph("9  Timeline", h1_style))
    time_data = [
        [Paragraph("Phase", tbl_hdr), Paragraph("Weeks", tbl_hdr), Paragraph("Ends at", tbl_hdr), Paragraph("Gate", tbl_hdr)],
        [Paragraph("0 — Benchmark audit", tbl_cell), Paragraph("before W3", tbl_cell), Paragraph("Week 3", tbl_cell), Paragraph("Passed (Gate 0)", tbl_cell)],
        [Paragraph("1 — Harness and controls", tbl_cell), Paragraph("3–4", tbl_cell), Paragraph("Week 4", tbl_cell), Paragraph("Gate 1 (Floor verified)", tbl_cell)],
        [Paragraph("2 — Baseline reproduction", tbl_cell), Paragraph("4–6", tbl_cell), Paragraph("Week 6", tbl_cell), Paragraph("Gate 2 (Midpoint checkpoint)", tbl_cell)],
        [Paragraph("3 — Comparative experiment", tbl_cell), Paragraph("6–8", tbl_cell), Paragraph("Week 8", tbl_cell), Paragraph("Gate 3 (Ablations complete)", tbl_cell)],
        [Paragraph("4 — Report and reproduction", tbl_cell), Paragraph("8–9", tbl_cell), Paragraph("Week 9", tbl_cell), Paragraph("Gate 4 (Final submission)", tbl_cell)]
    ]
    t_time = Table(time_data, colWidths=[120, 60, 60, USABLE_WIDTH - 240])
    t_time.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_NAVY),
        ('BOX', (0,0), (-1,-1), 0.8, C_NAVY),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER_BLUE),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [C_WHITE, C_LIGHT_BLUE]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_time)
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>What is dropped if the project falls behind, in this order:</b> First, the self-captured real-world slices (O6), since ISTD alone satisfies "
        "all course requirements; second, the boundary loss ablation (Arm E); third, training ST-CGAN from scratch (official pre-trained weights "
        "can be used for inference reproduction, shifting all GPU budget to the illumination model). <b>Phases 1–3 and Objectives O1–O3 are never dropped</b> "
        "— they constitute the core project.",
        body_style
    ))
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        "<b>Compute feasibility:</b> A single 8 GB GPU or free-tier Google Colab (T4) is sufficient throughout. All images are processed at 256×256. "
        "Each training run takes under 4 hours. Inference on the 540 test images takes under 2 minutes. Training scripts checkpoint every 5 epochs.",
        body_style
    ))
    story.append(Spacer(1, 8))

    story.append(Paragraph("10  Risk Register and Contingencies", h1_style))
    risk_data = [
        [Paragraph("Risk", tbl_hdr), Paragraph("Response", tbl_hdr)],
        [Paragraph("Baseline ST-CGAN does not match published RMSE", tbl_cell_bold), Paragraph("Check RGB-to-LAB conversion formula (OpenCV vs. scikit-image scale differences); verify test mask thresholding before touching network code.", tbl_cell)],
        [Paragraph("Illumination model produces boundary halo seams", tbl_cell_bold), Paragraph("Report it. This is the central research question, not a failure. Quantify the penumbra error and evaluate boundary loss (Arm E).", tbl_cell)],
        [Paragraph("Illumination model exhibits chromatic color cast", tbl_cell_bold), Paragraph("Expected physical limitation due to blue ambient skylight. Document in failure analysis as a physical property of single-map formulation.", tbl_cell)],
        [Paragraph("GPU session disconnects during training", tbl_cell_bold), Paragraph("Every script checkpoints state every 5 epochs to drive. A dropped session costs at most 15 minutes of compute.", tbl_cell)],
        [Paragraph("Time runs short before Week 9", tbl_cell_bold), Paragraph("Drop stretch goals in Section 9 order. Arms A, B, and D alone provide a complete, defensible CVPR-format paper.", tbl_cell)]
    ]
    t_risk = Table(risk_data, colWidths=[160, USABLE_WIDTH - 160])
    t_risk.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_NAVY),
        ('BOX', (0,0), (-1,-1), 0.8, C_NAVY),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER_BLUE),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [C_WHITE, C_LIGHT_BLUE]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_risk)
    story.append(Spacer(1, 6))

    story.append(Paragraph("Limitations stated up front", h2_style))
    story.append(Paragraph("• Evaluated exclusively at 256×256 resolution on the ISTD dataset. No claim is made regarding high-resolution aerial imagery.", body_style))
    story.append(Paragraph("• Ground-truth shadow masks are assumed at test time, consistent with the ISTD benchmark protocol. Joint detection is out of scope.", body_style))

    story.append(PageBreak())

    # ==================== PAGE 8 ====================
    story.append(Paragraph("• Non-Lambertian surfaces (water reflections, specular highlights, glass) violate intrinsic reflection models and are excluded.", body_style))
    story.append(Paragraph("• The study evaluates paired natural outdoor scenes. Flash photography and complex indoor multi-light shadows are excluded.", body_style))
    story.append(Spacer(1, 8))

    story.append(Paragraph("11  Expected Contributions", h1_style))
    story.append(Paragraph("<b>C1.</b> The first controlled, capacity-matched comparison between direct pixel regression and illumination-map prediction on the ISTD shadow removal benchmark.", body_style))
    story.append(Paragraph("<b>C2.</b> A novel spatial error decomposition protocol that isolates penumbra boundary halo error from umbra interior illumination error.", body_style))
    story.append(Paragraph("<b>C3.</b> Quantitative proof of the trade-off between pixel RMSE minimization and high-frequency texture preservation (SSIM) in shadow regions.", body_style))
    story.append(Paragraph("<b>C4.</b> A side-by-side 12-scene qualitative panel with an honest taxonomy of four fundamental failure modes.", body_style))
    story.append(Paragraph("<b>C5.</b> A self-contained, private Git repository with a single-command reproduction script (<i>run_all.sh</i>) regenerating all result tables.", body_style))
    story.append(Spacer(1, 8))

    story.append(Paragraph("12  Key References", h1_style))
    refs = [
        "1. Wang J., Li X., Yang J. Stacked Conditional Generative Adversarial Networks for Jointly Detecting and Removing Shadows. CVPR 2018. (The benchmark and baseline to reproduce.)",
        "2. Cunha A. et al. Dual Hierarchical Aggregation Network for Shadow Removal. CVPR 2020. (High-performance reference.)",
        "3. Le H., Samaras D. Shadow Removal via Shadow Image Decomposition. ICCV 2019. (Illumination decomposition formulation.)",
        "4. Guo R., Dai Q., Hoiem D. Paired Regions for Shadow Detection and Removal. IEEE TPAMI 2012. (Physical lighting principles.)",
        "5. Fu X. et al. Auto-Exposure Fusion for Shadow Removal. CVPR 2021. (Multi-exposure relighting concept.)",
        "6. Vasluianu F. et al. NTIRE 2023 Challenge on Image Shadow Removal. CVPRW 2023. (Evaluation protocol and metrics.)",
        "7. Reinke A. et al. Understanding metric-related pitfalls in image analysis validation. Nature Methods 2024. (Pitfalls of aggregate metrics.)",
        "8. Isola P., Zhu J.-Y., Zhou T., Efros A.A. Image-to-Image Translation with Conditional Adversarial Networks. CVPR 2017. (Pix2Pix baseline architecture.)",
        "9. Ronneberger O., Fischer P., Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015. (Backbone generator.)",
        "10. Wang Z. et al. Image Quality Assessment: From Error Visibility to Structural Similarity. IEEE TIP 2004. (SSIM metric.)"
    ]
    for r in refs:
        story.append(Paragraph(r, body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Code and tooling", h2_style))
    story.append(Paragraph("• <b>Dataset:</b> ISTD Dataset (1,870 image triplets, extracted from local archive)", body_style))
    story.append(Paragraph("• <b>Baseline Code:</b> github.com/DeepInsight-PCALab/ST-CGAN (official PyTorch reference)", body_style))
    story.append(Paragraph("• <b>Evaluation & Metrics:</b> PyTorch, torchvision, scikit-image (SSIM, LAB conversion), OpenCV, NumPy, Matplotlib", body_style))
    story.append(Paragraph("• <b>Hardware:</b> Single Google Colab T4 GPU or local RTX GPU; CPU fallback for evaluation harness", body_style))

    # Build the document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated proposal PDF: {output_path}")

if __name__ == '__main__':
    out_file = os.path.join(os.path.dirname(__file__), 'UCS532_P03_Shadow_Removal_Proposal.pdf')
    create_proposal_pdf(out_file)
