import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import nsdecls, qn

def create_proposal_docx(output_path):
    doc = docx.Document()

    # Page setup - A4 with 20mm (0.787 in) margins
    for section in doc.sections:
        section.page_width = Inches(8.27)   # 210mm
        section.page_height = Inches(11.69) # 297mm
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.787)
        section.right_margin = Inches(0.787)
        
        # Configure Header & Footer
        header = section.header
        hp = header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun1 = hp.add_run("Direct Regression vs. Illumination-Map Prediction for Natural Shadow Removal       ")
        hrun1.font.name = "Arial"
        hrun1.font.size = Pt(8)
        hrun1.font.color.rgb = RGBColor(0x50, 0x50, 0x50)

        footer = section.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        frun = fp.add_run("CS-UCS532 Sessional Open Challenge — Problem P03 Proposal")
        frun.font.name = "Arial"
        frun.font.size = Pt(7.5)
        frun.font.color.rgb = RGBColor(0x50, 0x50, 0x50)

    # Base styles
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Arial'
    normal_style.font.size = Pt(9.5)
    normal_style.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.space_after = Pt(4)

    # Color Constants (matching sample proposal)
    NAVY = "1F3864"
    LIGHT_BLUE = "EEF2F8"
    BORDER_BLUE = "C9D4E4"
    WARM_BG = "F4F1E8"
    WARM_BORDER = "C9BFA6"
    WHITE = "FFFFFF"

    # Helper: Set Cell Shading
    def set_cell_shading(cell, color_hex):
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
        cell._tc.get_or_add_tcPr().append(shading)

    # Helper: Set Cell Margins (padding)
    def set_cell_margins(cell, top=100, bottom=100, left=140, right=140):
        tcMar = parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            f'<w:top w:w="{top}" w:type="dxa"/>'
            f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
            f'<w:left w:w="{left}" w:type="dxa"/>'
            f'<w:right w:w="{right}" w:type="dxa"/>'
            f'</w:tcMar>'
        )
        cell._tc.get_or_add_tcPr().append(tcMar)

    # Helper: Set Table Borders
    def set_table_borders(table, color="C9D4E4", sz="4"):
        tblPr = table._tbl.tblPr
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:left w:val="none"/>'
            f'<w:right w:val="none"/>'
            f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:insideV w:val="none"/>'
            f'</w:tblBorders>'
        )
        tblPr.append(borders)

    # Helper: Add Heading 1
    def add_h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(12)
        run.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
        return p

    # Helper: Add Heading 2
    def add_h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
        return p

    # Helper: Callout Box (Clean fill, indented, NO border like the sample PDF!)
    def add_callout(title, text, warm=True):
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        cell = tbl.cell(0, 0)
        cell.width = Inches(6.3)
        bg = WARM_BG if warm else LIGHT_BLUE
        set_cell_shading(cell, bg)
        set_cell_margins(cell, top=120, bottom=120, left=180, right=180)
        
        # Remove borders completely
        tcPr = cell._tc.get_or_add_tcPr()
        borders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:top w:val="none"/>'
            f'<w:left w:val="none"/>'
            f'<w:bottom w:val="none"/>'
            f'<w:right w:val="none"/>'
            f'</w:tcBorders>'
        )
        tcPr.append(borders)

        cp = cell.paragraphs[0]
        cp.paragraph_format.space_after = Pt(3)
        crun_title = cp.add_run(title)
        crun_title.bold = True
        crun_title.font.size = Pt(9.5)
        crun_title.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

        cp_body = cell.add_paragraph()
        cp_body.paragraph_format.space_after = Pt(0)
        crun_body = cp_body.add_run(text)
        crun_body.font.size = Pt(8.8)
        crun_body.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
        
        # Spacer paragraph after table
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)

    # Helper: Gate Box
    def add_gate_box(title, items, passed=False):
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        cell = tbl.cell(0, 0)
        cell.width = Inches(6.5)
        bg = WARM_BG if passed else LIGHT_BLUE
        border_c = WARM_BORDER if passed else BORDER_BLUE
        set_cell_shading(cell, bg)
        set_cell_margins(cell, top=120, bottom=120, left=180, right=180)

        tcPr = cell._tc.get_or_add_tcPr()
        borders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_c}"/>'
            f'<w:left w:val="single" w:sz="6" w:space="0" w:color="{border_c}"/>'
            f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{border_c}"/>'
            f'<w:right w:val="single" w:sz="6" w:space="0" w:color="{border_c}"/>'
            f'</w:tcBorders>'
        )
        tcPr.append(borders)

        cp = cell.paragraphs[0]
        cp.paragraph_format.space_after = Pt(3)
        crun_title = cp.add_run(title)
        crun_title.bold = True
        crun_title.font.size = Pt(9.5)
        crun_title.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

        for item in items:
            p_item = cell.add_paragraph()
            p_item.paragraph_format.space_after = Pt(1)
            sym = "✓ " if passed else "■ "
            r_sym = p_item.add_run(sym)
            r_sym.bold = True
            r_sym.font.size = Pt(8.5)
            r_text = p_item.add_run(item)
            r_text.font.size = Pt(8.5)

        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)

    # Helper: Build Styled Table
    def add_styled_table(headers, rows_data, col_widths):
        tbl = doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        set_table_borders(tbl, BORDER_BLUE, "4")

        # Header Row
        hdr_row = tbl.rows[0]
        for idx, (h_text, w) in enumerate(zip(headers, col_widths)):
            c = hdr_row.cells[idx]
            c.width = Inches(w)
            set_cell_shading(c, NAVY)
            set_cell_margins(c, top=80, bottom=80, left=120, right=120)
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(h_text)
            run.bold = True
            run.font.size = Pt(8.5)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        # Data Rows
        for r_idx, r_data in enumerate(rows_data):
            row = tbl.rows[r_idx + 1]
            bg = LIGHT_BLUE if (r_idx % 2 == 1) else WHITE
            for c_idx, val in enumerate(r_data):
                c = row.cells[c_idx]
                c.width = Inches(col_widths[c_idx])
                set_cell_shading(c, bg)
                set_cell_margins(c, top=60, bottom=60, left=100, right=100)
                p = c.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                run = p.add_run(str(val))
                run.font.size = Pt(8.2)
                run.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
                if c_idx == 0:
                    run.bold = True

        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)

    # ==================== DOCUMENT CONTENT ====================

    # Title & Subtitle
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(2)
    r_title = p_title.add_run("Direct Regression vs. Illumination-Map Prediction for Natural Shadow Removal")
    r_title.bold = True
    r_title.font.size = Pt(15)
    r_title.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(10)
    r_sub = p_sub.add_run("Does Physical Formulation Prevent Texture Loss and Boundary Halos on the ISTD Benchmark?")
    r_sub.italic = True
    r_sub.font.size = Pt(10.5)
    r_sub.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)

    # Meta-table at Top
    meta_headers = ["Field", "Description"]
    meta_data = [
        ["Problem", "P03 — Shadow Removal for Natural Images [Challenging]"],
        ["Datasets", "ISTD (primary, 1,870 triplets: 1,330 train / 540 test); self-captured outdoor scenes (transfer check)"],
        ["Scale", "1,870 image triplets (shadow image, binary mask, shadow-free ground truth) at 256×256 standard resolution"],
        ["Source model", "ST-CGAN (Wang et al. CVPR 2018); U-Net direct regression vs. illumination map"],
        ["Reproduction target", "ST-CGAN published ISTD test set numbers: Shadow RMSE ≤ 10.33, All RMSE ≤ 7.47 (LAB color space)"],
        ["Deliverable", "UCS532 sessional report, CVPR format; one-command reproduction script"],
        ["Duration", "7 weeks (Week 3 to Week 9); checkpoint at Week 6"]
    ]
    # Custom meta table
    tbl_meta = doc.add_table(rows=len(meta_data), cols=2)
    tbl_meta.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_meta.autofit = False
    set_table_borders(tbl_meta, BORDER_BLUE, "4")
    for idx, (fld, val) in enumerate(meta_data):
        row = tbl_meta.rows[idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Inches(1.4)
        c1.width = Inches(5.1)
        set_cell_shading(c0, NAVY)
        set_cell_shading(c1, LIGHT_BLUE)
        set_cell_margins(c0, top=60, bottom=60, left=100, right=100)
        set_cell_margins(c1, top=60, bottom=60, left=100, right=100)
        
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(fld)
        r0.bold = True
        r0.font.size = Pt(8.5)
        r0.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(val)
        r1.font.size = Pt(8.2)
        r1.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
        if idx == 0:
            r1.bold = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(6)

    # 1. Motivation and Central Idea
    add_h1("1  Motivation and Central Idea")
    p1 = doc.add_paragraph(
        "Shadows are ubiquitous in outdoor natural scenes, formed whenever scene geometry occludes direct illumination. "
        "While shadows provide human observers with depth cues, they severely corrupt downstream computer vision tasks: object detectors "
        "hallucinate spurious contours, semantic segmentation confuses shadow regions with dark-toned categories, and optical tracking fails. "
        "Shadow removal aims to eliminate cast shadows and restore the underlying surface to its appearance under ambient daylight, "
        "recovering fine texture and global illumination consistency. The benchmark that defined deep shadow removal is the ISTD dataset "
        "(Wang et al., CVPR 2018), where methods are universally ranked by Root Mean Squared Error (RMSE) in the LAB color space."
    )

    callout_eval = (
        "The literature has bifurcated into two divergent modelling philosophies: direct pixel regression "
        "(e.g., ST-CGAN, DHAN), where deep networks directly synthesize shadow-free RGB pixels via L1/RMSE minimization, and "
        "illumination-map prediction (physics-based decomposition), where the network predicts a spatial relighting map "
        "I_free = I_s * A. While direct regression minimizes pixel loss, it routinely washes out high-frequency surface "
        "textures (grass, gravel, wood grain) and generates noticeable penumbra 'halos'. Illumination mapping theoretically guarantees texture "
        "preservation, but struggles when ambient skylight introduces chromatic tint. Crucially, the standard aggregate RMSE metric completely "
        "obscures these trade-offs. A model that erases texture but matches mean patch brightness scores identical to a model that preserves "
        "texture but has a slight color tint. Furthermore, aggregate numbers conceal whether errors concentrate at penumbra boundaries or in "
        "the umbra interior."
    )
    add_callout("The problem with current evaluation.", callout_eval, warm=True)

    p2 = doc.add_paragraph(
        "Recent benchmarks in medical and restoration imaging demonstrate that pixel-level fidelity metrics correlate poorly with "
        "structural integrity. In shadow removal, an unprincipled regression network can hallucinate synthetic textures or over-smooth "
        "fine details while achieving low RMSE. Conversely, illumination-guided models enforce physical plausibility by treating the shadow "
        "image as an attenuated signal rather than a corrupted canvas to be repainted from scratch. What the field lacks is a clean, "
        "controlled comparison that isolates the formulation choice under identical capacity."
    )

    callout_idea = (
        "Rather than proposing an uninterpretable new architecture, this study performs a controlled comparative investigation "
        "between direct regression and explicit illumination-map prediction on the ISTD benchmark under matched backbone capacity. "
        "We ask: Does predicting an illumination map provide superior texture preservation and boundary fidelity over direct "
        "regression, and where do both approaches fundamentally break down? We decouple errors into penumbra boundary error "
        "versus umbra interior error, providing the first spatial diagnostic of shadow removal failure modes."
    )
    add_callout("The central idea of this proposal.", callout_idea, warm=True)

    # 2. Objectives
    add_h1("2  Objectives")
    add_h2("Primary objectives")
    doc.add_paragraph("O1  Reproduce the published ST-CGAN baseline faithfully on the official ISTD test set (540 images) and confirm the evaluation pipeline against published numbers (Shadow RMSE ≤ 10.33, All RMSE ≤ 7.47).")
    doc.add_paragraph("O2  Implement and benchmark two capacity-matched pipelines: Family A (Direct Pixel Regression) vs. Family B (Explicit Illumination-Map Prediction) under identical training protocols and random seeds.")
    doc.add_paragraph("O3  Disentangle spatial errors into penumbra boundary error (within a 5-pixel morphological margin) versus umbra interior error, determining whether boundary halos dominate the residual.")

    add_h2("Secondary objectives")
    doc.add_paragraph("O4  Quantify high-frequency texture preservation using gradient-domain error and shadow-region SSIM, measuring texture loss independently from low-frequency luminance errors.")
    doc.add_paragraph("O5  Measure color constancy and chromaticity shift using CIE ΔE00 between restored shadow patches and adjoining non-shadow reference areas.")
    doc.add_paragraph("O6  Stress-test both models on 20 self-captured, unconstrained outdoor scenes to establish a 12-scene qualitative panel documenting failure modes across both families.")

    obj_headers = ["Objective", "Why it is not already answered in the literature"]
    obj_rows = [
        ["O1", "Published repositories use differing color conversions and pre-processing; a verified single-command reproduction is rarely documented."],
        ["O2", "Papers proposing illumination methods change the backbone, losses, and data augmentations simultaneously, confounding formulation with capacity."],
        ["O3", "Standard papers report single aggregate numbers (S-RMSE, All-RMSE). The boundary vs. interior breakdown is never reported, hiding edge halo artifacts."],
        ["O4", "RMSE heavily penalizes slight brightness differences but is blind to complete high-frequency texture erasure; texture-specific metrics are absent from standard leaderboards."],
        ["O5", "Standard LAB RMSE aggregates L*, a*, and b* indiscriminately, masking noticeable chromatic tints beneath the dominant luminance error."],
        ["O6", "Papers cherry-pick flattering examples from ISTD. Honest, uncurated stress-testing across diverse real-world textures and lighting conditions is missing."]
    ]
    add_styled_table(obj_headers, obj_rows, [0.9, 5.6])

    # 3. Novelty
    add_h1("3  Novelty")
    doc.add_paragraph(
        "The novelty is not an over-engineered network architecture, but a rigorous, controlled experimental design "
        "that isolates the exact mechanism of shadow removal:"
    )
    doc.add_paragraph("N1. Capacity-controlled formulation benchmark. Direct regression and illumination-map prediction are evaluated under an identical backbone (U-Net generator), isolating whether physical formulation alone prevents texture degradation.")
    doc.add_paragraph("N2. Spatial error stratification (Penumbra vs. Umbra). A morphological boundary operator decouples edge-transition halo error from core-illumination error, providing the first spatial taxonomy of where each paradigm fails.")
    doc.add_paragraph("N3. Dual-domain fidelity metrics. In addition to standard LAB RMSE, we measure high-frequency SSIM and CIE ΔE00, exposing whether low RMSE was purchased at the expense of smoothed textures or altered chromaticity.")
    doc.add_paragraph("N4. Pre-declared expected direction. We pre-register expected model behaviors before running tests. If the physical model does not outperform regression on texture, we report that finding with causal analysis.")
    doc.add_paragraph("N5. Mandatory negative controls. Zero-shadow identity tests and inverted-mask controls are built into the test harness before trusting any benchmark numbers.")

    # 4. Data and Reference Numbers
    add_h1("4  Data and Reference Numbers: What Has Been Verified")
    doc.add_paragraph("The dataset and reference figures were verified from the published ISTD benchmark and the local archive before this proposal was finalized.")

    inv_headers = ["Asset", "Structure", "Role"]
    inv_rows = [
        ["ISTD Dataset", "1,870 triplets (1,330 train / 540 test). Each triplet contains: shadow image, binary mask, shadow-free image.", "Primary benchmark for training and quantitative evaluation."],
        ["ISTD Test Split", "540 held-out triplets spanning diverse backgrounds (concrete, brick, grass, wood, stone).", "Official test set for reproduction and benchmark tables."],
        ["Real-World Slices", "20 self-captured outdoor images under natural sunlight with varied shadow softness.", "Qualitative generalisation test and failure panel."]
    ]
    add_styled_table(inv_headers, inv_rows, [1.3, 3.2, 2.0])

    add_h2("Published reference numbers to be matched (ISTD Test Set, LAB Color Space RMSE)")
    ref_headers = ["Method", "Shadow RMSE", "Non-Shadow RMSE", "All RMSE", "Role in this study"]
    ref_rows = [
        ["Input (Unprocessed)", "32.12", "6.76", "10.97", "Floor reference. Any method scoring above 32.12 is doing harm."],
        ["ST-CGAN (Wang et al. 2018)", "10.33", "6.93", "7.47", "Primary reproduction target (O1)"],
        ["Parametric Relighting (2019)", "9.70", "6.50", "7.00", "Illumination-based reference point in literature."],
        ["DHAN (Cunha et al. 2020)", "8.14", "6.04", "6.37", "Upper literature reference; not re-implemented."]
    ]
    add_styled_table(ref_headers, ref_rows, [1.8, 1.0, 1.1, 0.9, 1.7])

    doc.add_paragraph(
        "Two immediate observations shape our evaluation protocol. First, the unprocessed non-shadow RMSE is 6.76, meaning that even a perfect "
        "shadow-removal method that touches non-shadow pixels risks degrading overall image quality. Second, the published ST-CGAN achieves "
        "10.33 in the shadow region, reducing error by ~68% over the input. Matching this number confirms our data loader and color-space conversion "
        "before any novel claims are made."
    )

    add_h2("Three structural properties that constrain the design")
    doc.add_paragraph("Fixed 256×256 standard resolution. All ISTD papers train and report on 256×256 crops/rescalings. Adhering to this eliminates resolution as a confounding variable and ensures training converges rapidly on a single free-tier GPU.")
    doc.add_paragraph("Mask availability at test time. The standard ISTD benchmark protocol provides ground-truth shadow masks at test time. To isolate the restoration mechanism from shadow detection errors, both models receive the ground-truth mask, exactly matching the challenge specification.")
    doc.add_paragraph("Seven weeks is the binding constraint. Rather than training an oversized vision transformer for 200 epochs, we use a compact U-Net backbone (~12M parameters). This trains in ~4 hours per run on a single T4 GPU, allowing multiple seeds and complete ablation coverage.")

    # 5. Methods
    add_h1("5  Methods")
    add_h2("5.1 What the system outputs")
    doc.add_paragraph(
        "For each test image, the harness emits four outputs: (1) the restored shadow-free image I_free, (2) the predicted illumination map A "
        "or direct residual, (3) a pixel-wise LAB error map, and (4) an evaluation vector: [RMSE_shadow, RMSE_non-shadow, "
        "RMSE_all, RMSE_penumbra, RMSE_umbra, SSIM_shadow, ΔE00]."
    )

    add_h2("5.2 Method families to be compared")
    fam_headers = ["#", "Family", "Formulation", "Why it is included"]
    fam_rows = [
        ["a", "Unprocessed Input", "I_free = I_s", "The floor. Any method scoring worse is doing harm."],
        ["b", "Direct Regression (ST-CGAN)", "I_s, M → I_free", "The standard supervised baseline to reproduce (O1)."],
        ["c", "Illumination Map (Physical)", "I_s, M → A, I_free = I_s * A", "Physically constrained formulation preserving textures (O2)."],
        ["d", "Boundary-Regularised (Stretch)", "Family c + L_bound", "Tests if edge gradient loss eliminates penumbra halos."]
    ]
    add_styled_table(fam_headers, fam_rows, [0.4, 1.8, 1.8, 2.5])

    add_h2("5.3 Operationalising the Penumbra vs. Umbra Split")
    doc.add_paragraph(
        "To decouple edge halo artifacts from core lighting errors, we define a morphological boundary operator on the binary shadow mask M. "
        "With structuring element k (disk of radius r = 5 pixels):\n"
        "    • Penumbra (boundary) region: P = dilate(M, k) \\ erode(M, k)\n"
        "    • Umbra (interior) region: U = erode(M, k)\n"
        "Metrics are computed separately over P and U. This allows us to prove whether illumination mapping confines errors to "
        "the boundary while maintaining pristine interior reconstructions."
    )

    add_h2("5.4 Candidate diagnostics (All label-free at deployment)")
    diag_headers = ["#", "Diagnostic Metric", "Mathematical Definition", "Rationale"]
    diag_rows = [
        ["d1", "Penumbra RMSE", "RMSE over pixels in P", "Directly quantifies boundary halo artifacts and seam visibility."],
        ["d2", "Umbra RMSE", "RMSE over pixels in U", "Measures core relighting accuracy without boundary interference."],
        ["d3", "Shadow-Region SSIM", "Structural similarity over M", "Direct measure of high-frequency surface texture preservation."],
        ["d4", "CIE ΔE00", "Color difference in shadow zone", "Exposes chromatic color casts caused by ambient skylight."],
        ["d5", "Identity Drift", "RMSE over non-shadow pixels", "Measures whether the model undesirably edits clean background."]
    ]
    add_styled_table(diag_headers, diag_rows, [0.4, 1.6, 1.8, 2.7])

    add_h2("5.5 Ablation — this is the actual experiment (O2, O4)")
    abl_headers = ["Arm", "What is compared / updated", "Question it answers"]
    abl_rows = [
        ["A", "Unprocessed Input (Floor)", "What is the input degradation floor? (Benchmark anchor)"],
        ["B", "Direct Regression (ST-CGAN baseline)", "Does our pipeline match published literature numbers? (O1)"],
        ["C", "Direct Regression without GAN loss (Pure L1)", "How much does the discriminator contribute to texture sharpness?"],
        ["D", "Illumination Map Prediction (Physical Relighting)", "Does explicit illumination scaling outperform direct regression? (O2)"],
        ["E", "Illumination Map + Penumbra Boundary Loss", "Can boundary-weighted gradient loss eliminate halo seams? (O3)"]
    ]
    add_styled_table(abl_headers, abl_rows, [0.6, 2.7, 3.2])

    # 6. Evaluation Protocol
    add_h1("6  Evaluation Protocol")
    add_h2("6.1 Metrics")
    met_headers = ["Metric", "Definition", "Why it is included"]
    met_rows = [
        ["LAB RMSE (S, NS, All)", "Root mean squared error in CIELAB", "The universal ISTD benchmark metric; required for all comparisons."],
        ["Penumbra / Umbra RMSE", "RMSE evaluated on P and U regions", "Decouples edge halo errors from core surface illumination."],
        ["Shadow SSIM", "Structural similarity within shadow mask", "Evaluates preservation of high-frequency surface textures."],
        ["CIE ΔE00", "Perceptual color difference formula", "Measures chromatic shifts and ambient light discoloration."]
    ]
    add_styled_table(met_headers, met_rows, [1.8, 2.2, 2.5])

    add_h2("6.2 The primary analysis (O2, O3)")
    pre_dir_text = (
        "We hypothesize that: (1) Arm D (Illumination Map) will achieve superior shadow SSIM (≥ 0.03 gain) and lower umbra RMSE than "
        "Arm B (Direct Regression), because scaling existing pixels preserves true ground texture. (2) However, Arm D will exhibit a "
        "higher penumbra boundary RMSE (visible halo) due to hard mask boundaries, unless regularized by Arm E. (3) Direct regression will "
        "introduce non-zero drift in clean non-shadow regions (NS-RMSE > 6.76), whereas illumination mapping achieves zero drift by construction. "
        "If the illumination model fails on SSIM, we report that as a negative result and analyze whether high-order ambient reflections break the formulation."
    )
    add_callout("Pre-declared expected direction.", pre_dir_text, warm=False)

    add_h2("6.3 Splits, and an honest statement about held-out evaluation")
    doc.add_paragraph(
        "Splits are strictly fixed to the official ISTD partition: 1,330 training triplets and 540 test triplets. No training image or test image "
        "shares a scene. All hyper-parameters (learning rates, loss weights λ) are tuned on a 100-image development slice carved from the training "
        "set; the 540 test images are evaluated only after models are frozen. Fixed random seeds (seed=42) are applied across all PyTorch and CUDA runs."
    )

    add_h2("6.4 Mandatory negative controls")
    doc.add_paragraph("1. Zero-shadow identity control. Pass clean, shadow-free ground truth images with empty masks (M = 0) through both networks. The output must match the input bit-for-bit (RMSE = 0.0). A model that alters clean images is corrupting scene geometry.")
    doc.add_paragraph("2. Inverted-mask control. Pass shadow images with inverted masks (1 - M). The model must catastrophically degrade, confirming that spatial conditioning drives the restoration rather than unconditioned image priors.")
    doc.add_paragraph("3. Input floor verification. Running our metric script on unprocessed inputs must reproduce published floor values (S-RMSE = 32.12, All-RMSE = 10.97) within ±0.2 points, ensuring metric correctness before any model is evaluated.")
    doc.add_paragraph("4. Resolution scaling control. Verify that resizing inputs does not distort the aspect ratio or misalign the shadow mask with ground truth boundaries.")

    add_h2("6.5 Mandatory stratified reporting")
    doc.add_paragraph(
        "Every headline table will report results stratified along three axes: (i) by spatial zone (penumbra boundary vs. umbra interior); "
        "(ii) by surface material (vegetation/grass, concrete/road, masonry/brick), since high-frequency textures stress direct regression most; "
        "and (iii) by shadow intensity (deep shadows with >70% attenuation vs. light shadows with <30% attenuation)."
    )

    # 7. Work Plan and Gates
    add_h1("7  Work Plan and Gates")
    doc.add_paragraph("Seven working weeks, four phases. Each phase ends with a concrete, pass/fail Gate. The next phase does not begin until the gate passes.")

    add_h2("Phase 0 — Benchmark and literature audit (complete)")
    gate0_items = [
        "ISTD dataset structure verified: 1,330 train / 540 test triplets located in Datasets/ directory",
        "ST-CGAN official PyTorch repository and weights located and inspected",
        "Literature reference numbers extracted and recorded (Section 4)",
        "LAB color space conversion verified against scikit-image and OpenCV conventions"
    ]
    add_gate_box("GATE 0 — PASSED", gate0_items, passed=True)

    add_h2("Phase 1 — Harness and controls (Weeks 3–4)")
    doc.add_paragraph("Build the evaluation harness, DataLoader, and negative controls before training new models.")
    gate1_items = [
        "DataLoader verified: outputs aligned (image, mask, shadow-free) triplets at 256×256 without distortion",
        "Unprocessed input floor reproduced: S-RMSE matches 32.12 ± 0.2 on ISTD test set",
        "Zero-shadow identity control verified: clean images passed through pipeline return near-zero error",
        "Morphological penumbra/umbra extraction verified on synthetic masks"
    ]
    add_gate_box("GATE 1", gate1_items, passed=False)

    add_h2("Phase 2 — Baseline reproduction (Weeks 4–6)")
    doc.add_paragraph("Reproduce the published ST-CGAN baseline and establish the benchmark numbers before testing extensions.")
    gate2_items = [
        "ST-CGAN inference runs end-to-end across all 540 ISTD test images",
        "Published numbers matched within ±0.5 points (Shadow RMSE ≤ 10.8, All RMSE ≤ 7.9)",
        "Week-6 checkpoint submitted: Git repository link with running baseline script and result table",
        "Spatial error maps (penumbra vs. umbra) generated for the baseline"
    ]
    add_gate_box("GATE 2 — this is the Week-6 checkpoint", gate2_items, passed=False)

    add_h2("Phase 3 — Primary comparative experiment (Weeks 6–8)")
    doc.add_paragraph("Train and evaluate the illumination-map model and run the complete ablation matrix (Arms A–E).")
    gate3_items = [
        "Illumination-map model (Arm D) trained to convergence under identical seed and backbone",
        "Full ablation grid evaluated on all 540 test images (Arms A, B, C, D, E)",
        "Shadow SSIM and CIE ΔE00 computed across all models",
        "Boundary-aware loss (Arm E) evaluated: confirms or refutes penumbra halo reduction"
    ]
    add_gate_box("GATE 3", gate3_items, passed=False)

    add_h2("Phase 4 — Qualitative analysis and final report (Weeks 8–9)")
    doc.add_paragraph("Assemble the 12-scene qualitative panel, failure taxonomy, and compile the final CVPR report.")
    gate4_items = [
        "Side-by-side 12-scene qualitative panel finalized, including at least 4 clear failure cases",
        "run_all.sh regenerates all tables and figures from a clean checkout in a single command",
        "4–6 page CVPR format report written, with AI-assistance and contribution statements signed"
    ]
    add_gate_box("GATE 4", gate4_items, passed=False)

    # 8. Planned Figures
    add_h1("8  Planned Figures")
    doc.add_paragraph("Six figures, each producible directly from the experimental pipeline. None requires experiments outside the work plan.")
    doc.add_paragraph("Fig. 1. Architecture & Formulation Comparison. Dual-stream diagram showing Direct Regression (I_s → I_free) versus Illumination Map Prediction (I_s → A, I_free = I_s * A).")
    doc.add_paragraph("Fig. 2. Spatial Error Decomposition. Bar plot showing Shadow RMSE broken down into Penumbra Boundary RMSE and Umbra Interior RMSE across all model families.")
    doc.add_paragraph("Fig. 3. Texture Preservation vs. RMSE. Scatter plot of Shadow SSIM versus Shadow RMSE, demonstrating that models with similar RMSE exhibit vastly different texture fidelity.")
    doc.add_paragraph("Fig. 4. 12-Scene Qualitative Comparison Panel. Six-column side-by-side panel (Input, Ground Truth, ST-CGAN, Pure L1, Illumination Map, Boundary-Ablated) across 12 diverse outdoor scenes.")
    doc.add_paragraph("Fig. 5. High-Frequency Texture Zoom-ins. Magnified crops of complex textures (grass lawn, brick paver, gravel) highlighting texture blurring in direct regression vs. crisp detail in physical relighting.")
    doc.add_paragraph("Fig. 6. Failure Mode Taxonomy. Visual panel documenting four distinct failure modes: (a) boundary halo seams, (b) blue chromatic color cast in deep shadow, (c) over-exposure on dark surfaces, and (d) complex occlusions.")

    # 9. Timeline
    add_h1("9  Timeline")
    time_headers = ["Phase", "Weeks", "Ends at", "Gate"]
    time_rows = [
        ["0 — Benchmark audit", "before W3", "Week 3", "Passed (Gate 0)"],
        ["1 — Harness and controls", "3–4", "Week 4", "Gate 1 (Floor verified)"],
        ["2 — Baseline reproduction", "4–6", "Week 6", "Gate 2 (Midpoint checkpoint)"],
        ["3 — Comparative experiment", "6–8", "Week 8", "Gate 3 (Ablations complete)"],
        ["4 — Report and reproduction", "8–9", "Week 9", "Gate 4 (Final submission)"]
    ]
    add_styled_table(time_headers, time_rows, [1.8, 1.2, 1.2, 2.3])

    doc.add_paragraph(
        "What is dropped if the project falls behind, in this order: First, the self-captured real-world slices (O6), since ISTD "
        "alone satisfies all course requirements; second, the boundary loss ablation (Arm E); third, training ST-CGAN from scratch "
        "(official pre-trained weights can be used for inference reproduction, shifting all GPU budget to the illumination model). "
        "Phases 1–3 and Objectives O1–O3 are never dropped — they constitute the core project."
    )
    doc.add_paragraph(
        "Compute feasibility: A single 8 GB GPU or free-tier Google Colab (T4) is sufficient throughout. All images are processed at 256×256. "
        "Each training run takes under 4 hours. Inference on the 540 test images takes under 2 minutes. Training scripts checkpoint every 5 epochs."
    )

    # 10. Risk Register and Contingencies
    add_h1("10  Risk Register and Contingencies")
    risk_headers = ["Risk", "Response"]
    risk_rows = [
        ["Baseline ST-CGAN does not match published RMSE", "Check RGB-to-LAB conversion formula (OpenCV vs. scikit-image scale differences); verify test mask thresholding before touching network code."],
        ["Illumination model produces boundary halo seams", "Report it. This is the central research question, not a failure. Quantify the penumbra error and evaluate boundary loss (Arm E)."],
        ["Illumination model exhibits chromatic color cast", "Expected physical limitation due to blue ambient skylight. Document in failure analysis as a physical property of single-map formulation."],
        ["GPU session disconnects during training", "Every script checkpoints state every 5 epochs to drive. A dropped session costs at most 15 minutes of compute."],
        ["Time runs short before Week 9", "Drop stretch goals in Section 9 order. Arms A, B, and D alone provide a complete, defensible CVPR-format paper."]
    ]
    add_styled_table(risk_headers, risk_rows, [2.3, 4.2])

    add_h2("Limitations stated up front")
    doc.add_paragraph("• Evaluated exclusively at 256×256 resolution on the ISTD dataset. No claim is made regarding high-resolution aerial imagery.")
    doc.add_paragraph("• Ground-truth shadow masks are assumed at test time, consistent with the ISTD benchmark protocol. Joint detection is out of scope.")
    doc.add_paragraph("• Non-Lambertian surfaces (water reflections, specular highlights, glass) violate intrinsic reflection models and are excluded.")
    doc.add_paragraph("• The study evaluates paired natural outdoor scenes. Flash photography and complex indoor multi-light shadows are excluded.")

    # 11. Expected Contributions
    add_h1("11  Expected Contributions")
    doc.add_paragraph("C1. The first controlled, capacity-matched comparison between direct pixel regression and illumination-map prediction on the ISTD shadow removal benchmark.")
    doc.add_paragraph("C2. A novel spatial error decomposition protocol that isolates penumbra boundary halo error from umbra interior illumination error.")
    doc.add_paragraph("C3. Quantitative proof of the trade-off between pixel RMSE minimization and high-frequency texture preservation (SSIM) in shadow regions.")
    doc.add_paragraph("C4. A side-by-side 12-scene qualitative panel with an honest taxonomy of four fundamental failure modes.")
    doc.add_paragraph("C5. A self-contained, private Git repository with a single-command reproduction script (run_all.sh) regenerating all result tables.")

    # 12. Key References
    add_h1("12  Key References")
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
        doc.add_paragraph(r)

    add_h2("Code and tooling")
    doc.add_paragraph("• Dataset: ISTD Dataset (1,870 image triplets, extracted from local archive)")
    doc.add_paragraph("• Baseline Code: github.com/DeepInsight-PCALab/ST-CGAN (official PyTorch reference)")
    doc.add_paragraph("• Evaluation & Metrics: PyTorch, torchvision, scikit-image (SSIM, LAB conversion), OpenCV, NumPy, Matplotlib")
    doc.add_paragraph("• Hardware: Single Google Colab T4 GPU or local RTX GPU; CPU fallback for evaluation harness")

    doc.save(output_path)
    print(f"Successfully created Word document: {output_path}")

if __name__ == '__main__':
    out_docx = os.path.join(os.path.dirname(__file__), 'UCS532_P03_Shadow_Removal_Proposal.docx')
    create_proposal_docx(out_docx)
