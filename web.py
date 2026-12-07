# Goal: Build a UI to upload architectural floor plans and visualize detected walls with metrics. Provide real-time feedback on wall geometry, detection accuracy, and benchmarking against ground truth.
from __future__ import annotations

from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from wall_detection import analyze_walls, compare_masks, detect_ground_truth, make_overlay
from widgets import render_metrics

MAX_IMAGE_DIMENSION = 1800
SUPPORTED_IMAGE_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]


def _read_uploaded_image(file_bytes: bytes) -> tuple[Image.Image, tuple[int, int]]:
    with Image.open(BytesIO(file_bytes)) as source:
        image = ImageOps.exif_transpose(source)
        original_size = image.size
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            image = Image.alpha_composite(background, rgba)
        image = image.convert("RGB")

        if max(image.size) > MAX_IMAGE_DIMENSION:
            ratio = MAX_IMAGE_DIMENSION / max(image.size)
            size = (round(image.width * ratio), round(image.height * ratio))
            image = image.resize(size, Image.Resampling.LANCZOS)
        return image.copy(), original_size


def _format_score(score: float | None) -> str:
    return "N/A" if score is None else f"{score:.1%}"


def main() -> None:
    st.set_page_config(
        page_title="WallScope | Floor plan analysis",
        page_icon="📐",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        .stApp, [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(ellipse at 75% 4%, rgba(19, 122, 151, .20), transparent 34%),
                radial-gradient(ellipse at 7% 26%, rgba(124, 58, 237, .13), transparent 32%),
                #080b14;
            color: #edf4ff;
        }
        [data-testid="stHeader"] { background: rgba(8, 11, 20, .72); }
        [data-testid="stMain"] { background: transparent; }
        .block-container { padding-top: 2rem; padding-bottom: 4rem; max-width: 1440px; }
        .stApp, .stApp p, .stApp label, .stApp li, .stApp [data-testid="stMarkdownContainer"] {
            color: #d7e1f1;
        }
        .stApp h1, .stApp h2, .stApp h3 { color: #f5f8ff; letter-spacing: -.035em; }
        [data-testid="stSidebar"] {
            background: linear-gradient(165deg, #121a2b 0%, #0c1220 56%, #101022 100%);
            border-right: 1px solid rgba(135, 157, 190, .16);
        }
        [data-testid="stSidebar"] * { color: #e5edfc; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #9eacc2;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(20, 30, 48, .96), rgba(13, 19, 32, .94));
            border: 1px solid rgba(132, 159, 195, .18);
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 12px 30px rgba(0, 0, 0, .18);
            min-height: 112px;
        }
        [data-testid="stMetricLabel"] { color: #9eacc2 !important; }
        [data-testid="stMetricValue"] { color: #f4f8ff !important; }
        [data-testid="stMetricDelta"] { color: #57e6ce !important; }
        [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #26334a; }
        [data-baseweb="tab"] { color: #9eacc2 !important; }
        [data-baseweb="tab"][aria-selected="true"] {
            color: #63efdc !important;
            border-bottom-color: #29d9c2 !important;
        }
        [data-testid="stFileUploader"] section {
            background: rgba(20, 30, 48, .72);
            border: 1px dashed rgba(102, 225, 214, .42);
            border-radius: 14px;
        }
        [data-testid="stFileUploader"] button, .stButton button {
            color: #eafcff !important;
            background: linear-gradient(100deg, #087f8c, #6752d9) !important;
            border: 0 !important;
            border-radius: 10px !important;
        }
        [data-testid="stSlider"] [role="slider"] { background: #5de8d4; }
        [data-testid="stAlert"] {
            background: rgba(20, 34, 52, .9);
            border: 1px solid rgba(102, 225, 214, .24);
            border-radius: 14px;
        }
        [data-testid="stImage"] img {
            border: 1px solid rgba(132, 159, 195, .2);
            border-radius: 16px;
        }
        .hero-panel {
            position: relative; overflow: hidden; margin: .5rem 0 2.2rem;
            padding: 2.1rem 2.4rem; border-radius: 24px;
            background: linear-gradient(115deg, rgba(17, 35, 54, .97), rgba(26, 22, 52, .94));
            border: 1px solid rgba(107, 227, 216, .28);
            box-shadow: 0 24px 70px rgba(0, 0, 0, .32);
        }
        .hero-panel:after {
            content: ""; position: absolute; width: 250px; height: 250px; right: 7%; top: -125px;
            border: 1px solid rgba(93, 232, 212, .25); border-radius: 50%;
            box-shadow: 0 0 0 28px rgba(93, 232, 212, .035), 0 0 0 58px rgba(93, 232, 212, .025);
        }
        .hero-kicker { color: #64ead8; font-size: .74rem; font-weight: 800;
                       letter-spacing: .18em; text-transform: uppercase; }
        .hero-panel h1 { margin: .8rem 0 .45rem; color: #f4f8ff;
                         font-size: clamp(2.2rem, 5vw, 3.7rem); line-height: 1.05; }
        .hero-panel p { max-width: 720px; margin: 0; color: #aebbd0; font-size: 1.02rem; }
        .hero-badge { display: inline-block; margin-top: 1.35rem; padding: .45rem .8rem;
                      color: #b7fff2; background: rgba(34, 211, 191, .1);
                      border: 1px solid rgba(93, 232, 212, .28); border-radius: 999px;
                      font-size: .78rem; font-weight: 700; }
        @media (max-width: 700px) {
            .hero-panel { padding: 1.5rem; border-radius: 18px; }
            .block-container { padding-left: 1rem; padding-right: 1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## 📐 WallScope")
        st.caption("Architectural plan analysis")
        st.divider()
        plan_file = st.file_uploader(
            "Upload a floor plan",
            type=SUPPORTED_IMAGE_TYPES,
            help="Use a clear raster image. Large images are resized for responsive analysis.",
        )
        ground_truth_file = st.file_uploader(
            "Ground-truth wall mask (optional)",
            type=SUPPORTED_IMAGE_TYPES,
            help="Upload a same-size image with annotated walls in dark pixels on a light background.",
        )
        st.divider()
        st.markdown("### Detection controls")
        threshold = st.slider(
            "Darkness threshold",
            min_value=20,
            max_value=220,
            value=110,
            help="Pixels at or below this grayscale value are considered wall candidates.",
        )
        min_run = st.slider(
            "Minimum straight run (pixels)",
            min_value=4,
            max_value=80,
            value=14,
            help="Shorter horizontal and vertical runs are filtered out.",
        )
        use_scale = st.checkbox("Show real-world image dimensions", value=False)
        pixels_per_unit = None
        if use_scale:
            pixels_per_unit = st.number_input(
                "Pixels per real-world unit",
                min_value=0.1,
                value=100.0,
                step=1.0,
                help="Enter the plan scale in pixels per meter, foot, or other chosen unit.",
            )
        st.divider()
        st.caption("Rule-based visualization, not a certified construction measurement.")

    st.markdown(
        """
        <section class="hero-panel">
            <div class="hero-kicker">WALLSCOPE · PLAN INTELLIGENCE</div>
            <h1>See the structure<br>inside the lines.</h1>
            <p>Turn architectural plans into a live, inspectable wall map. Tune detection,
            read geometry metrics, and benchmark against ground truth.</p>
            <span class="hero-badge">● &nbsp; LIVE IMAGE ANALYSIS</span>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if plan_file is None:
        st.info("Upload a floor plan from the sidebar to start the analysis.")
        st.markdown(
            """
            **What you can inspect**
            - Highlighted horizontal and vertical wall-like runs
            - Pixel coverage and image geometry
            - Precision, recall, F1, and IoU when a ground-truth mask is provided

            This lightweight baseline uses image contrast and straight-line continuity. It does
            not infer structural safety or claim accuracy without a ground-truth comparison.
            """
        )
        return

    try:
        plan, original_plan_size = _read_uploaded_image(plan_file.getvalue())
        ground_truth_result = (
            _read_uploaded_image(ground_truth_file.getvalue())
            if ground_truth_file is not None
            else None
        )
        ground_truth, original_ground_truth_size = (
            ground_truth_result if ground_truth_result is not None else (None, None)
        )
    except (OSError, ValueError) as error:
        st.error(f"Could not read the uploaded image: {error}")
        return

    if ground_truth is not None and original_ground_truth_size != original_plan_size:
        st.error(
            "The ground-truth image must have the same dimensions as the floor plan "
            f"({original_plan_size[0]} × {original_plan_size[1]} original pixels)."
        )
        return

    result = analyze_walls(plan, threshold=threshold, min_run=min_run)
    image_width, image_height = plan.size
    coverage = float(np.count_nonzero(result.mask) / result.mask.size)

    st.markdown("### Plan overview")
    overview = [
        ("Image dimensions", f"{image_width:,} × {image_height:,} px", None),
        ("Wall-like pixels", f"{result.wall_pixels:,}", "Pixels highlighted by the detector"),
        ("Image coverage", f"{coverage:.2%}", "Share of the image classified as wall-like"),
        ("Detected straight runs", f"{result.horizontal_runs + result.vertical_runs:,}", None),
    ]
    if pixels_per_unit is not None:
        unit_width = image_width / pixels_per_unit
        unit_height = image_height / pixels_per_unit
        overview[0] = (
            "Plan dimensions (units)",
            f"{unit_width:.2f} × {unit_height:.2f}",
            "Based on the user-provided scale",
        )
    render_metrics(overview)

    if ground_truth is not None:
        benchmark = compare_masks(result.mask, detect_ground_truth(ground_truth))
        st.markdown("### Ground-truth benchmark")
        render_metrics(
            [
                ("Precision", _format_score(benchmark.precision), "Of detected pixels, the share matching ground truth"),
                ("Recall", _format_score(benchmark.recall), "Of ground-truth pixels, the share detected"),
                ("F1 score", _format_score(benchmark.f1), "Harmonic mean of precision and recall"),
                ("Intersection over union", _format_score(benchmark.iou), "Overlap divided by total foreground area"),
            ]
        )
        st.caption(
            "Scores compare thresholded pixels, not architectural correctness. "
            "N/A means the corresponding foreground set is empty."
        )
    else:
        st.info("Add an annotated ground-truth mask to calculate detection accuracy metrics.")

    overlay_tab, mask_tab, notes_tab = st.tabs(["Detection overlay", "Wall mask", "How to read this"])
    with overlay_tab:
        st.image(
            make_overlay(plan, result.mask),
            caption="Teal pixels are horizontal or vertical dark runs retained by the detector.",
            use_container_width=True,
        )
    with mask_tab:
        st.image(
            Image.fromarray(result.mask.astype(np.uint8) * 255),
            caption=(
                f"Horizontal runs: {result.horizontal_runs:,} · "
                f"Vertical runs: {result.vertical_runs:,}"
            ),
            use_container_width=True,
        )
    with notes_tab:
        st.markdown(
            """
            - **Threshold:** lower values retain only darker pixels; raise it for faint drawings.
            - **Minimum run:** increase it to suppress short marks, or reduce it for smaller plans.
            - **Benchmark:** ground truth should use dark foreground walls on a light background
              and match the plan dimensions. Images are compared after normalization.
            - **Scale:** dimensions use your supplied pixels-per-unit value; no scale is inferred.

            This is a transparent image-processing baseline, not a learned wall detector.
            Furniture, text, dimensions, and scan artifacts can also form straight dark runs.
            """
        )


if __name__ == "__main__":
    main()
