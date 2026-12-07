# WallScope

WallScope is a Streamlit interface for exploring wall-like geometry in architectural floor-plan images. It provides a live overlay, configurable image-processing controls, pixel-level geometry metrics, and optional comparison with an annotated ground-truth mask.

The detector is an explainable image-processing baseline: it thresholds dark pixels and keeps horizontal or vertical runs longer than the selected minimum. It is not a learned model, does not certify architectural measurements, and can highlight text, furniture, or drawing artifacts.

## Run locally

Use Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run web.py
```

`app.py` is also available as an alternate entry point:

```powershell
streamlit run app.py
```

## Use the app

1. Upload a PNG, JPEG, TIFF, or BMP floor plan in the sidebar.
2. Adjust the darkness threshold and minimum straight-run length; the preview updates with each change.
3. Optionally upload a same-dimension annotation image with dark wall pixels on a light background. The app reports precision, recall, F1, and intersection over union using a fixed grayscale threshold of 128 for the annotation.
4. Optionally enter a scale in pixels per real-world unit to display approximate plan dimensions. The scale is user-supplied and is not inferred.

Images are normalized for orientation and transparency, then resized to a maximum dimension of 1800 pixels to keep interaction responsive. Ground-truth scores are pixel-level overlap measures; they do not establish structural or construction accuracy.

## Tests

```powershell
python -m unittest discover -s tests -v
```
