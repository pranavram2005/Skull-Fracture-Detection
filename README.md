# Skull Fracture Detection

Upload a CT scan, and this app marks where it thinks the skull is fractured. Upload a folder of DICOM slices, and it stacks them into a 3D model of the skull you can look at.

Two tools in one Django app: a **detector** (YOLOv8 on a single image) and a **reconstructor** (many CT slices into one 3D view).

## What it does

**Detection** — you upload a CT image, a trained YOLOv8 model runs over it, and you get the image back with boxes drawn around suspected fracture sites.

**Reconstruction** — you give it DICOM (`.dcm`) files from a CT series. It reads the pixel data out of every slice, stacks them in order, and renders the result as a rotating 3D view plus an animated GIF that scrolls through the slices one by one.

```
   single CT image  ->  YOLOv8 (best.pt)  ->  image with fracture boxes
                                            
   folder of .dcm   ->  pydicom reads      ->  slices stacked into a volume
                        each slice            ->  3D render + scrolling GIF
```

## Why the 3D part exists

A fracture that's obvious on slice 40 can be invisible on slices 39 and 41. Radiologists scroll through the stack for exactly this reason. Showing a flat image with a box on it loses that context, so the reconstruction view puts the slices back together — you can see where a break sits relative to the whole skull rather than guessing from one frame.

## Tech

- **Django** — web app and file handling
- **Ultralytics YOLOv8** — the detection model (`myapp/best.pt`, trained separately on CT fracture data)
- **pydicom** — reads medical DICOM files
- **OpenCV + NumPy** — image handling
- **Matplotlib** (`ArtistAnimation`, `mpl_toolkits.mplot3d`) — 3D rendering and the GIF
- **scikit-image** — slice resizing

A small `CustomFileSystemStorage` class overwrites a file if you upload the same name twice, so repeat uploads don't pile up as `scan_1.png`, `scan_2.png` and so on.

## Pages

| Route | What it does |
|---|---|
| `/` | Home |
| `/detection` | Upload an image, get fracture boxes back |
| `/reconstruction` | Upload DICOM slices, get the 3D view and GIF |

## Running it

You need Python and **ImageMagick** installed (Matplotlib shells out to it to write the GIF).

```bash
pip install django ultralytics opencv-python pydicom matplotlib scikit-image numpy
cd skull
python manage.py runserver
```

Then open `http://127.0.0.1:8000`.

### ⚠️ One fix you need before it runs

`myapp/views.py` loads the model from a hardcoded Windows path:

```python
model = YOLO("D:\\skull_gui\\skull\\myapp\\best.pt")
```

That's my machine, not yours. Change it to a relative path:

```python
from pathlib import Path
model = YOLO(Path(__file__).parent / "best.pt")
```

Same applies to any other absolute path in the file.

## Honest limitations

- **This is not a diagnostic tool.** It's a student project. No clinical validation, no regulatory approval, no accuracy guarantee. Do not use it to make decisions about an actual patient.
- The model weights (`best.pt`) are committed, but the training data and training script aren't — so you can run inference, not reproduce the model.
- The repo has a committed `myenv/` virtualenv in it, which is why it's large. You don't need it; make your own.
- The detector runs on one image at a time, so it doesn't use the slice-to-slice context that the reconstruction view shows off.
- 3D reconstruction over a full CT series is slow and memory-hungry — it loads every slice into RAM at once.
