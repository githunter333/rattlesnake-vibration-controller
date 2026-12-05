# Building the report

Run these from this folder, with the source copied in as sensitivity.md and the figures `reachable_2ctrl_[abc].png` and `reachable_3ctrl_[abc].png` copied in from the parent folder (made by `../reachable_viz.py`, about 6 minutes on first run; it caches the triangle maps in `reachable_cache_*`) (the master copy is `../MIMO Random Control - Sensitivity and Cross-Term Selection.md`):

    N="MIMO Random Control - Sensitivity and Cross-Term Selection"
    pandoc sensitivity.md -o "$N.docx" --reference-doc=custom-reference.docx
    pandoc sensitivity.md -s --mathml --css style.css --embed-resources -o sensitivity.html
    swift topdf.swift sensitivity.html "$N.pdf"     # check the PDF is newer than the HTML: the print can fail silently
    mkdir -p pages && swift render.swift "$N.pdf" pages   # PNGs for checking the layout

custom-reference.docx contains the "Box Text" style used by Box 1. Don't script Microsoft Word to make the PDF.

One-step build: `./build.sh` does all of the above and copies the .docx and .pdf to the parent folder.
