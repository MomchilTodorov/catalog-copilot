"""Root entrypoint for hosts that expect `app.py` (Hugging Face Spaces, Render).

The package keeps its real entrypoint in `catalog_copilot/app.py`; this file only
forwards so the deployment platform does not need to know the layout.
"""

from catalog_copilot.app import main

if __name__ == "__main__":
    main()
